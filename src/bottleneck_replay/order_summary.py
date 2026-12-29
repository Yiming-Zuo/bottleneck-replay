import argparse
import json
from pathlib import Path
import numpy as np
from .dev_bank import curve
from .dev_report import load, log_ratio, pooled, validate_group, write_rows
from .molecular_run import _write_json
from .order_evaluate import common_path_metrics
from .order_fit import HISTORY, NAMES, ORDER, TIMES, cosine, experiment, folder, old_tasks, seed_for, tag, targets, transitions

def sign(x):
    return 0 if x is None else int(x > 0) - int(x < 0)

def comparison(before, after):
    if len(before) != 2 or len(after) != 2:
        raise ValueError('two independent repetitions required')
    changes = [int(b) - int(a) for a, b in zip(before, after, strict=True)]
    x = log_ratio(sum(after), sum(before))
    both = sign(changes[0]) != 0 and sign(changes[0]) == sign(changes[1])
    return dict(ctrl=before, updated=after, log_change=x, direction=sign(x), consistent=both, large_consistent=bool(both and x is not None and (abs(x) > np.log(1.1))))

def audit_fit(root, prior, pilot, j, k, b):
    d = root / 'fit'
    fit = load(d)
    seed = seed_for(j, k, b)
    previous, train, grids, sigma = experiment(pilot, prior, j, k)
    prep = load(root / 'pools')
    if (fit['status'], prep['status'], fit['seed'], prep['seed'], fit['sigma_nm']) != ('completed', 'completed', seed, seed, sigma):
        raise ValueError('wrong history or pool')
    for name in ORDER:
        np.testing.assert_array_equal(train[name], prep['train'][name])
        np.testing.assert_array_equal(grids[name], prep['evaluate'][name])
    if b == 1:
        with np.load(d / 'root.npz') as left, np.load(previous / 'final.npz') as right:
            if left.files != right.files:
                raise ValueError('pretrained anchor structure differs')
            for field in left.files:
                np.testing.assert_array_equal(left[field], right[field])
    elif fit['anchor_source'] != 'independent_4000':
        raise ValueError('missing independent anchor')
    for seq in (*HISTORY, *(('root',) if b > 1 else ())):
        name = NAMES[seq[-1]] if seq != 'root' else 'ALDP'
        source = fit['updates'][seq]
        n, batch = (4000, 512) if seq == 'root' else (1024, 64)
        if (source['task'], source['seed'], source['count'], source['batch']) != (name, seed + 100 + ORDER.index(name), n, batch):
            raise ValueError('training budget or random keys not paired')
        loss = np.load(d / f'{seq}-loss.npy', allow_pickle=False)
        if loss.shape != (n, 2) or not np.isfinite(loss).all():
            raise ValueError('missing updates')
        for step in (1000, 4000) if seq == 'root' else TIMES:
            label = seq if step == n else tag(seq, step)
            with np.load(d / label / 'checkpoint.npz', allow_pickle=False) as state, np.load(d / f'{label}.npz') as p:
                info = json.loads(str(state['metadata']))
                if (info['seq'], info['step'], info['seed']) != (seq, step, source['seed']):
                    raise ValueError('checkpoint mislabelled')
                for f in state.files:
                    if f != 'metadata' and (not np.isfinite(state[f]).all()):
                        raise ValueError('invalid optimizer state')
                for f in p.files:
                    np.testing.assert_array_equal(p[f], state[f])
    for seq in HISTORY:
        stage = str(len(seq))
        logs = json.loads((d / f'predictions-{stage}.json').read_text())
        if logs != fit['forecast'][stage]:
            raise ValueError('forecast changed')
        with np.load(d / ('grad-' + (seq[:-1] or 'root') + '.npz')) as grads:
            for task in old_tasks(seq):
                observed = cosine(grads[task], grads[NAMES[seq[-1]]])
                recorded = logs['predictions'][seq][task]
                if observed is None or recorded is None:
                    if observed != recorded:
                        raise ValueError('missing gradient direction mismatch')
                else:
                    np.testing.assert_allclose(observed, recorded, atol=1e-10)
    return (fit, prep, grids)

def summarize_cell(prior, pilot, out, j, k, b):
    root = folder(out, j, k, b)
    fit, prep, grids = audit_fit(root, prior, pilot, j, k, b)
    meta = dict(edges=j, depth=k, base=b, seed=fit['seed'])
    metrics = []
    rows = []
    finals = []
    work = dict(**meta, device=fit['device'], pool_seconds=prep['seconds'], fit_seconds=fit['seconds'], pool=sum((x['potential'] for x in prep['records'].values())), fitting=sum((x['work']['potential'] for x in fit['updates'].values())), gradient=sum((x['work']['potential'] for x in fit['forecast'].values())), path=0, measurement=0, trajectory_seconds=0.0)
    for name in ORDER:
        d = root / name
        rec = load(d)
        h = curve(prior, name)
        grid = grids[name]
        group = validate_group(d / 'accelerator', j, k, h)
        entries = group['records']
        rand = fit['seed'] + 300 + 10 * ORDER.index(name)
        if (rec['status'], rec['name'], rec['seed'], rec['path_seed'], group['seed'], all(group['mask']), tuple(entries), rec['device']) != ('completed', name, fit['seed'], rand, rand + 1, True, targets(name), fit['device']):
            raise ValueError('unmatched evaluated lanes')
        np.testing.assert_array_equal(grid, rec['grid'])
        work['path'] += rec['path_potential']
        work['measurement'] += group['potential']
        work['trajectory_seconds'] += rec['seconds']
        counts = {}
        with np.load(d / 'ratios.npz') as saved:
            if set(saved.files) != set(entries):
                raise ValueError('missing path ratios')
            for label, entry in entries.items():
                np.testing.assert_array_equal(grid, entry['grid'])
                raw = saved[label]
                if raw.shape != (8192, j):
                    raise ValueError('incomplete independent path comparisons')
                path = common_path_metrics(raw)
                for key, value in path.items():
                    np.testing.assert_allclose(value, rec['scores'][label][key], atol=1e-10)
                data = pooled(entry)
                counts[label] = [p['round_trips'] for p in entry['production']]
                metrics.append(dict(**meta, name=name, label=label, counts=counts[label], skl=path['skl'], common_rejection=path['S'], probe_rejection=entry['prediction']['S'], probe_rate=np.exp(entry['prediction']['log_rate']), steps=data.parity_steps, actual=data.per_step, per_million=data.per_potential * 1000000.0, min_local=min((min(p['mean_hmc']) for p in entry['production']))))
        scores = rec['scores']
        for seq, before in transitions(name):
            stage = len(seq)
            new = NAMES[seq[-1]]
            old = new != name
            align = fit['forecast'][str(stage)]['predictions'][seq].get(name)
            for step in TIMES:
                after = tag(seq, step)
                first, last = (entries[t]['prediction'] for t in (before, after))
                a, z = (scores[t] for t in (before, after))
                rows.append(dict(**meta, name=name, sequence=seq, arrival=new, position=stage, old=old, step=step, gradient_cosine=align, identity_sign=(-1 if new == 'AP' else 1) if old else None, position_sign=(-1 if stage == 1 else 1) if old else None, **comparison(counts[before], counts[after]), skl_drop=a['skl'] - z['skl'], common_S_drop=a['S'] - z['S'], common_log_gain=z['log_rate'] - a['log_rate'], probe_S_drop=first['S'] - last['S'], predicted=last['log_rate'] - first['log_rate']))
        finals.append(dict(**meta, name=name, **comparison(counts['PK'], counts['KP'])))
    if len(metrics) != 35 or len(rows) != 30 or len(finals) != 3:
        raise ValueError('incomplete design')
    return dict(work=work, metrics=metrics, rows=rows, finals=finals)

def combine(out):
    combined = {name: [] for name in ('work', 'metrics', 'rows', 'finals')}
    for b in (1, 2):
        for j in (3, 6):
            for k in (1, 2):
                p = folder(out, j, k, b)
                cell = json.loads((p / 'readout.json').read_text())
                if cell['work']['seed'] != seed_for(j, k, b):
                    raise ValueError('incorrect seed')
                combined['work'].append(cell['work'])
                for key in ('metrics', 'rows', 'finals'):
                    combined[key].extend(cell[key])
    for key, rows in combined.items():
        write_rows(out / f'{key}.csv', rows)
    _write_json(out / 'summary.json', combined)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for x in ('pilot', 'prior', 'out'):
        ap.add_argument('--' + x, type=Path, required=True)
    args = ap.parse_args()
    for b in (1, 2):
        for j in (3, 6):
            for k in (1, 2):
                dest = folder(args.out, j, k, b) / 'readout.json'
                if dest.exists():
                    raise FileExistsError(dest)
                cell = summarize_cell(args.prior, args.pilot, args.out, j, k, b)
                _write_json(dest, cell)
                print(dest, flush=True)
    combine(args.out)
