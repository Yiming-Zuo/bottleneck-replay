import argparse
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from .analysis import Production, tuning_recovery
from .dev_bank import curve
from .dev_measure import forecast
from .molecular_run import _write_json
from .pilot_summary import checked_counts
from .pilot_train import ORDER

def load(path):
    return json.loads((path / 'run.json').read_text())

def log_ratio(a, b):
    return float(np.log(a / b)) if min(a, b) > 0 else None

def difference(a, b):
    return None if a is None or b is None else a - b

def validate_group(folder, edges, depth, h, *, length=32768, repeats=2):
    r = load(folder)
    if (r['status'], r['length'], r['repeats'], len(r['mask'])) != ('completed', length, repeats, edges):
        raise ValueError(f'unexpected exposure in {folder}')
    units = 6 * (edges + 1) + edges + depth * sum(r['mask'])
    cost = units * repeats * len(r['records']) * (length + 8192 + 2048)
    if r['potential'] != cost:
        raise ValueError('incomplete work accounting')
    for tag, x in r['records'].items():
        np.testing.assert_array_equal(h(x['grid']), x['h'])
        if len(x['probe']) != repeats or len(x['production']) != repeats:
            raise ValueError('missing rep')
        logs = []
        for i, prod in enumerate(x['production']):
            prefix = folder / tag
            with np.load(f'{prefix}-probe-{i}.npz', allow_pickle=False) as f:
                a = f['log_acceptance']
                if a.shape != (8192, edges) or not np.array_equal(f['grid'], x['grid']):
                    raise ValueError('invalid grid or probe length')
                for p in range(2):
                    if not np.isfinite(a[p::2, p::2]).all() or not np.isnan(a[p::2, 1 - p::2]).all():
                        raise ValueError('invalid parity')
                logs.append(a)
            if prod['steps'] != length or prod['work']['potential'] != length * units:
                raise ValueError('wrong work or exposure')
            checked_counts(Path(f'{prefix}-production-{i}.npz'), prod, x['grid'], r['mask'])
        fresh = forecast(np.concatenate(logs))
        for key, v in fresh.items():
            np.testing.assert_allclose(v, x['prediction'][key], atol=1e-10, rtol=1e-10)
    return r

def pooled(x):
    return Production(sum((p['round_trips'] for p in x['production'])), sum((p['steps'] for p in x['production'])), sum((p['work']['potential'] for p in x['production'])))

def fixed(rec, before, new, old):
    a, b = (rec[before], rec[new])
    chosen = [before, new] + (['old_' + new] if old else [])
    if not all((np.array_equal(rec[t]['grid'], a['grid']) and np.array_equal(rec[t]['h'], a['h']) for t in chosen)):
        raise ValueError('fixed comparison has different grids or steps')
    baseline, changed = (pooled(a), pooled(b))
    p, q = (a['prediction'], b['prediction'])
    actual = log_ratio(changed.per_step, baseline.per_step)
    predicted = q['log_rate'] - p['log_rate']
    result = dict(ctrl=baseline.round_trips, updated=changed.round_trips, before_per_million=baseline.per_potential * 1000000.0, after_per_million=changed.per_potential * 1000000.0, log_eta=log_ratio(changed.per_potential, baseline.per_potential), repeats_ctrl=[item['round_trips'] for item in a['production']], repeats_updated=[item['round_trips'] for item in b['production']], predicted=predicted, observed=actual, e_delta=difference(predicted, actual), e_abs=log_ratio(np.exp(q['log_rate']), changed.per_step), e_abs_ctrl=log_ratio(np.exp(p['log_rate']), baseline.per_step))
    if old:
        alternative = pooled(rec['old_' + new])
        result.update(old_only=alternative.round_trips, log_opportunity=log_ratio(changed.per_potential, alternative.per_potential))
    return result

def recovery(rec, tag):
    p, t = (rec[tag], rec['ret_' + tag])
    x = tuning_recovery(p['prediction']['rejection'], t['prediction']['rejection'], pooled(p), pooled(t))
    a, b = (x['log_balanced_drift'], x['log_residual_imbalance'])
    gain, pred = (x['heldout_log_gain'], x['predicted_log_gain'])
    err = difference(pred, gain)
    correction = difference(a + b, err)
    return dict(retuned=pooled(t).round_trips, gI=pred, g=gain, a=a, b=b, e=correction, g_error=err)

def rms(x, w):
    if len(x) != len(w) or not len(x):
        raise ValueError('invalid RMS weights')
    if any((v is None for v in x)):
        return None
    return float(np.sqrt(np.average(np.square(x), weights=w)))

def summarize(root):
    rows = []
    work = []
    seeds = set()
    for name, j, k in product(ORDER, (3, 6), (1, 2)):
        path = root / 'paired' / f'{name}-k{k}-j{j}'
        info = load(path)
        if (info['status'], info['name'], info['edges'], info['depth']) != ('completed', name, j, k):
            raise ValueError(f'incomplete {path}')
        h = curve(root, name)
        groups = {'accelerator': validate_group(path / 'accelerator', j, k, h)}
        if not all(info['mask']):
            groups['deployment'] = validate_group(path / 'deployment', j, k, h)
        if not all(groups['accelerator']['mask']) or info['mask'] != groups[info['deployment_source']]['mask']:
            raise ValueError('inconsistent deployment policy')
        ids = [info['seed']] + [r['seed'] for r in groups.values()]
        if seeds.intersection(ids) or len(set(ids)) != len(ids):
            raise ValueError('reused random stream')
        seeds.update(ids)
        work.append(dict(name=name, edges=j, k=k, device=info['device'], seconds=info['seconds'], tuning_seconds=info['tuning_seconds'], tuning=info['tuning_potential'], measurement=sum((v['potential'] for v in groups.values())), min_production_hmc=min((min(t['mean_hmc']) for v in groups.values() for m in v['records'].values() for t in m['production']))))
        for i in range(max(1, ORDER.index(name)), 3):
            before, new = ORDER[i - 1:i + 1]
            old = name != new
            for surface, key in (('accelerator', 'accelerator'), ('deployment', info['deployment_source'])):
                group = groups[key]
                rec = group['records']
                row = dict(name=name, edges=j, k=k, surface=surface, source=key, arrival=new, role='old' if old else 'new', mask=group['mask'], before=before, **fixed(rec, before, new, old))
                if surface == 'accelerator':
                    r = recovery(rec, new)
                    ctrl = recovery(rec, before)
                    row.update(r, ctrl_g=ctrl['g'], incremental_g=difference(r['g'], ctrl['g']))
                rows.append(row)
    if len(rows) != 40:
        raise ValueError('expected 12 old and 8 new pairs on each surface')
    layers = []
    for j, k in product((3, 6), (1, 2)):
        sub = [r for r in rows if (r['edges'], r['k'], r['surface'], r['role']) == (j, k, 'accelerator', 'old')]
        wt = [0.5 if r['arrival'] == 'AP' else 0.25 for r in sub]
        if len(sub) != 3 or sum(wt) != 1:
            raise ValueError('missing old task')
        scores = {field: rms([r[field] for r in sub], wt) for field in ('e_abs', 'e_abs_ctrl', 'e_delta', 'g_error', 'a', 'b', 'e')}
        gains = {field: float(np.average([r[field] for r in sub], weights=wt)) if all((r[field] is not None for r in sub)) else None for field in ('g', 'incremental_g', 'log_eta', 'gI')}
        layers.append(dict(edges=j, k=k, rms=scores, means=gains))
    return dict(stage='paired_development_only', rows=rows, layers=layers, work=work)

def write_rows(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys((k for row in rows for k in row))))
        writer.writeheader()
        writer.writerows(rows)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    root = ap.parse_args().root
    result = summarize(root)
    write_rows(root / 'paired.csv', result['rows'])
    _write_json(root / 'paired.json', result)
    print(json.dumps(result['layers'], indent=2))
