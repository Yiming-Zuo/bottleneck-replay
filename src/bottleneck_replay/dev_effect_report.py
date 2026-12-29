import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from .analysis import LocalCell, bottleneck_attribution, local_interaction, restoration_summary
from .dev_bank import curve
from .dev_measure import forecast
from .dev_report import fixed, load, log_ratio, pooled, validate_group, write_rows
from .dev_stream import CAP, read_history, stream_path, task_id
from .ledger import rejection_ledger
from .molecular_run import _write_json
from .pilot_train import ORDER
from .replay import ReplayBuffer

def mechanism(records, info):

    def r(tag):
        return records[tag]['prediction']['rejection']

    def ratio(x, y):
        return log_ratio(pooled(records[x]).per_potential, pooled(records[y]).per_potential)
    selected, random = (info['selected'], info['random'])
    if len(selected) != len(random):
        raise ValueError('unmatched E5 control')
    loc = info['recovery']
    rand = info['random_recovery']
    for label in ('before', 'final', 'mixed', loc, rand):
        np.testing.assert_array_equal(info['grid'], records[label]['grid'])
    if sorted(selected) == sorted(random) and loc != rand:
        raise ValueError('identical kernels should have identical readings')
    delta = bottleneck_attribution(r('before'), r('final'), selected)
    restoration = restoration_summary(r('final'), r(loc), [r(rand)])

    def f(t):
        return rejection_ledger(r(t)).balanced_barrier
    change = f('final') - f('before')
    labels = ('final', 'ret_final', 'mixed', 'ret_mixed')
    cells = {}
    for index, t in enumerate(labels):
        values = r(t) if index % 2 else info['pre'][index // 2]['rejection']
        cells[divmod(index, 2)] = LocalCell(str(info['seed']), np.asarray(values), pooled(records[t]))
    effect = local_interaction(cells, reference_rejection=r('before'))
    np.testing.assert_allclose(info['H0'], effect['prediction'], atol=1e-10)
    return dict(selected=selected, random=random, distinct=loc != rand, loss=change, net_selected=delta['net_inside'], net_total=delta['net_inside'] + delta['net_outside'], enrichment=delta['positive_enrichment'], recovered=restoration['selected_recovery'], over_random=restoration['advantage_over_random'], real_recovery=ratio(loc, 'final'), real_over_random=ratio(loc, rand), mixed_recovery=f('final') - f('mixed'), counts=[pooled(records[tag]).round_trips for tag in labels], before_count=pooled(records['before']).round_trips, pre_vs_before=ratio('final', 'before'), mix_vs_ft=ratio('mixed', 'final'), ret_mix_vs_ft=ratio('ret_mixed', 'ret_final'), H0=info['H0'], H_obs=effect['heldout_interaction'], scaled_error=effect['scaled_heldout_error'])

def summarize(root):
    rows = []
    fresh = []
    storage = []
    for j, k in product((3, 6), (1, 2)):
        base = stream_path(root, j, k)
        seed = load(base / 'ALDP')['stream_seed']
        read_history(base, 3, seed)
        for i, name in enumerate(ORDER):
            row = load(base / name)
            a = row['admission']
            assert row['edges'] == j and row['depth'] == k and (row['stream_seed'] == seed)
            blob = (base / name / 'memory.bin').read_bytes()
            buffer = ReplayBuffer.from_bytes(blob)
            selected = list(buffer.frozen_edges(task_id(name)))
            if selected != a['chosen'] or a['bytes'] != len(blob) + len((base / name / 'deployment.bin').read_bytes()) or a['bytes'] > CAP:
                raise ValueError('mismatched admission')
            assert buffer.to_bytes() == blob
            decision = a['prefixes']['16384']
            storage.append(dict(name=name, edges=j, k=k, chosen=selected, stored=a['bytes'], pairs=a['pairs'], resolved=decision['resolved'], fallback=decision['fallback'], plain=decision['repeats'][0]['plain_edges'], device=row['device'], training_seconds=row['train_seconds'], mix_seconds=row.get('mixed_seconds', 0), admission_seconds=a['seconds'], seconds=row['seconds']))
            for v in range(max(1, i), 3):
                arrival = ORDER[v]
                path = base / 'effects' / f'{name}-at-{arrival}'
                report = load(path)
                if (report['status'], report['name'], report['arrival'], report['stream_seed'], report['edges'], report['depth']) != ('completed', name, arrival, seed, j, k):
                    raise ValueError('incomplete local effects')
                group = validate_group(path / ('new' if i == v else 'old'), j, k, curve(root, name))
                rec = group['records']
                block = dict(name=name, arrival=arrival, edges=j, k=k, seconds=report['seconds'], potential=group['potential'] + report.get('prior_potential', 0))
                if i == v:
                    vals = {tag: pooled(r) for tag, r in rec.items()}
                    fresh.append(dict(**block, counts={t: p.round_trips for t, p in vals.items()}, **{t: log_ratio(vals[t].per_potential, vals['before'].per_potential) for t in ('256', 'final', 'mixed')}))
                else:
                    assert selected == report['selected']
                    with np.load(path / 'pre.npz', allow_pickle=False) as pre:
                        np.testing.assert_array_equal(a['grid'], pre['grid'])
                        for q, logs in enumerate(pre['log_acceptance']):
                            np.testing.assert_allclose(forecast(logs)['ell'], report['pre'][q]['ell'])
                    rows.append(dict(**block, **mechanism(rec, report)))
    assert len(rows) == 12 and len(fresh) == 8 and (len(storage) == 12)
    return dict(stage='development_local_only', old=rows, new=fresh, admission=storage)

def followup(root):
    checked = json.loads((root / 'effects.json').read_text())
    if checked['stage'] != 'development_local_only' or len(checked['old']) != 12:
        raise ValueError('need the complete local validation first')
    for row in checked['old']:
        name, arrival = (row['name'], row['arrival'])
        j, k = (row['edges'], row['k'])
        folder = stream_path(root, j, k) / 'effects' / f'{name}-at-{arrival}'
        rec = load(folder / 'old')['records']
        x = fixed(rec, 'before', 'final', old=False)
        if (x['ctrl'], x['updated']) != (row['before_count'], row['counts'][0]):
            raise ValueError('production no longer matches the checked cells')
        g = log_ratio(pooled(rec['ret_final']).per_step, pooled(rec['final']).per_step)
        g_i = load(folder)['pre'][0]['gI']
        yield dict(name=name, arrival=arrival, edges=j, k=k, **x, gI=g_i, g=g, g_error=None if g is None else g_i - g)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--followup', action='store_true')
    args = ap.parse_args()
    root = args.root
    if args.followup:
        write_rows(root / 'effects-followup.csv', list(followup(root)))
        raise SystemExit
    result = summarize(root)
    for tag in ('old', 'new', 'admission'):
        write_rows(root / f'effects-{tag}.csv', result[tag])
    _write_json(root / 'effects.json', result)
