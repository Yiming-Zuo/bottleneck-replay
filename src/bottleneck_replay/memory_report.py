import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .label_memory import block_returns, reversal
from .ledger import log_ele_quantities

def marginal(logs):
    if np.isposinf(logs).any():
        raise ValueError('infinite path score')
    a = np.nanmean(np.exp(logs.astype(float)), axis=(0, 1))
    if not np.all((a >= 0) & (a <= 1)):
        raise ValueError('bad average acceptance')
    with np.errstate(divide='ignore'):
        _, total, _, b, f = log_ele_quantities(np.log(a))
    return dict(S=total, acceptance=a.tolist(), equal=float(np.exp(-f) / 2), ele=float(np.exp(-b) / 2))

def trajectory(loc, tag, source, horizon=32768):
    events = []
    ratios = []
    returns = []
    angles = []
    probe = source == 'probe'
    for rep in range(2):
        with np.load(loc / f'{tag}-{source}-{rep}.npz', allow_pickle=False) as f:
            events.append(f['accepted'])
            ratios.append(f['log_acceptance'])
            if not probe:
                returns.append(int(f['trip_events'].sum()))
                names = f['observation_names'].tolist()
                if 'omega' in names:
                    omega = f['observations'][:, names.index('omega')]
                    if not np.isfinite(omega).all():
                        raise ValueError('nonfinite cold angle')
                    cis = np.abs((omega + np.pi) % (2 * np.pi) - np.pi) < np.pi / 2
                    angles.append(dict(trans=int((~cis).sum()), switches=int((cis[1:] != cis[:-1]).sum())))
    return readings(np.stack(events), np.stack(ratios), horizon, returns, angles)

def readings(e, logs, horizon, returns=(), angles=()):
    if e.shape != logs.shape or e.shape[0] != 2 or any((not np.isfinite(logs[:, p::2, p::2]).all() or not np.isnan(logs[:, p::2, 1 - p::2]).all() for p in (0, 1))):
        raise ValueError('missing parity data')
    blocks, counts = block_returns(e, horizon)
    if len(returns):
        if list(counts) != list(returns) or e.shape[1] != horizon or (not np.isclose(blocks[horizon], counts.mean(), rtol=0, atol=1e-08)):
            raise ValueError('label replay disagrees with original counts')
    return dict(**marginal(logs), reversal=reversal(e), blocks={str(k): v / horizon for k, v in blocks.items()}, counts=counts.tolist(), direct=float(counts.mean() / e.shape[1]), cold=angles)

def rate_change(a, b):
    return float(np.log(b / a)) if min(a, b) > 0 else None

def changes(before, after):
    fields = {key: rate_change(before[key], after[key]) for key in ('equal', 'ele', 'direct')}
    for size, pre in before['blocks'].items():
        fields['block' + size] = rate_change(pre, after['blocks'][size])
    return fields

def analyze(source):
    ref = json.loads((source / 'summary.json').read_text())
    data = {}
    index = []
    for m in ref['metrics']:
        j, k, b, task, tag = (m[q] for q in ('edges', 'depth', 'base', 'name', 'label'))
        folder = f'j{j}-k{k}-b{b}/{task}'
        loc = source / folder / 'accelerator'
        val = {key: trajectory(loc, tag, key) for key in ('probe', 'production')}
        prod = val['production']
        if prod['counts'] != m['counts']:
            raise ValueError('mismatched production file')
        np.testing.assert_allclose(val['probe']['ele'], m['probe_rate'], rtol=1e-09, atol=1e-14)
        data.setdefault(folder, {})[tag] = val
        rev = prod['reversal']
        index.append(dict(cell=folder, tag=tag, observed=prod['direct'], S=prod['S'], marginal=prod['ele'], iid=prod['blocks']['1'], block64=prod['blocks']['64'], short_reversals=rev['fraction'], independent=rev['independent'], probe_ele=val['probe']['ele'], probe64=val['probe']['blocks']['64'], probe_count=val['probe']['direct']))
        if len(index) % 35 == 0:
            print(len(index), 'checked', flush=True)
    rows = []
    for r in ref['rows']:
        seq = r['sequence']
        step = r['step']
        folder = 'j{edges}-k{depth}-b{base}/{name}'.format(**r)
        a = data[folder][seq[:-1] or 'root']
        b = data[folder][seq if step == 1024 else f'{seq}-{step}']
        row = {key: r[key] for key in ('name', 'edges', 'depth', 'base', 'sequence', 'arrival', 'step', 'old', 'consistent', 'large_consistent', 'log_change', 'direction')}
        for group in ('probe', 'production'):
            result = changes(a[group], b[group])
            row.update({group + '_' + k: v for k, v in result.items()})
        rows.append(row)
    if len(index) != 280 or len(rows) != 240:
        raise ValueError('missing checkpoint')
    return dict(cells=data, metrics=index, rows=rows)

def save_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    analysis = analyze(args.source)
    args.out.mkdir(exist_ok=False, parents=True)
    for field in ('metrics', 'rows'):
        save_csv(args.out / f'{field}.csv', analysis[field])
    (args.out / 'readout.json').write_text(json.dumps(analysis, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
