import argparse
import csv
import json
from itertools import product
from pathlib import Path
import sys
import numpy as np
from .anchor_audit import count_returns
from .evaluation import HeldOutTrace
from .pilot_ladder import mean_acceptance
from .pilot_train import ORDER

def checked_counts(path, summary, grid, accelerated):
    trace = HeldOutTrace.load(path)
    if not np.array_equal(trace.ladder, grid) or not np.all(trace.accelerated == accelerated) or count_returns(trace.labels) != summary['round_trips_per_label'] or (len(trace.trip_events) != summary['steps']) or (trace.task_id != summary['task_id']) or (int(trace.trip_events.sum()) != summary['round_trips']) or (trace.work.potential != summary['work']['potential']):
        raise ValueError(f'inconsistent counts or exposure in {path}')
    return trace.trip_events.sum() / trace.work.potential

def summarize(root):
    checked = {}
    for edges, name, k in product((3, 6, 12), ORDER, (1, 2)):
        bank = root / 'bank' / f'{name}-{edges}'
        directory = root / 'ladders' / f'{name}-k{k}-j{edges}'
        row = json.loads((directory / 'run.json').read_text())
        baseline = json.loads((bank / 'run.json').read_text())
        if row.get('status') != 'completed' or baseline.get('status') != 'completed' or row['name'] != name or (row['depth'] != k) or (row['edges'] != edges) or (row['rule'] != 'cmcd_control') or (row['stage'] != 'development') or (baseline['edges'] != edges) or (baseline['task'] != name):
            raise ValueError(f'unexpected or incomplete pilot row {directory}')
        ref = baseline['production']
        out = row['production']
        if bank not in checked:
            checked[bank] = checked_counts(bank / 'plain.npz', ref, baseline['grid'], False)
        assisted = checked_counts(directory / 'accelerated.npz', out, row['grid'], True)
        ratio = assisted / checked[bank] if checked[bank] else None
        if ratio != row['efficiency_ratio'] or row['plain_returns'] != ref['round_trips']:
            raise ValueError(f'incorrect unit-cost comparison in {directory}')
        for rep, n in enumerate((1024, 1024, 2048)):
            for index, label in enumerate(('plain', 'accelerated')):
                with np.load(directory / f'probe-{rep}-{label}.npz') as data:
                    if len(data['log_acceptance']) != n or not np.array_equal(data['grid'], row['grid']):
                        raise ValueError('probe grid or length mismatch')
                    np.testing.assert_allclose(mean_acceptance(data['log_acceptance']), row['probe_log_acceptance'][rep][index], rtol=1e-12)
        picked, longer = (row['selected'], row['with_double_probe'])
        yield dict(task=name, K=k, J=edges, device=row['device'], plain_device=baseline['device'], PT_returns=ref['round_trips'], accelerated_returns=out['round_trips'], PT_potential=ref['work']['potential'], accelerated_potential=out['work']['potential'], eta_ratio=ratio, log_rate_error=row['log_error'], short_resolved=picked['resolved'], with_long_resolved=longer['resolved'], short_fallback=picked['fallback'], long_fallback=longer['fallback'], minimum_jaccard=longer['stability']['min_jaccard'], proposed_sets=json.dumps([rep['edges'] for rep in longer['repeats']]), elapsed_seconds=row['elapsed_seconds'])
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    rows = list(summarize(parser.parse_args().root))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
