import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
from .replay import select_admission_edges

def summarize(root):
    paired_inputs = {}
    for path in sorted(Path(root).glob('*/probe-*-b*.json')):
        d = json.loads(path.read_text())
        if d['stage'] != 'development_screen' or not d.get('bank'):
            raise ValueError(f'{path}: expected fixed-bank development probe')
        training = json.loads((path.parent / 'run.json').read_text())
        if training['stage'] == 'ALDP/reconstruction':
            d.setdefault('backward_rule', 'apt_print')
        if training['stage'] not in ('ALDP/reconstruction', 'ALDP/development_control') or training.get('backward_rule', 'apt_print') != d.get('backward_rule') or training.get('sigma_nm', 0.002) != d['sigma_nm'] or any((training[key] != d[key] for key in ('depth', 'encoding'))) or (d['seed'] in (training['seed'], training['bank_seed'])):
            raise ValueError(f'{path}: incompatible training record')
        group = (d['bank'], d['frames'], d['seed'])
        base = d['plain']
        control = np.asarray(base['log_mean_acceptance'])
        if not np.allclose(paired_inputs.setdefault(group, control), control, atol=1e-05, rtol=0):
            raise ValueError(f'{path}: inconsistent shared plain-swap measurements')
        transport = np.asarray(d['accelerated']['log_mean_acceptance'])
        gain = np.exp(transport) - np.exp(control)
        selected = select_admission_edges(control, transport, gamma=0.5, log_inputs=True)
        row = dict(run=path.parent.name, rule=d['backward_rule'], encoding=d['encoding'], K=d['depth'], sigma_nm=d['sigma_nm'], updates=d['completed'], probe_frames=d['frames'], probe_seed=d['seed'], predicted_eta_ratio=math.exp(d['log_predicted_ratio']), edges_improved=int(np.sum(transport > control)), example_prefix_gamma_half=selected.fallback_reason or ','.join(map(str, selected.edges)), hot_gain=gain[0], middle_gain=gain[1], cold_gain=gain[2], count_device=None, count_seed=None, count_steps=None, plain_returns=None, accelerated_returns=None, observed_eta_ratio=None)
        seen_seeds = set()
        for count_path in sorted(path.parent.glob(f"*-{d['completed']}.json")):
            measured = json.loads(count_path.read_text())
            if measured['stage'] != 'development_counts':
                continue
            pair = (measured['device'], measured['seed'])
            if pair in seen_seeds:
                raise ValueError(f'{path}: repeated trajectory seed')
            seen_seeds.add(pair)
            if measured['seed'] in (d['seed'], training['seed'], training['bank_seed']) or any((measured[k] != d[k] for k in ('depth', 'encoding', 'sigma_nm', 'completed', 'backward_rule'))):
                raise ValueError(f'{path}: independent count is incompatible')
            p, t = (measured['plain'], measured['accelerated'])
            if p['steps'] != t['steps'] or p['steps'] != measured['steps']:
                raise ValueError(f'{path}: unequal step counts')
            ratio = t['observed_rate_per_potential'] / p['observed_rate_per_potential'] if p['round_trips'] else None
            row.update(count_device=measured['device'], count_seed=measured['seed'], count_steps=measured['steps'], plain_returns=p['round_trips'], accelerated_returns=t['round_trips'], observed_eta_ratio=ratio)
            yield row.copy()
        if not seen_seeds:
            yield row
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    records = list(summarize(parser.parse_args().directory))
    if not records:
        parser.error('no paired probes found')
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
