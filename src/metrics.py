from pathlib import Path
import json
from bottleneck_replay.evaluation import HeldOutTrace
from src.modules import score

def evaluate_traces(directory):
    directory = Path(directory)
    report = json.loads((directory / 'run.json').read_text())
    if report['status'] != 'completed':
        raise ValueError(f"Incomplete run: {report['status']}")
    for row in report['arrivals']:
        for sample in row['evaluations']:
            for face, reads in sample['surfaces'].items():
                for phase in ('probe', 'production'):
                    metadata = reads[phase]
                    trace = HeldOutTrace.load(directory / metadata['trace'])
                    if trace.task_id != sample['task_id'] or trace.ladder.tolist() != reads['ladder'] or trace.accelerated.tolist() != reads['accelerated']:
                        raise ValueError('trace does not match frozen deployment')
                    values = score(trace)
                    if any((metadata[k] != v for k, v in values.items())):
                        raise ValueError(f"trace summary mismatch in {metadata['trace']}")
                    yield dict(arrival=row['task'], molecule=sample['task'], surface=face, phase=phase, **values)
