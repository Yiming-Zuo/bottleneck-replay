import numpy as np
from bottleneck_replay.gaussian import track_replicas

def score(trace):
    labels, events = track_replicas(trace.accepted)
    if not np.array_equal(labels, trace.labels) or not np.array_equal(events, trace.trip_events):
        raise ValueError('inconsistent label history')
    result = trace.summary()
    return {key: result[key] for key in ('steps', 'round_trips', 'observed_rate_per_potential', 'mean_edge_acceptance', 'log_ele_round_trip_rate', 'work')}
