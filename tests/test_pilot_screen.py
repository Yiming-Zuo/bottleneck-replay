import numpy as np
import pytest
from bottleneck_replay.pilot_gate import capacity, effective_draws, paired_capacity, score_pair
from bottleneck_replay.pilot_ladder import mean_acceptance, selection
from bottleneck_replay.pilot_stability import paired_prefixes

def test_probe_uses_probabilities_not_accepted_counts_and_preserves_inactive_parity():
    a = np.array([[0.1, np.nan, 0.5], [np.nan, 0.6, np.nan], [0.3, np.nan, 0.2], [np.nan, 0.9, np.nan]])
    np.testing.assert_allclose(np.exp(mean_acceptance(np.log(a))), [0.2, 0.75, 0.35])
    with pytest.raises(ValueError):
        mean_acceptance(np.full((10, 3), np.nan))

@pytest.mark.parametrize('edges', (3, 6))
def test_prefixes_use_the_same_rows_and_detect_an_unstable_score(edges):
    data = np.log(np.full((2, 8192, edges, 2), 0.5))
    zero = paired_prefixes(data)
    assert not zero['1024']['resolved'] and zero['1024']['fallback'] == 'zero_score'
    data[:, :, 0, 1] = np.log(0.8)
    data[1, :512, 1, 1] = np.log(0.95)
    readings = paired_prefixes(data)
    assert not readings['1024']['resolved']
    assert readings['16384']['resolved'] and readings['16384']['selected'] == [0]
    assert readings['16384']['improvement'][1, 1] == pytest.approx(0.45 / 16)

def test_memory_includes_metadata_and_falls_back_without_positive_scores():
    ell = np.log(np.full(6, 0.4))
    rec = dict(grid=np.linspace(0, 1, 7), step_sizes=np.ones(7), probe_log_acceptance=[[ell, ell]], selected=selection([(ell, ell), (ell, ell)], 0.5))
    full = capacity({'ALDP': rec}, 272000)['ALDP']
    assert full[0] * len(full[1]) < 500 and len(full[1]) == 6
    records = {'ALDP': rec, 'AP': rec}
    small = capacity(records, 272000)['ALDP']
    assert 0 < small[0] < full[0]
    measured = paired_capacity(records, 'ALDP', {e: small[0] / 2 for e in range(6)})
    assert measured['272000']['trigger'] and (not measured['2785280']['trigger'])
    assert paired_capacity(records, 'ALDP', {e: None for e in range(6)})['272000']['trigger'] is None

def test_time_blocks_and_no_calibration_claim():
    rng = np.random.default_rng(11)
    assert effective_draws(np.ones((2048, 2))) is None
    assert 0 < effective_draws(rng.normal(size=(2048, 2))) <= 2048
    ref = np.log(rng.uniform(0.45, 0.55, size=(2048, 6)))
    ref[::2, 1::2] = np.nan
    ref[1::2, ::2] = np.nan
    shifted = ref.copy()
    shifted[:, 0] -= 0.8
    d = score_pair(ref, shifted, 46.0)
    assert d['current']['score'] < d['retuned']['score'] and d['retuned']['se'] > 0
    assert d['current']['point_skip'] is False
