from itertools import product
import numpy as np
import pytest
from bottleneck_replay.gaussian import track_replicas
from bottleneck_replay.label_memory import block_returns, reversal

def swaps(n, j, seed=5):
    a = np.random.default_rng(seed).random((n, j)) < 0.55
    a[::2, 1::2] = False
    a[1::2, ::2] = False
    return a

@pytest.mark.parametrize('j', [1, 3, 6])
def test_block_expectation_matches_enumerated_histories(j):
    histories = [swaps(4, j, s) for s in (8, 11)]
    results, counts = block_returns(np.stack(histories), 4, (1, 2, 4))
    assert list(counts) == [track_replicas(a)[1].sum() for a in histories]
    for L in (1, 2, 4):
        choices = [[a[i:i + L] for a in histories for i in range(t % 2, 4, 2 if L == 1 else L)] for t in range(0, 4, L)]
        exact = np.mean([track_replicas(np.vstack(x))[1].sum() for x in product(*choices)])
        assert results[L] == pytest.approx(exact)

def test_immediate_return_requires_the_same_pair_and_both_parities():
    e = np.zeros((1, 6, 3), dtype=bool)
    e[0, 0, 0] = e[0, 2, 0] = True
    assert reversal(e)['back'] == 1
    e[0, 1, 1] = True
    assert reversal(e)['back'] == 0
    e[0, 3, 1] = e[0, 5, 1] = True
    assert reversal(e)['back'] == 1
    e[0, 4, 2] = True
    assert reversal(e)['back'] == 0
    e[0, 0, 1] = True
    with pytest.raises(ValueError):
        block_returns(e[:, :4], 4, (1, 2, 4))

def test_one_block_is_original_and_independence_preserves_deterministic_paths():
    e = swaps(1024, 6)
    _, counts = block_returns(e[None], 1024, (1, 64))
    assert counts[0] == track_replicas(e)[1].sum()
    e[::2, ::2] = True
    e[1::2, 1::2] = True
    expected = track_replicas(e)[1].sum()
    r, _ = block_returns(e[None], 1024, (1, 2, 4, 8, 64))
    np.testing.assert_allclose(list(r.values()), expected)
    assert reversal(np.zeros_like(e)[None])['fraction'] is None
