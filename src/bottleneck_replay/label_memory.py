from functools import lru_cache
import numpy as np

@lru_cache(maxsize=8)
def _moves(edges):
    patterns = np.arange(1 << edges)[:, None]
    active = (patterns >> np.arange(edges) & 1).astype(np.int32)
    delta = np.pad(active, ((0, 0), (0, 1))) - np.pad(active, ((0, 0), (1, 0)))
    site, phase = np.divmod(np.arange(3 * (edges + 1)), 3)
    dest = site + delta[:, site]
    after = np.where(dest == 0, 1, np.where((dest == edges) & (phase == 1), 2, phase))
    return ((3 * dest + after).astype(np.int16), ((dest == 0) & (phase == 2)).astype(np.int32))

def _average(dest, reward):
    m, n = dest.shape
    mat = np.zeros((n + 1, n + 1))
    idx = dest + n * np.arange(n, dtype=np.int32)
    mat[:n, :n] = np.bincount(idx.ravel(), minlength=n * n).reshape(n, n) / m
    mat[:n, n] = reward.mean(axis=0)
    mat[n, n] = 1
    return mat

def _expected(mat, blocks):
    initial = np.arange(0, len(mat) - 1, 3)
    initial[0] = 1
    return float(np.linalg.matrix_power(mat, blocks)[initial, -1].sum())

def block_returns(events, horizon, sizes=(1, 2, 4, 16, 64, 256, 1024, 4096, 8192)):
    e = np.asarray(events)
    if e.ndim != 3 or e.dtype != np.bool_:
        raise ValueError('expected boolean repeats by steps by edges')
    r, t, j = e.shape
    if not r or not 1 <= j <= 12 or t < 2 or t & t - 1 or (horizon < t) or horizon % t:
        raise ValueError('need power-of-two trace lengths and whole horizons')
    if np.any(e[:, ::2, 1::2]) or np.any(e[:, 1::2, ::2]):
        raise ValueError('off-parity exchange')
    if any((x < 1 or x > t or x & x - 1 for x in sizes)):
        raise ValueError('invalid block length')
    codes = e.reshape(-1, j).astype(np.int32) @ (1 << np.arange(j, dtype=np.int32))
    states, scores = _moves(j)
    dest, reward = (states[codes], scores[codes])
    even, odd = (_average(dest[p::2], reward[p::2]) for p in (0, 1))
    result = {1: _expected(even @ odd, horizon // 2)}
    length = 1
    while length < t:
        first = dest[::2]
        reward = reward[::2] + np.take_along_axis(reward[1::2], first, axis=1)
        dest = np.take_along_axis(dest[1::2], first, axis=1)
        length *= 2
        if length in sizes or length == t:
            result[length] = _expected(_average(dest, reward), horizon // length)
    initial = np.arange(0, 3 * (j + 1), 3)
    initial[0] = 1
    return (result, reward[:, initial].sum(axis=1))

def reversal(events):
    e = np.asarray(events)
    if e.ndim != 3 or e.dtype != np.bool_ or e.shape[1] < 4 or e.shape[1] % 2 or e[:, ::2, 1::2].any() or e[:, 1::2, ::2].any():
        raise ValueError('invalid accepted events')
    per_edge = []
    for i in range(e.shape[2]):
        p = i % 2
        a = e[:, p::2, i]
        adjacent = [k for k in (i - 1, i + 1) if 0 <= k < e.shape[2]]
        stay = ~e[:, :, adjacent].any(axis=-1)
        first = a[:, :-1]
        back = first & a[:, 1:] & stay[:, 1 + p:-1:2]
        count = int(first.sum())
        null_by_repeat = first.sum(axis=1) * a.mean(axis=1) * stay[:, 1 - p::2].mean(axis=1)
        per_edge.append((count, int(back.sum()), float(null_by_repeat.sum())))
    total, actual, independent = np.sum(per_edge, axis=0)
    return dict(eligible=int(total), back=int(actual), by_edge=per_edge, fraction=float(actual / total) if total else None, independent=float(independent / total) if total else None)
