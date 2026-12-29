from pathlib import Path
import jax
import numpy as np
from bottleneck_replay.protocol import FrozenKernel

def save_kernel(path, kernel):
    np.savez(path, *jax.device_get(jax.tree_util.tree_leaves(kernel.parameters)), task=kernel.task_id, ladder=kernel.ladder, h=kernel.step_sizes, mask=kernel.accelerated)

def restore_kernel(path, backend, task):
    template = backend.initial_parameters(task, np.random.default_rng(0))
    leaves, tree = jax.tree_util.tree_flatten(template)
    with np.load(Path(path), allow_pickle=False) as data:
        if int(data['task']) != task or len(data.files) != len(leaves) + 4:
            raise ValueError('checkpoint task or architecture mismatch')
        arrays = [data[f'arr_{j}'] for j in range(len(leaves))]
        if any((x.shape != y.shape or x.dtype != y.dtype or (not np.isfinite(x).all()) for x, y in zip(arrays, leaves))):
            raise ValueError('invalid transport parameters')
        return FrozenKernel(jax.tree_util.tree_unflatten(tree, arrays), task, tuple(data['ladder']), tuple(data['h']), tuple(data['mask']))
