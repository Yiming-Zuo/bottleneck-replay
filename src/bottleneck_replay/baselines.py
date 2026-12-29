import io
import pickle
from dataclasses import dataclass, replace
import numpy as np

def parameter_vector(parameters):
    if hasattr(parameters, 'shape'):
        return parameters.reshape(-1)
    from jax.flatten_util import ravel_pytree
    return ravel_pytree(parameters)[0]

class MemoryBudgetExceeded(ValueError):

    def __init__(self, required_bytes, budget_bytes):
        super().__init__(f'Retained state requires {required_bytes} bytes; budget is {budget_bytes}')
        self.required_bytes = required_bytes
        self.budget_bytes = budget_bytes

@dataclass(frozen=True)
class DiagonalEWC:
    strength: float
    terms: tuple = ()

    def consolidate(self, parameters, path_scores, budget_bytes):
        anchor = np.array(parameter_vector(parameters), copy=True)
        scores = np.asarray(path_scores)
        if scores.ndim != 2 or not scores.shape[0] or scores.shape[1] != anchor.size or (not np.isfinite(scores).all()) or (not np.isfinite(anchor).all()):
            raise ValueError('expected finite per-path scores in parameter-vector order')
        fisher = np.mean(np.square(scores, dtype=np.float64), axis=0).astype(anchor.dtype)
        if not np.isfinite(fisher).all():
            raise ValueError('non-finite Fisher diagonal')
        updated = replace(self, terms=(*self.terms, (anchor, fisher)))
        if updated.nbytes > budget_bytes:
            raise MemoryBudgetExceeded(updated.nbytes, budget_bytes)
        return updated

    def penalty(self, parameters):
        theta = parameter_vector(parameters)
        return 0.5 * self.strength * sum(((fisher * (theta - anchor) ** 2).sum() for anchor, fisher in self.terms))

    def to_bytes(self):
        output = io.BytesIO()
        np.save(output, np.asarray(self.strength, dtype='<f8'), allow_pickle=False)
        for anchor, fisher in self.terms:
            np.save(output, anchor, allow_pickle=False)
            np.save(output, fisher, allow_pickle=False)
        return output.getvalue()

    @property
    def nbytes(self):
        return len(self.to_bytes())

def pack_checkpoint(parameters, deployment):
    return pickle.dumps((parameters, deployment), protocol=5)

def unpack_checkpoint(blob):
    return pickle.loads(blob)
