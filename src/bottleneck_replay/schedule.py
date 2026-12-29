import numpy as np
from scipy.interpolate import PchipInterpolator
from .ledger import rejection_vector

def validate_ladder(ladder):
    grid = np.asarray(ladder, dtype=np.float64)
    if grid.ndim != 1 or len(grid) < 2 or grid[0] != 0.0 or (grid[-1] != 1.0) or (not np.all(np.diff(grid) > 0.0)):
        raise ValueError('Expected strictly increasing ladder coordinates from 0 to 1')
    return grid

def tune_schedule(ladder, rejection):
    grid = validate_ladder(ladder)
    rates = rejection_vector(rejection)
    if len(rates) != len(grid) - 1:
        raise ValueError('Expected one rejection probability per ladder interval')
    if np.all(rates == rates[0]):
        return grid.copy()
    scaled = rates / np.max(rates)
    cumulative = np.r_[0.0, np.cumsum(scaled)]
    if np.any(np.diff(cumulative) == 0):
        cumulative = np.r_[0.0, np.cumsum(scaled + 1e-06)]
    levels = np.linspace(0.0, 1.0, len(grid))
    updated = PchipInterpolator(cumulative / cumulative[-1], grid)(levels)
    updated[0], updated[-1] = (grid[0], grid[-1])
    return validate_ladder(updated)
