"""Input contracts and finite float64 reductions shared by the estimators."""

from functools import wraps
import math

import numpy as np


def _numeric_guard(function):
    """Make arithmetic range errors explicit, including when NumPy warnings are disabled."""
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                return function(*args, **kwargs)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError(f"{function.__name__}: result outside finite float64 range") from exc

    return checked


def _array(values):
    try:
        if isinstance(values, np.ndarray) and values.dtype.kind == "c":
            raise ValueError("real numbers required")
        return np.asarray(values, dtype=float)
    except (TypeError, OverflowError) as exc:
        raise ValueError("finite real numbers required") from exc


def _finite(values, label):
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {label} (float64 overflow)")
    return values


def _scale(values):
    """Scale extreme grades, leaving the usual reduction order and rounding intact."""
    bound = max(abs(float(values.min())), abs(float(values.max())))
    if bound == 0 or 1e-150 <= bound <= 1e150:
        return 1.0
    return bound


def _rmse(errors, weights=None):
    scale = _scale(errors)
    if weights is not None:
        # Normalize the largest weight into [1, 2) before multiplying by
        # squared residuals. Binary scaling preserves ordinary rounding.
        exponent = math.frexp(float(weights.max()))[1] - 1
        weights = np.ldexp(weights, -exponent)
    rmse = math.sqrt(float(np.average((errors / scale) ** 2, weights=weights))) * scale
    if not math.isfinite(rmse):
        raise ValueError("nonfinite RMSE")
    return rmse


def _coordinates(values):
    array = _array(values)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) == 0 or not np.isfinite(array).all():
        raise ValueError("a nonempty finite N×3 coordinate array is required")
    return array


def _has_duplicates(points):
    if len(points) < 2:
        return False
    # A unique first coordinate already proves uniqueness of the triples.
    if len(points) >= 64 and np.unique(points[:, 0]).size == len(points):
        return False
    order = np.lexsort(points.T[::-1])
    same = np.ones(len(order) - 1, dtype=bool)
    for col in points.T:
        sorted_col = col[order]
        same &= sorted_col[1:] == sorted_col[:-1]
        if not same.any():
            return False
    return True


def _samples(points, grades, *, sentinel=-99.0, allow_negative=False):
    points = _coordinates(points)
    grades = _array(grades)
    if grades.shape != (len(points),) or not np.isfinite(grades).all():
        raise ValueError("one finite grade per point is required")
    if not allow_negative:
        if sentinel is not None and np.any(grades == sentinel):
            raise ValueError("missing sentinel grade detected, resolve missing values before estimation")
        if np.any(grades < 0):
            raise ValueError("undeclared negative grade (use allow_negative=True for signed variables)")
    if _has_duplicates(points):
        raise ValueError("duplicate sample locations require explicit declustering or aggregation")
    return points, grades
