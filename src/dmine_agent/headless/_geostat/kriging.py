"""Unit-sill covariance systems, block supports and grouped ordinary kriging."""

from collections import defaultdict
import math
from threading import RLock
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning

from .anisotropy import _distances, _metric, _origin
from .search import _neighborhoods, _search_limits, _supports
from .validation import _finite, _numeric_guard, _scale


def _correlation(h, model, fraction, distance):
    _finite(h, "kriging distance")
    with np.errstate(over="ignore"):
        x = h / distance
    if model == "spherical":
        np.minimum(x, 1, out=x)
        corr = 1 - (1.5 * x - .5 * x * x * x)
    else:
        with np.errstate(over="ignore"):
            corr = 1 + np.expm1(-3 * x)
    corr *= fraction
    corr[h == 0] = 1.0
    return corr


def factor_system(coordinate_bytes, model, fraction, distance, lu_factor):
    """Build a unit-sill saddle point system from an immutable snapshot."""
    coords = np.frombuffer(coordinate_bytes).reshape(-1, 3)
    n = len(coords)
    h = _distances(coords, coords)
    if np.count_nonzero(h <= 1e-12 * h.max()) > n:
        raise ValueError("ill-conditioned kriging system (near-coincident sample locations)")
    system = np.ones((n + 1, n + 1))
    system[:-1, :-1] = _correlation(h, model, fraction, distance)
    system[-1, -1] = 0
    condition = float(np.linalg.cond(system))
    if not math.isfinite(condition) or condition > 1e12:
        raise ValueError(f"ill-conditioned kriging system (condition number {condition:.4g})")
    factors = lu_factor(system)
    for array in (*factors, system):
        array.flags.writeable = False
    return factors, system[:-1, :-1], condition, system


# Python 3.12's warning filters are process-wide. Protect the conversion
# to errors as well as concurrent misses on the same cache key.
_solve_lock = RLock()


def _checked_solve(coords, model_args, key, rhs, exact, solver, factorize):
    try:
        with _solve_lock, warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            lu, covariance, condition, system = factorize(coords, model_args, key)
            if rhs.shape[1] == 1:
                solution = solver(lu, rhs[:, 0])[:, None]
            else:
                solution = solver(lu, rhs)
    except (np.linalg.LinAlgError, LinAlgWarning) as exc:
        raise ValueError(f"ill-conditioned kriging system ({exc})") from exc
    if not np.isfinite(solution).all():
        raise ValueError("ill-conditioned kriging system (nonfinite solution)")
    if exact is not None:
        samples, columns = exact
        solution[:, columns] = 0
        solution[samples, columns] = 1
    w = solution[:-1]
    if (np.abs(w.sum(axis=0) - 1) > 1e-8).any() or (np.abs(w).sum(axis=0) > 1e4).any():
        raise ValueError("ill-conditioned kriging system (unstable weights)")
    scale = np.linalg.norm(system, np.inf) * np.abs(solution).max(axis=0) + np.abs(rhs).max(axis=0)
    residual = np.abs(system @ solution - rhs).max(axis=0) / scale
    if not np.isfinite(residual).all() or (residual > 1e-12).any():
        raise ValueError(f"ill-conditioned kriging system (residual {residual.max():.4g})")
    return solution, covariance, condition, residual


def _distance_order(distances):
    """Use the canonical sample order as a secondary key for tied rows."""
    if distances.shape[0] < 32:
        return np.argsort(distances, axis=1, kind="stable")
    order = np.argsort(distances, axis=1)
    sorted_h = np.take_along_axis(distances, order, axis=1)
    ties = (sorted_h[:, 1:] == sorted_h[:, :-1]).any(axis=1)
    if ties.any():
        order[ties] = np.argsort(distances[ties], axis=1, kind="stable")
    return order


def _support_system(samples, supports, args, simple):
    m, n = len(supports), len(samples)
    rhs = np.ones((n + 1, m + int(simple)), order="F")
    if isinstance(supports, np.ndarray) and supports.ndim == 2:
        distances = _distances(supports, samples).T
        rhs[:-1, :m] = _correlation(distances, *args)
        target = np.ones(m)
    elif isinstance(supports, np.ndarray) and m > 1:
        # Regular block grids share the same number of discretization
        # points. Bound scratch storage for sample/block and block/block
        # distances independently of the number of right-hand sides.
        k = supports.shape[1]
        step = max(1, 262144 // (k * max(k, n)))
        distances = np.empty((n, m), order="F")
        target = np.empty(m)
        for start in range(0, m, step):
            part = slice(start, min(m, start + step))
            blocks = supports[part]
            h = _distances(blocks.reshape(-1, 3), samples).reshape(-1, k, n)
            distances[:, part] = h.mean(axis=1).T
            rhs[:-1, part] = _correlation(h, *args).mean(axis=1).T
            delta = blocks[:, :, None, :] - blocks[:, None, :, :]
            within = np.hypot.reduce(delta, axis=-1)
            target[part] = _correlation(within, *args).mean(axis=(1, 2))
    else:
        distances = np.empty((n, m), order="F")
        target = np.empty(m)
        for i, block in enumerate(supports):
            h = _distances(samples, block)
            distances[:, i] = h.mean(axis=1)
            rhs[:-1, i] = _correlation(h, *args).mean(axis=1)
            target[i] = _correlation(_distances(block, block), *args).mean()
    exact = np.nonzero(distances == 0)
    if simple:
        # The extra RHS [0, 1] gives C^-1 1 / (1' C^-1 1) and
        # multiplier -1 / (1' C^-1 1). Subtract its scaled solution
        # to recover the unconstrained simple-kriging weights.
        rhs[:-1, -1] = 0
    return distances, target, rhs, exact


def _estimates(values, weights, exact):
    scale = _scale(values)
    if scale == 1:
        return values @ weights
    if np.all(values == values[0]):
        return np.full(weights.shape[1], values[0])
    estimates = (values / scale @ weights) * scale
    samples, columns = exact
    estimates[columns] = values[samples]
    return estimates


def _simple_estimates(results, solution, values, global_mean):
    # SK uses an additional RHS. Normalize the intercept and observations
    # together, including the case where only the supplied mean is extreme.
    mean_weight = _finite(solution[-1, :-1] / solution[-1, -1], "SK mean weight")
    for row, amount in zip(results, mean_weight.tolist(), strict=True):
        row["sk_weight_to_mean"] = amount
    if global_mean is None:
        return
    weights = solution[:-1, :-1] - solution[:-1, -1:] * mean_weight
    scale = max(_scale(values), abs(global_mean))
    estimates = ((values / scale) @ weights + (global_mean / scale) * mean_weight) * scale
    for row, value in zip(results, _finite(estimates, "SK estimate").tolist(), strict=True):
        row["sk_estimate"] = value


def _predict(coords, grades, chosen, supports, variogram, key, solver, factorize, *, simple=False, global_mean=None):
    """One factorization per sample set, including differently sized supports."""
    args = variogram.model, variogram.partial_sill / variogram.sill, variogram.range
    # Solve in a canonical order so permutations have the same factorization.
    chosen = chosen[np.lexsort(coords[chosen].T[::-1])]
    samples = coords[chosen]
    m = len(supports)
    distances, target, rhs, exact = _support_system(samples, supports, args, simple)
    solution, covariance, condition, residual = _checked_solve(samples, args, key, rhs, exact, solver, factorize)
    w = solution[:-1, :m]
    if len(samples) == 2:
        # Exchange symmetry and the unbiasedness constraint fix both weights
        # exactly. Apply only after checking the actual solver's residual.
        w[:, rhs[0, :m] == rhs[1, :m]] = .5
    estimated = np.einsum("ij,ij->j", w, covariance @ w)
    cross = np.einsum("ij,ij->j", w, rhs[:-1, :m])
    variance = target - 2 * cross + estimated
    if (variance < -1e-8).any():
        raise ValueError("computed kriging variance is negative beyond numerical tolerance")
    np.maximum(variance, 0, out=variance)
    estimate = _estimates(grades[chosen], w, exact)
    ke = 1 - np.divide(variance, target, out=np.zeros(m), where=target > 0)
    slope = np.divide(cross, estimated, out=np.zeros(m), where=estimated > 1e-14)
    variance *= variogram.sill
    support_variance = target * variogram.sill
    _finite([estimate, variance, support_variance, ke, slope], "kriging result")
    negative = w < -1e-10
    neg_count = negative.sum(axis=0)
    neg_total = -np.sum(w, axis=0, where=negative)
    order = _distance_order(distances.T)
    indices = chosen[order].tolist()
    weights = np.take_along_axis(w.T, order, axis=1).tolist()
    # Convert columns to Python scalars in bulk before assembling records.
    slopes, efficiencies = slope.tolist(), ke.tolist()
    for i in np.flatnonzero(estimated <= 1e-14):
        slopes[i] = None
    for i in np.flatnonzero(target <= 0):
        efficiencies[i] = None
    results = [{"estimate": grade, "weights": wt, "indices": ix,
                "variance": var, "support_variance": support_var,
                "KE": efficiency, "R": sr, "slope_of_regression": sr,
                "condition_number": condition, "residual_norm": err,
                "negative_weights": count, "negative_weight_total": total}
               for grade, wt, ix, var, support_var, efficiency, sr, err, count, total in
               zip(estimate.tolist(), weights, indices, variance.tolist(), support_variance.tolist(),
                   efficiencies, slopes, residual.tolist(), neg_count.tolist(), neg_total.tolist())]
    if simple:
        _simple_estimates(results, solution, grades[chosen], global_mean)
    return results


@_numeric_guard
def kriging_kernel(points, grades, targets, variogram, neighbors, anisotropy, solver,
                   search_radius=None, min_samples=1, max_per_hole=None, hole_ids=None, octant_max=None,
                   *, factorize):
    ids = _search_limits(len(points), neighbors, search_radius, min_samples, max_per_hole, hole_ids, octant_max)
    if anisotropy is None:
        anisotropy = variogram.anisotropy
    origin = None if anisotropy is None else _origin(points)
    coords = _metric(points, anisotropy, origin)
    key = None if anisotropy is None else anisotropy.key
    supports = _supports(targets, anisotropy, origin)
    if (neighbors is None or neighbors >= len(points)) and search_radius is max_per_hole is octant_max is None:
        if len(points) < min_samples:
            raise ValueError("insufficient samples in kriging neighborhood")
        return _predict(coords, grades, np.arange(len(points)), supports, variogram, key, solver, factorize)

    groups = defaultdict(list)
    selections = _neighborhoods(coords, supports, neighbors, search_radius, max_per_hole, ids, octant_max)
    for i, chosen in enumerate(selections):
        if len(chosen) < min_samples:
            raise ValueError(f"insufficient samples in kriging neighborhood for target {i}")
        groups[tuple(sorted(chosen))].append(i)
    results = [None] * len(supports)
    for indices, positions in groups.items():
        subset = (supports[positions] if isinstance(supports, np.ndarray)
                  else [supports[i] for i in positions])
        rows = _predict(coords, grades, np.asarray(indices), subset, variogram, key, solver, factorize)
        for i, row in zip(positions, rows):
            results[i] = row
    return results
