"""Search-neighborhood analysis and block discretization convergence."""

import itertools
import math

import numpy as np

from .anisotropy import _distances, _metric, _origin
from .kriging import _predict
from .search import _octants, _search_limits, _select
from .validation import _finite, _numeric_guard, _samples


def _block_grid(center, size, grid):
    if len(grid) != 3 or any(type(k) is not int or k < 1 for k in grid):
        raise ValueError("three positive integer discretization counts required")
    axes = [c + s * ((np.arange(k) + .5) / k - .5) for c, s, k in zip(center, size, grid)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _relative_change(current, previous):
    if previous == 0:
        return 0.0 if current == 0 else None
    change = (current - previous) / abs(previous)
    if not math.isfinite(change):
        raise ValueError("nonfinite QKNA relative change")
    return change


def _score(prediction):
    slope = prediction["slope_of_regression"]
    if slope is None or prediction["KE"] is None:
        return None
    score = (prediction["KE"] - abs(1 - slope) - prediction["negative_weight_total"]
             - abs(prediction["sk_weight_to_mean"]))
    if not math.isfinite(score):
        raise ValueError("nonfinite QKNA score")
    return score


@_numeric_guard
def qkna_analysis(points, grades, block_center, block_size, variogram, *, solver, factorize,
                  search_radii, min_samples_list, max_samples_list, discretizations=((2, 2, 2),),
                  octant_max=None, max_per_hole=None,
                  hole_ids=None, anisotropy=None, global_mean=None, sentinel=-99.0, allow_negative=False) -> dict:
    """Scan center-based neighborhoods on world-axis block grids.

    Relative convergence changes are signed fractions in supplied grid order.
    Rank at the finest grid, penalizing slope deviation, negative mass and
    reliance on the SK mean. A missing neighborhood has no numeric prediction.
    """
    points, grades = _samples(points, grades, sentinel=sentinel, allow_negative=allow_negative)
    center = np.asarray(block_center, dtype=float)
    size = np.asarray(block_size, dtype=float)
    if (center.shape != (3,) or size.shape != (3,) or not np.isfinite([center, size]).all()
            or (size <= 0).any() or global_mean is not None and not math.isfinite(global_mean)):
        raise ValueError("finite block center, positive dimensions and finite mean required")
    grids = [tuple(grid) for grid in discretizations]
    radii, minima, maxima = map(list, (search_radii, min_samples_list, max_samples_list))
    if not all((grids, radii, minima, maxima)):
        raise ValueError("nonempty QKNA parameter lists required")
    if anisotropy is None:
        anisotropy = variogram.anisotropy
    # Form grid offsets in the local frame before adding sub-ULP support widths.
    reference = _origin(points)
    center = center - reference
    coords = _metric(points - reference, anisotropy)
    key = None if anisotropy is None else anisotropy.key
    origin = _metric(center, anisotropy)
    distances = _finite(_distances(origin[None, :], coords)[0], "search distances")
    supports = [_metric(_block_grid(center, size, grid), anisotropy) for grid in grids]
    rows, convergence = [], []
    predictions = {}
    for radius, minimum, maximum in itertools.product(radii, minima, maxima):
        ids = _search_limits(len(coords), maximum, radius, minimum, max_per_hole, hole_ids, octant_max)
        chosen = _select(coords, origin, np.arange(len(coords)), distances, maximum, radius,
                         max_per_hole, ids, octant_max)
        config = {"search_radius": radius, "min_samples": minimum, "max_samples": maximum,
                  "max_per_hole": max_per_hole, "octant_max": octant_max,
                  "samples_used": len(chosen), "octants_populated": len(np.unique(_octants(coords[chosen] - origin)))}
        if len(chosen) < minimum or maximum is not None and maximum < minimum:
            for grid in grids:
                rows.append(dict(config, discretization=grid, status="insufficient_samples",
                                 estimate=None, variance=None, support_variance=None, KE=None,
                                 slope_of_regression=None, negative_weights=None, negative_weight_total=None,
                                 sk_weight_to_mean=None, score=None))
            continue
        selection = tuple(sorted(chosen))
        if selection not in predictions:
            predictions[selection] = _predict(coords, grades, chosen, supports, variogram, key, solver, factorize,
                                              simple=True, global_mean=global_mean)
        previous = None
        for grid, prediction in zip(grids, predictions[selection]):
            row = dict(config, **prediction, discretization=grid, status="ok")
            row["score"] = _score(prediction)
            if previous is not None:
                convergence.append(dict(config, previous_discretization=previous["discretization"],
                                        discretization=grid,
                                        support_variance_change=_relative_change(row["support_variance"],
                                                                                 previous["support_variance"]),
                                        KE_change=_relative_change(row["KE"], previous["KE"])))
            rows.append(row)
            previous = row
    finest = max(map(math.prod, grids))
    eligible = (r for r in rows if r["score"] is not None and math.prod(r["discretization"]) == finest)
    best = max(eligible, key=lambda r: (r["score"], -r["negative_weights"], -r["samples_used"]), default=None)
    return {"results": rows, "convergence": convergence, "recommendation": best}
