"""Public array kernels and runtime hooks for cached kriging solves.

Coordinates are east, north and elevation. Ranges and search radii are in
transformed distance units whenever an anisotropy is supplied.
"""

from functools import lru_cache

from scipy.linalg import lu_factor, lu_solve

from ._geostat import cv, kriging, qkna
from ._geostat.anisotropy import Anisotropy3D
from ._geostat.idw import idw_kernel
from ._geostat.validation import _coordinates, _samples
from ._geostat.variogram import variogram_kernel

__all__ = [
    "Anisotropy3D", "cross_validate_holes", "idw_kernel", "kriging_kernel", "lu_factor", "lu_solve",
    "ordinary_kriging_batch", "qkna_analysis", "solve", "variogram_kernel", "_cached_factor",
    "_coordinates", "_samples",
]


def _factor(coordinate_bytes, model, fraction, distance, anisotropy_key):
    return kriging.factor_system(coordinate_bytes, model, fraction, distance, lu_factor)


@lru_cache(maxsize=16)
def _cached_factor(coordinate_bytes, model, fraction, distance, anisotropy_key):
    """Keep immutable local coordinates, model and anisotropy in the key."""
    return _factor(coordinate_bytes, model, fraction, distance, anisotropy_key)


def _factorize(coords, model_args, key):
    # Large one-off neighborhoods should not evict small reusable systems.
    factor = _cached_factor if len(coords) <= 512 else _factor
    return factor(coords.tobytes(), *model_args, key)


def solve(factors, rhs):
    """Single solve entry for either a vector or a matrix of right-hand sides."""
    return lu_solve(factors, rhs)


def kriging_kernel(points, grades, targets, variogram, neighbors, anisotropy, solver,
                   search_radius=None, min_samples=1, max_per_hole=None, hole_ids=None, octant_max=None):
    return kriging.kriging_kernel(points, grades, targets, variogram, neighbors, anisotropy, solver,
                                  search_radius, min_samples, max_per_hole, hole_ids, octant_max,
                                  factorize=_factorize)


def ordinary_kriging_batch(points, grades, targets, variogram, *, neighbors=None, anisotropy=None,
                           sentinel=-99.0, allow_negative=False, search_radius=None, min_samples=1,
                           max_per_hole=None, hole_ids=None, octant_max=None) -> list[dict]:
    """Predict point or block targets in order, sharing LU across identical neighborhoods.

    Block selection uses mean distance to support, as in ordinary_kriging.
    The whole call fails if a target has fewer than min_samples.
    """
    points, grades = _samples(points, grades, sentinel=sentinel, allow_negative=allow_negative)
    return kriging_kernel(points, grades, targets, variogram, neighbors, anisotropy, solve,
                          search_radius, min_samples, max_per_hole, hole_ids, octant_max)


def cross_validate_holes(points, grades, hole_ids, variogram, *, neighbors=None, anisotropy=None,
                         sentinel=-99.0, allow_negative=False, search_radius=None, min_samples=1,
                         max_per_hole=None, octant_max=None) -> dict:
    """Leave each whole drillhole out. Indices in predictions refer to the input."""
    return cv.cross_validate_holes(
        points, grades, hole_ids, variogram, predict=ordinary_kriging_batch, neighbors=neighbors,
        anisotropy=anisotropy, sentinel=sentinel, allow_negative=allow_negative, search_radius=search_radius,
        min_samples=min_samples, max_per_hole=max_per_hole, octant_max=octant_max)


def qkna_analysis(points, grades, block_center, block_size, variogram, *, search_radii, min_samples_list,
                  max_samples_list, discretizations=((2, 2, 2),), octant_max=None, max_per_hole=None,
                  hole_ids=None, anisotropy=None, global_mean=None, sentinel=-99.0, allow_negative=False) -> dict:
    """Scan center-based neighborhoods on world-axis block grids.

    Relative convergence changes are signed fractions in supplied grid order.
    Rank at the finest grid, penalizing slope deviation, negative mass and
    reliance on the SK mean. A missing neighborhood has no numeric prediction.
    """
    return qkna.qkna_analysis(
        points, grades, block_center, block_size, variogram, solver=solve, factorize=_factorize,
        search_radii=search_radii, min_samples_list=min_samples_list, max_samples_list=max_samples_list,
        discretizations=discretizations, octant_max=octant_max, max_per_hole=max_per_hole,
        hole_ids=hole_ids, anisotropy=anisotropy, global_mean=global_mean, sentinel=sentinel,
        allow_negative=allow_negative)
