"""Independent semivariograms, ordinary kriging and reporting evidence gates."""

from . import geostat_kernels as _kernels
from ._geostat.compliance import REPORT_CATEGORIES, classify_deposit_scale, resource_audit
from ._geostat.model import Variogram, fit_variogram
from ._geostat.swath import swath_compare, swath_figure
from .geostat_kernels import (Anisotropy3D, _coordinates, _samples, cross_validate_holes, idw_kernel,
                              kriging_kernel, ordinary_kriging_batch, qkna_analysis, variogram_kernel)

__all__ = [
    "Anisotropy3D", "REPORT_CATEGORIES", "Variogram", "classify_deposit_scale", "cross_validate_holes",
    "experimental_variogram", "fit_variogram", "idw", "idw_kernel", "kriging_kernel", "ordinary_kriging",
    "ordinary_kriging_batch", "qkna_analysis", "resource_audit", "solve", "swath_compare", "swath_figure",
    "variogram_kernel",
]


def solve(factors, rhs):
    """Resolve the kernel solve hook when the single-target estimator runs."""
    return _kernels.solve(factors, rhs)


def experimental_variogram(points, grades, *, bins=12, max_lag=None, sentinel=-99.0,
                           allow_negative=False, anisotropy=None, azimuth=None, dip=None,
                           angle_tolerance=None, bandwidth=None) -> list[dict]:
    """Matheron bins. Direction filters use world ENR degrees and bandwidth."""
    points, grades = _samples(points, grades, sentinel=sentinel, allow_negative=allow_negative)
    if len(points) < 2 or type(bins) is not int or not 1 <= bins <= 1000:
        raise ValueError("at least two locations and 1–1000 lags are required")
    return variogram_kernel(points, grades, bins, max_lag, anisotropy, azimuth, dip, angle_tolerance, bandwidth)


def idw(points, grades, targets, *, power=2.0, neighbors=None, sentinel=-99.0, allow_negative=False,
        anisotropy=None) -> list[float]:
    return idw_kernel(points, grades, targets, power, neighbors, anisotropy,
                      sentinel=sentinel, allow_negative=allow_negative)


def ordinary_kriging(points, grades, support, variogram: Variogram, *, neighbors=None,
                     sentinel=-99.0, allow_negative=False, anisotropy=None) -> dict:
    """Predict a point or block support (equal-weight discretization) and compute QKNA."""
    points, grades = _samples(points, grades, sentinel=sentinel, allow_negative=allow_negative)
    support = _coordinates(support)
    targets = support if len(support) == 1 else [support]
    return kriging_kernel(points, grades, targets, variogram, neighbors, anisotropy, solve)[0]
