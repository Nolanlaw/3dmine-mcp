"""Spherical and exponential models and weighted profile fitting."""

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.optimize import least_squares, minimize_scalar, nnls

from .anisotropy import Anisotropy3D
from .validation import _array, _finite, _numeric_guard, _rmse, _scale


@dataclass(frozen=True)
class Variogram:
    model: str
    nugget: float
    partial_sill: float
    range: float
    anisotropy: Anisotropy3D | None = None

    def __post_init__(self):
        if self.anisotropy is not None and not isinstance(self.anisotropy, Anisotropy3D):
            raise ValueError("expected Anisotropy3D")
        if self.model not in {"spherical", "exponential"}:
            raise ValueError("expected a spherical or exponential model")
        if not all(math.isfinite(v) for v in (self.nugget, self.partial_sill, self.sill, self.range)):
            raise ValueError("nonfinite variogram parameters")
        if self.nugget < 0 or self.partial_sill < 0 or self.sill <= 0 or self.range <= 0:
            raise ValueError("positive total sill/range and nonnegative components required")

    @property
    def sill(self):
        return self.nugget + self.partial_sill

    def semivariance(self, distances):
        distances = _finite(_array(distances), "variogram distance")
        if (distances < 0).any():
            raise ValueError("variogram distances must be nonnegative")
        # Both models have reached the sill beyond this ratio.
        with np.errstate(over="ignore"):
            h = np.minimum(distances / self.range, 256.)
        if self.model == "spherical":
            x = np.minimum(h, 1)
            structure = 1.5 * x - 0.5 * x**3
        else:
            # Practical range, using the conventional 3 × e-folding distance.
            structure = -np.expm1(-3 * h)
        return _finite(np.where(distances == 0, 0, self.nugget + self.partial_sill * structure), "semivariance")

    def covariance(self, distances):
        return self.sill - self.semivariance(distances)


@_numeric_guard
def fit_variogram(experimental, model: str) -> dict:
    """Profile the range, then refine the best weighted nonnegative fit."""
    experimental = list(experimental)
    lag = np.asarray([row["lag"] for row in experimental], dtype=float)
    gamma = np.asarray([row["gamma"] for row in experimental], dtype=float)
    pairs = np.asarray([row["pairs"] for row in experimental], dtype=float)
    if (len(lag) < 3 or len(np.unique(lag)) < 3 or not np.isfinite([lag, gamma, pairs]).all()
            or np.any(lag <= 0) or np.any(gamma < 0) or np.any(pairs <= 0) or gamma.max() <= 0):
        raise ValueError("fit requires three populated positive lag distances and nonzero grade variation")
    pairs = pairs / _scale(pairs)
    weight = np.sqrt(pairs / pairs.max())
    yscale, xscale = gamma.max(), lag.max()
    x, y = lag / xscale, gamma / yscale
    baseline = float(np.average(y, weights=pairs))
    low, high = max(float(x.min()) / 16, np.finfo(float).eps), 64.0

    def structure(distance):
        return Variogram(model, 0, 1, distance).semivariance(x)

    def residual(parameters):
        nugget, sill, distance = parameters
        return (nugget + sill * structure(distance) - y) * weight

    def profile(distance):
        # For a fixed range only the two linear coefficients are unknown.
        shape = structure(distance)
        if np.ptp(shape) < 1e-12:
            return baseline, 0.0, distance
        (n, s), _ = nnls(np.column_stack((weight, weight * shape)), weight * y)
        return n, s, distance

    def loss(parameters):
        err = residual(parameters)
        return float(err @ err)

    best = (baseline, 0.0, 1.0)
    grid = np.unique(np.r_[np.geomspace(low, high, 97), np.linspace(0.05, 2, 80), x[x >= low]])
    if np.ptp(y) > 0:
        candidates = [profile(a) for a in grid]
        i = int(np.argmin([loss(p) for p in candidates]))
        refined = minimize_scalar(lambda a: loss(profile(a)), method="bounded",
                                  bounds=(grid[max(0, i - 1)], grid[min(i + 1, len(grid) - 1)]),
                                  options={"xatol": 1e-13})
        starts = [profile(refined.x), candidates[i], profile(1.5), profile(.5)]
        best = min([best, *starts], key=loss)
        for start in starts:
            fit = least_squares(residual, start, bounds=((0, 0, low), (np.inf, np.inf, high)),
                                ftol=1e-13, xtol=1e-13, gtol=1e-13)
            if fit.success and loss(fit.x) < loss(best):
                best = fit.x
    n, s, a = best
    fitted = Variogram(model, float(n * yscale), float(s * yscale), float(a * xscale))
    err = fitted.semivariance(lag) - gamma
    # Sensitivity to log(range) is unit independent. One unsaturated spherical
    # lag alone cannot distinguish range from a change in nugget and sill.
    h = x / a
    if model == "spherical":
        h = np.minimum(h, 1)
        derivative = 1.5 * h * (h**2 - 1)
    else:
        derivative = -3 * h * np.exp(-3 * h)
    jac = np.column_stack((weight, weight * structure(a), weight * s * derivative))
    rank = int(np.linalg.matrix_rank(jac))
    pure = bool(s < 1e-6 * (n + s))
    at_bound = bool(a <= low * (1 + 1e-7) or a >= high * (1 - 1e-7))
    return {"variogram": {k: v for k, v in asdict(fitted).items() if v is not None},
            "weighted_rmse": _rmse(err, pairs),
            "pure_nugget": pure, "range_identifiable": not pure and rank == 3 and not at_bound,
            "fit_diagnostics": {"jacobian_rank": rank, "range_at_bound": at_bound,
                                "range_bounds": [float(low * xscale), float(high * xscale)],
                                "nugget_at_bound": bool(n == 0), "partial_sill_at_bound": bool(s == 0)},
            "lag_count": len(lag)}
