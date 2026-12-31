"""Local ENR coordinate frames and GSLIB rotation."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.distance import cdist

from .validation import _array, _coordinates, _finite, _numeric_guard


_SQRT_TINY = math.sqrt(np.finfo(float).tiny)


def _distances(a, b):
    """Repair only distances whose sum of squares can be subnormal or zero."""
    distances = cdist(a, b)
    if distances.min(initial=np.inf) < _SQRT_TINY:
        i, j = np.nonzero(distances < _SQRT_TINY)
        distances[i, j] = np.hypot.reduce(a[i] - b[j], axis=1)
    return distances


def _radians(angle):
    return math.radians(math.remainder(angle, 360.0))


@dataclass(frozen=True, eq=False)
class Anisotropy3D:
    """World-to-local GSLIB rotation, followed by division by the three ranges.

    At zero angles X points east, Y north and Z up. Azimuth is clockwise
    from north towards the local Y axis, dip is positive up and plunge
    rotates the local X/Z plane. An explicit matrix has local axes as rows.
    """

    azimuth: float = 0.0
    dip: float = 0.0
    plunge: float = 0.0
    ranges: tuple = (1.0, 1.0, 1.0)
    convention: str = "gslib"
    rotation_matrix: np.ndarray | None = None

    def __post_init__(self):
        scales = np.asarray(self.ranges, dtype=float)
        if scales.shape != (3,) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("three positive finite anisotropy ranges required")
        if self.convention != "gslib" or not all(map(math.isfinite, (self.azimuth, self.dip, self.plunge))):
            raise ValueError("expected gslib convention and finite angles in degrees")
        if self.rotation_matrix is None:
            a, d, p = map(_radians, (self.azimuth, self.dip, self.plunge))
            ca, cd, cp = map(math.cos, (a, d, p))
            sa, sd, sp = map(math.sin, (a, d, p))
            r1 = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            r2 = np.array([[1, 0, 0], [0, cd, sd], [0, -sd, cd]])
            r3 = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
            rotation = r3 @ r2 @ r1
        else:
            rotation = np.asarray(self.rotation_matrix, dtype=float)
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-10)
                or abs(np.linalg.det(rotation) - 1) > 1e-10):
            raise ValueError("rotation_matrix must be orthogonal with determinant +1")
        # Snapshot caller-owned arrays and keep the rotation read-only.
        object.__setattr__(self, "ranges", tuple(map(float, scales)))
        object.__setattr__(self, "rotation_matrix", np.frombuffer(rotation.tobytes()).reshape(3, 3))

    @property
    def R(self):
        return self.rotation_matrix

    @property
    def key(self):
        return self.R.tobytes(), self.ranges

    @_numeric_guard
    def transform(self, coords):
        coords = _array(coords)
        if coords.shape[-1:] != (3,) or not np.isfinite(coords).all():
            raise ValueError("finite three-dimensional coordinates required")
        # Use the same reduction for single points and batches, including
        # exact nugget hits where a one-ulp displacement would matter.
        return _finite(np.einsum("...j,ij->...i", coords, self.R) / self.ranges, "transformed coordinates")

    def distance(self, delta):
        return _finite(np.hypot.reduce(self.transform(delta), axis=-1), "anisotropic distance")

    @_numeric_guard
    def pairwise_distances(self, a, b):
        a, b = _coordinates(a), _coordinates(b)
        origin = _origin(a)
        return _finite(_distances(self.transform(a - origin), self.transform(b - origin)), "anisotropic distance")


def _origin(points):
    """One permutation-independent origin for samples, supports and search centers."""
    return points.min(axis=0)


def _metric(points, anisotropy, origin=None):
    if anisotropy is None:
        return points
    if not isinstance(anisotropy, Anisotropy3D):
        raise ValueError("expected Anisotropy3D")
    return anisotropy.transform(points if origin is None else points - origin)
