"""Whole-hole validation with input-relative prediction indices."""

import numpy as np

from .search import _search_limits
from .validation import _finite, _numeric_guard, _rmse, _samples, _scale


@_numeric_guard
def cross_validate_holes(points, grades, hole_ids, variogram, *, predict, neighbors=None, anisotropy=None,
                         sentinel=-99.0, allow_negative=False, search_radius=None, min_samples=1,
                         max_per_hole=None, octant_max=None) -> dict:
    """Leave each whole drillhole out. Indices in predictions refer to the input."""
    points, grades = _samples(points, grades, sentinel=sentinel, allow_negative=allow_negative)
    ids = _search_limits(len(points), neighbors, search_radius, min_samples, max_per_hole, hole_ids, octant_max)
    if ids is None or len(set(ids)) < 2:
        raise ValueError("at least two distinct drillholes required")
    predictions = [None] * len(ids)
    errors = np.empty(len(ids))
    for hole in dict.fromkeys(ids):
        held_out = ids == hole
        training = np.flatnonzero(~held_out)
        rows = predict(points[training], grades[training], points[held_out], variogram,
                       neighbors=neighbors, anisotropy=anisotropy, sentinel=sentinel,
                       allow_negative=allow_negative, search_radius=search_radius,
                       min_samples=min_samples, max_per_hole=max_per_hole,
                       hole_ids=ids[training], octant_max=octant_max)
        for i, row in zip(np.flatnonzero(held_out), rows):
            indices = training[row["indices"]]
            errors[i] = row["estimate"] - grades[i]
            row.update(index=int(i), hole_id=hole, indices=indices.tolist(), training_hole_ids=ids[indices].tolist(),
                       observed=float(grades[i]), error=float(errors[i]))
            predictions[i] = row
    _finite(errors, "cross-validation error")
    scale = _scale(errors)
    scaled = errors / scale
    bias = float(scaled.mean()) * scale
    mae = float(np.abs(scaled).mean()) * scale
    rmse = _rmse(errors)
    _finite([bias, mae, rmse], "cross-validation metrics")
    return {"predictions": predictions, "n_holes": len(set(ids)), "bias": bias, "mae": mae, "rmse": rmse}
