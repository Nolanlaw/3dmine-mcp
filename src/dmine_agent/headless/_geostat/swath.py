"""Shared-edge swath comparisons and plotting."""

import math
from numbers import Real

import numpy as np

from .validation import _array, _coordinates, _finite, _numeric_guard, _scale


def _sentinels(sentinel, exclude_sentinel, sentinel_values):
    if sentinel_values is None:
        values = ()
    else:
        values = _array(sentinel_values)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("expected a sequence of finite sentinel values")
    if sentinel is not None and (not isinstance(sentinel, Real) or not math.isfinite(sentinel)):
        raise ValueError("finite sentinel required")
    if exclude_sentinel and sentinel is not None:
        return (*values, sentinel)
    return values


def _prepare(xyz, values, weights, volumes, sg, grade_unit, sentinel, exclude, allow_signed):
    xyz, values = _array(xyz), _array(values)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or values.shape != (len(xyz),):
        raise ValueError("aligned swath coordinates and values required")
    if len(exclude):
        keep = ~np.isin(values, exclude)
        if not keep.any():
            raise ValueError("no swath values remain after sentinel exclusion")

        def aligned(data):
            if data is None:
                return None
            data = _array(data)
            if data.shape != keep.shape:
                raise ValueError("aligned swath weights or volumes required")
            return data[keep]

        weights, volumes = aligned(weights), aligned(volumes)
        if sg is not None:
            sg = np.broadcast_to(_array(sg), keep.shape)[keep]
        xyz, values = xyz[keep], values[keep]
    xyz = _coordinates(xyz)
    _finite(values, "swath grade")
    if not allow_signed:
        if sentinel is not None and (values == sentinel).any():
            raise ValueError(f"undeclared sentinel grade {sentinel:g} in swath (use exclude_sentinel=True)")
        if (values < 0).any():
            raise ValueError("negative swath grade (use allow_signed=True for signed variables)")
    return xyz, _swath_support(values, weights, volumes, sg, grade_unit, allow_signed)


def _swath_support(values, weights, volumes, sg, grade_unit, allow_signed=False):
    def validate(data):
        w = _array(data)
        if w.shape != values.shape or not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
            raise ValueError("aligned nonnegative finite swath weights with positive total required")
        return w

    measures = {}
    if volumes is None:
        if sg is not None:
            raise ValueError("swath SG requires volumes")
        w = None if weights is None else validate(weights)
    else:
        if weights is not None:
            raise ValueError("choose either explicit swath weights or physical volumes")
        measures["volume"] = w = validate(volumes)
        if sg is not None:
            density = np.broadcast_to(_array(sg), values.shape)
            if not np.isfinite(density).all() or (density <= 0).any():
                raise ValueError("positive finite SG required")
            upper = {"percent": 100., "fraction": 1., "g/t": 1e6}.get(grade_unit)
            if upper is None or (values < (-upper if allow_signed else 0)).any() or (values > upper).any():
                raise ValueError("invalid swath grade or grade unit")
            mass = validate(w * density)
            if ((w > 0) & (mass == 0)).any():
                raise ValueError("swath mass underflow")
            measures["mass"] = w = mass
            measures["metal"] = w * (values / upper)
    # Ordinary supports can share one product across all three axes. For
    # extreme dynamic ranges, scale within each bin to preserve small bins.
    extreme = _scale(values) != 1 or (w is not None and _scale(w) != 1)
    product = None if extreme or w is None else w * values
    return w, values, product, measures, extreme


def _normalize_by_bin(data, index, n):
    scales = np.zeros(n)
    np.maximum.at(scales, index, np.abs(data))
    scales[scales == 0] = 1
    return data / scales[index], scales


def _swath_bins(coord, edges, support):
    w, values, product, measures, extreme = support
    n = len(edges) - 1
    if n == 1:
        index = np.zeros(len(coord), dtype=np.intp)
    elif (np.diff(edges) <= 0).any():
        index = np.minimum(np.searchsorted(edges, coord, side="right") - 1, n - 1)
    else:
        # Correct floating point rounding on either side of a linspace edge.
        index = ((coord - edges[0]) / (edges[-1] - edges[0]) * n).astype(np.intp)
        np.clip(index, 0, n - 1, out=index)
        index -= coord < edges[index]
        index += (index < n - 1) & (coord >= edges[index + 1])
    count = np.bincount(index, minlength=n)
    scale = None
    if extreme:
        values, scale = _normalize_by_bin(values, index, n)
        if w is not None:
            w, _ = _normalize_by_bin(w, index, n)
            product = w * values
    total = count if w is None else np.bincount(index, weights=w, minlength=n)
    sums = np.bincount(index, weights=values if w is None else product, minlength=n)
    means = np.divide(sums, total, out=np.zeros(n), where=total > 0)
    if scale is not None:
        means = np.clip(means, -1, 1) * scale
    _finite(total, "swath weight sum")
    _finite(means, "swath mean")
    totals = {}
    for name, data in measures.items():
        by_bin = total if data is w else np.bincount(index, weights=data, minlength=n)
        if not np.isfinite(by_bin).all() or not math.isclose(by_bin.sum(), data.sum(), rel_tol=1e-10):
            raise ValueError(f"swath {name} conservation failed")
        totals[name] = by_bin
    return count, total, means, totals


def _rows(edges, measured, modeled):
    na, wa, ma, ta = measured
    nb, wb, mb, tb = modeled
    totals = {f"observed_{k}": v for k, v in ta.items()} | {f"estimated_{k}": v for k, v in tb.items()}
    bias = _finite(mb - ma, "swath bias")
    left, right, delta = ma.tolist(), mb.tolist(), bias.tolist()
    for i in np.flatnonzero(wa == 0):
        left[i] = delta[i] = None
    for i in np.flatnonzero(wb == 0):
        right[i] = delta[i] = None
    bounds = edges.tolist()
    rows = [{"lo": lo, "hi": hi, "observed_n": a, "estimated_n": b,
             "observed": x, "estimated": y, "bias": d}
            for lo, hi, a, b, x, y, d in zip(bounds, bounds[1:], na.tolist(), nb.tolist(), left, right, delta)]
    for name, data in totals.items():
        for row, value in zip(rows, data.tolist(), strict=True):
            row[name] = value
    return rows


@_numeric_guard
def swath_compare(observed_xyz, observed, estimated_xyz, estimated, *, bins=10,
                  observed_weights=None, estimated_weights=None, observed_volumes=None,
                  estimated_volumes=None, observed_sg=None, estimated_sg=None, grade_unit="percent",
                  sentinel=-99.0, allow_signed=False, exclude_sentinel=False, sentinel_values=None) -> dict:
    """Shared edges and independent means. Volumes (m³) enable volume weighting.

    Adding SG (t/m³) enables mass weighting and checked mass and contained
    metal totals in tonnes per bin, independently for each support and axis.
    Negative grades and undeclared sentinels are rejected by default.
    exclude_sentinel or sentinel_values drops aligned rows independently on
    each side. allow_signed permits residuals, including -99 unless excluded.
    """
    if type(bins) is not int or not 1 <= bins <= 1000:
        raise ValueError("1–1000 swath bins required")
    if type(allow_signed) is not bool or type(exclude_sentinel) is not bool:
        raise ValueError("swath sentinel and signed options must be boolean")
    exclude = _sentinels(sentinel, exclude_sentinel, sentinel_values)
    observed_xyz, measured = _prepare(observed_xyz, observed, observed_weights, observed_volumes,
                                      observed_sg, grade_unit, sentinel, exclude, allow_signed)
    estimated_xyz, modeled = _prepare(estimated_xyz, estimated, estimated_weights, estimated_volumes,
                                      estimated_sg, grade_unit, sentinel, exclude, allow_signed)
    result = {}
    for axis, label in enumerate("XYZ"):
        a, b = observed_xyz[:, axis], estimated_xyz[:, axis]
        low, high = min(a.min(), b.min()), max(a.max(), b.max())
        edges = np.linspace(low, high, bins + 1) if high > low else np.array([low, high])
        _finite(edges, "swath bin edges")
        result[label] = _rows(edges, _swath_bins(a, edges, measured), _swath_bins(b, edges, modeled))
    return result


def swath_figure(swaths, *, value_label="Grade"):
    """Render swath comparison tables as a three-panel Matplotlib Figure."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 3.6), layout="constrained")
    axes = figure.subplots(1, 3, sharey=True)
    for axis, label in zip(axes, "XYZ"):
        rows = swaths[label]
        midpoints = [row["lo"] * .5 + row["hi"] * .5 for row in rows]
        for key, color, marker in (("observed", "#1d5973", "o"), ("estimated", "#bc5621", "s")):
            values = [row[key] if row[key] is not None else np.nan for row in rows]
            axis.plot(midpoints, values, color=color, marker=marker, markersize=4, label=key.title())
        axis.set(xlabel=label)
        axis.grid(axis="y", alpha=.22)
    axes[0].set_ylabel(value_label)
    axes[0].legend()
    return figure
