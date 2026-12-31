"""Little-endian reserve geometry and field layout for the VisualMine bridge."""

from collections.abc import Sequence
import os
from struct import pack

from ...camel_ir import require_percent_grade

# 3DMine reads field names in the ANSI code page of Windows.
ANSI = "mbcs" if os.name == "nt" else "gbk"


def _real_array(values, *, bounded=False):
    import numpy as np

    # NumPy promotes mixed bool/int rows to int and discards complex components
    # on conversion to float. Inspect each source before any such conversion.
    if isinstance(values, np.ndarray) and values.dtype.kind not in "iuf":
        raise ValueError("reserve arrays must contain real numbers")
    if bounded and not (4 <= len(values) <= 100000):
        raise ValueError("native reserves mesh exceeds the bridge bounds")
    if isinstance(values, np.ndarray):
        return values
    stack, seen = [values], set()
    while stack:
        item = stack.pop()
        if isinstance(item, np.ndarray):
            if item.dtype.kind not in "iuf":
                raise ValueError("reserve arrays must contain real numbers")
        elif isinstance(item, (bool, complex, np.bool_, np.complexfloating)):
            raise ValueError("boolean and complex values are invalid in reserve geometry")
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            if id(item) not in seen:
                seen.add(id(item))
                stack.extend(item)
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError("reserve arrays must contain real numbers")
    return array


def _pack_reserve_geometry(vertices, faces) -> bytes:
    """Pack contiguous XYZ doubles and triangle records for the little-endian bridge."""
    import numpy as np

    verts = np.ascontiguousarray(_real_array(vertices), dtype="<f8")
    indices = _real_array(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError("vertices must be a finite N×3 array")
    # Validate at the original width. Casting first could turn e.g. 2**32 into vertex 0.
    if (indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in "iu"
            or not indices.size or int(indices.min()) < 0
            or int(indices.max()) >= min(len(verts), 1 << 31)):
        raise ValueError("faces must be valid integer triangle indices")
    packed_faces = np.empty((len(indices), 4), dtype="<i4")
    packed_faces[:, 0] = 3
    packed_faces[:, 1:] = indices
    # Both arrays export C-contiguous buffers. Join directly into the one result allocation.
    return b"".join((verts, packed_faces))


def _reserve_payload(inputs, *, pack_geometry=None):
    import numpy as np
    from ...headless.mesh_firewall import audit_mesh

    require_percent_grade(inputs)
    mesh = inputs["solid_ref"]
    vertices = np.ascontiguousarray(_real_array(mesh["vertices"], bounded=True), dtype="<f8")
    faces = _real_array(mesh["faces"], bounded=True)
    geometry = audit_mesh(vertices, faces)
    if not geometry["ok"]:
        raise ValueError("native reserves requires a valid closed solid")
    labels = [inputs[key] for key in ("density_field", "category_field", "ore_label", "grade_field")]
    fields = [label.encode(ANSI) for label in labels]
    if any(not 0 < len(field) < 64 or b"\0" in field or field.decode(ANSI) != label
           for field, label in zip(fields, labels)):
        raise ValueError("native reserve field exceeds the ANSI ABI bound")
    header = pack("<IIIid64s64s64s64s", 0x31535244, len(vertices), len(faces), 0, 2.7, *fields)
    if pack_geometry is None:
        pack_geometry = _pack_reserve_geometry
    return header + pack_geometry(vertices, faces)
