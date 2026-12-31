"""Resource block integrity, reporting evidence, mass balance and scale classification."""

import math

import numpy as np

from .validation import _numeric_guard


REPORT_CATEGORIES = {
    "GB/T 17766-2020": {
        "resource": {"探明资源量", "控制资源量", "推断资源量"},
        "reserve": {"证实储量", "可信储量"},
    },
    "JORC 2012": {
        "resource": {"Measured", "Indicated", "Inferred"},
        "reserve": {"Proved", "Probable"},
    },
}


def _number(value):
    return type(value) in {int, float} and math.isfinite(value)


# DZ/T 0400-2022, Annex A, table A.1. Lower bounds are inclusive, in tonnes.
# Iron is classified on ore tonnage, the other entries on contained metal.
_SCALE_LIMITS = {
    "铜": (100_000, 500_000), "铅": (100_000, 500_000), "锌": (100_000, 500_000),
    "镍": (20_000, 100_000), "钴": (2_000, 20_000), "锡": (5_000, 40_000),
    "岩金": (5, 20), "砂金": (2, 8), "银": (200, 1_000),
    "贫铁矿": (10_000_000, 100_000_000), "富铁矿": (5_000_000, 50_000_000),
}
_COMMODITIES = {
    "cu": "铜", "pb": "铅", "zn": "锌", "ni": "镍", "co": "钴", "sn": "锡", "ag": "银",
    "au": "岩金", "金": "岩金", "fe": "贫铁矿", "铁": "贫铁矿", "贫铁": "贫铁矿", "富铁": "富铁矿",
}


def _commodity_name(commodity):
    if not isinstance(commodity, str):
        raise ValueError("expected a commodity name or symbol")
    key = commodity.strip().casefold().removesuffix("矿")
    name = _COMMODITIES.get(key, key)
    if name not in _SCALE_LIMITS:
        raise ValueError(f"unsupported commodity for DZ/T 0400-2022: {commodity}")
    return name


def classify_deposit_scale(commodity: str, metal_tonnes: float) -> dict:
    """Apply Annex A to the supplied total. Fe takes ore tonnes and defaults
    to 贫铁矿, Au defaults to 岩金. Use 富铁矿 or 砂金 for the other subtypes.
    """
    name = _commodity_name(commodity)
    if not _number(metal_tonnes) or metal_tonnes < 0:
        raise ValueError("nonnegative finite tonnage required")
    medium, large = _SCALE_LIMITS[name]
    scale = "大型" if metal_tonnes >= large else "中型" if metal_tonnes >= medium else "小型"
    return {"standard": "DZ/T 0400-2022", "commodity": name, "scale": scale,
            "basis": "ore_tonnes" if name.endswith("铁矿") else "metal_tonnes",
            "tonnes": metal_tonnes, "medium_min_tonnes": medium, "large_min_tonnes": large}


def _check_block_overlap(centres, sizes):
    """Median-split bounding boxes prune disjoint groups before exact leaf tests."""
    lo, hi = centres - sizes / 2, centres + sizes / 2
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo >= hi).any():
        raise ValueError("block extent cannot be represented at this coordinate precision")
    volumes = sizes.prod(axis=1)
    typical = np.median(sizes, axis=0)

    def build(index):
        children = ()
        if len(index) > 16:
            axis = np.argmax(np.ptp(centres[index], axis=0) / typical)
            middle = len(index) // 2
            ordered = index[np.argpartition(centres[index, axis], middle)]
            children = (build(ordered[:middle]), build(ordered[middle:]))
        return index, lo[index].min(axis=0), hi[index].max(axis=0), children

    def check(left, right):
        i, low_i, high_i, children_i = left
        j, low_j, high_j, children_j = right
        if (high_i <= low_j).any() or (high_j <= low_i).any():
            return
        if left is right and children_i:
            a, b = children_i
            check(a, a)
            check(b, b)
            check(a, b)
        elif children_i and len(i) >= len(j):
            for child in children_i:
                check(child, right)
        elif children_j:
            for child in children_j:
                check(left, child)
        else:
            ends = np.minimum(hi[i, None], hi[j])
            starts = np.maximum(lo[i, None], lo[j])
            intersection = np.maximum(0, ends - starts).prod(axis=2)
            threshold = 1e-9 * np.minimum(volumes[i, None], volumes[j])
            if ((i[:, None] != j) & (intersection > threshold)).any():
                raise ValueError("overlapping blocks would double count resource volume")

    root = build(np.arange(len(centres)))
    check(root, root)


def _check_blocks(blocks):
    ids, geometry = set(), []
    fields = ("x", "y", "z", "dx", "dy", "dz")
    for block in blocks:
        if "id" in block:
            key = block["id"]
            if not (_number(key) or isinstance(key, str) and key.strip()):
                raise ValueError("invalid block id")
            if key in ids:
                raise ValueError(f"duplicate block id: {key}")
            ids.add(key)
        for field in ("SG_unit", "density_unit"):
            if field in block:
                unit = str(block[field]).strip().lower().replace("³", "3")
                if unit not in {"t/m3", "g/cm3", "sg", "dimensionless"}:
                    raise ValueError("unsupported or conflicting density unit")
        if any(k in block for k in fields):
            if not all(_number(block.get(k)) for k in fields):
                raise ValueError("finite block coordinates and dimensions required")
            values = [block[k] for k in fields]
            volume = math.prod(values[3:])
            declared = block["volume_m3"]
            if (min(values[3:]) <= 0 or not math.isfinite(volume) or volume <= 0
                    or abs(volume - declared) > 1e-9 + 1e-6 * declared):
                raise ValueError("positive block dimensions consistent with volume_m3 required")
            geometry.append(values)
    if any(b.get(k) in ids for b in blocks for k in ("parent", "parent_id")):
        raise ValueError("parent and child blocks cannot both contribute to a resource")
    if len(geometry) > 1:
        data = np.asarray(geometry, dtype=float)
        _check_block_overlap(data[:, :3], data[:, 3:])


def _coverage(blocks, grade_upper):
    if not blocks:
        raise ValueError("no blocks to audit")
    if any(not _number(block.get("volume_m3")) or block["volume_m3"] <= 0 for block in blocks):
        raise ValueError("positive m³ volumes required for all blocks")
    _check_blocks(blocks)
    density_ok = [_number(block.get("SG")) and block["SG"] > 0 for block in blocks]
    total = math.fsum(block["volume_m3"] for block in blocks)
    coverage = math.fsum(block["volume_m3"] for block, ok in zip(blocks, density_ok) if ok) / total
    missing = []
    if not all(density_ok):
        missing.append("SG")
    if any(not _number(b.get("grade")) or not 0 <= b["grade"] <= grade_upper for b in blocks):
        missing.append("grade")
    return missing, sum(density_ok) / len(blocks), coverage


def _evidence(blocks, standard, category, categories, kind, evidence):
    missing = []
    required = ["density_basis", "classification_basis", "economic_extraction_basis"]
    if kind == "reserve":
        required += ["modifying_factors", "technical_study", "source_resource_category"]
    if standard == "JORC 2012":
        required += ["competent_person"]
    missing.extend(key for key in required if not isinstance(evidence.get(key), str) or not evidence[key].strip())
    source = evidence.get("source_resource_category") if kind == "reserve" else category
    if any(b[field] != source for b in blocks for field in ("category", "resource_category") if field in b):
        missing.append("block_resource_category_mismatch")
    if kind == "reserve" and isinstance(source, str) and source:
        ineligible = {"Inferred", "推断资源量"}
        if source not in categories["resource"] - ineligible:
            missing.append("eligible_source_resource_category")
        proved = {"Proved": "Measured", "证实储量": "探明资源量"}
        if category in proved and source != proved[category]:
            missing.append("proved_requires_measured_resource")
    return missing


def _mass_balance(blocks, cutoff, grade_upper):
    selected = [(b["volume_m3"] * b["SG"], b["grade"]) for b in blocks if b["grade"] >= cutoff]
    try:
        tonnes = math.fsum(t for t, _ in selected)
        metal = math.fsum(t * (grade / grade_upper) for t, grade in selected)
    except OverflowError as exc:
        raise ValueError("resource tonnage overflow") from exc
    if not math.isfinite(tonnes) or not 0 <= metal <= tonnes + 1e-9:
        raise ValueError("contained metal violates ore mass balance")
    return {"tonnes": tonnes, "contained_metal_tonnes": metal, "selected_blocks": len(selected)}


def _deposit_scale(commodity, receipt):
    name = _commodity_name(commodity)
    key = "tonnes" if name.endswith("铁矿") else "contained_metal_tonnes"
    return classify_deposit_scale(name, receipt[key])


@_numeric_guard
def resource_audit(blocks, *, standard, category, evidence, grade_unit="percent", cutoff=0.0,
                   commodity=None) -> dict:
    """Audit computational prerequisites and declared classification evidence."""
    categories = REPORT_CATEGORIES.get(standard, {})
    kind = next((label for label, values in categories.items() if category in values), None)
    blocks = list(blocks)
    if not kind or grade_unit not in {"percent", "fraction", "g/t"} or not _number(cutoff) or cutoff < 0:
        raise ValueError("invalid reporting standard, category, grade unit or cutoff")
    grade_upper = {"percent": 100.0, "fraction": 1.0, "g/t": 1_000_000.0}[grade_unit]
    missing, count_coverage, coverage = _coverage(blocks, grade_upper)
    missing.extend(_evidence(blocks, standard, category, categories, kind, evidence))
    receipt = {"status": "blocked" if missing else "computed", "standard": standard, "category": category,
               "arithmetic_status": "blocked" if missing else "passed",
               "reporting_readiness": "blocked" if missing else "arithmetic_and_evidence_check_only",
               "classification_kind": kind, "sg_count_coverage": count_coverage,
               "sg_volume_coverage": coverage, "missing_evidence": missing, "cutoff": cutoff,
               "grade_unit": grade_unit, "tonnes": None, "contained_metal_tonnes": None}
    if not missing:
        receipt.update(_mass_balance(blocks, cutoff, grade_upper))
        if commodity is not None:
            receipt["deposit_scale"] = _deposit_scale(commodity, receipt)
    return receipt
