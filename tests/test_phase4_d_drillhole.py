"""Whole-hole coverage and finite scaled mass compositing regressions."""

import json
import math
from pathlib import Path

import pytest

from dmine_agent.headless import mdb_drillhole as d


@pytest.mark.parametrize("length,sg,grade", [
    (1e-9, 1e-320, 1.), (2., 1e308, 2.), (3., 1., 1e308), (3., 1e308, 1e308),
])
def test_mass_weight_extremes_reproduce_constant_grade(length, sg, grade):
    result, = d.composite([d.Interval(0, length, grade, sg=sg)], length, weight_mode="mass")
    assert result["grade"] == grade
    assert result["sampled_length"] == length
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("sg", [1e-320, 1e308])
def test_scaled_mass_ratio_includes_both_assays(sg):
    length = 1e-9 if sg < 1 else 2.
    source = [d.Interval(0, length, 2, sg=sg), d.Interval(length, 3 * length, 8, sg=sg)]
    row, = d.composite(source, length * 3, weight_mode="mass")
    assert row["grade"] == pytest.approx(6.)


def test_raw_and_capped_grades_share_scaled_weights():
    rows = [d.Interval(0, 1, 1e308, sg=3), d.Interval(1, 2, 0, sg=1), d.Interval(2, 3, -99)]
    row, = d.composite(rows, 3, weight_mode="mass", top_cut=0, include_contributors=True)
    assert row["raw_grade"] == pytest.approx(7.5e307)
    assert row["grade"] == 0 and row["weight_sum"] == 4
    assert (row["capped_length"], row["sampled_length"], row["missing_grade_length"]) == (1, 2, 1)
    assert [v["weight"] for v in row["contributors"]] == [3., 1., 0.]
    json.dumps(row, allow_nan=False)


def test_unrepresentable_physical_weight_is_not_mislabeled_as_normalized():
    for length, sg in [(1e-9, 1e-320), (2, 1e308)]:
        with pytest.raises(ValueError, match="weight"):
            d.composite([d.Interval(0, length, 1, sg=sg)], length, weight_mode="mass",
                        include_contributors=True)


def test_signed_weighted_cancellation_is_finite():
    rows = [d.Interval(0, 1, 1e308, sg=10), d.Interval(1, 2, -1e308, sg=10)]
    row, = d.composite(rows, 2, allow_negative=True, weight_mode="mass")
    assert row["grade"] == 0 and math.isfinite(row["grade"])


def _tables(lithology):
    data = {name: {"rows": []} for name in ("定位表", "测斜表", "化验表", "岩性表", "组合样表")}
    data["定位表"]["rows"] = [dict(工程号=h, 开孔坐标E=0, 开孔坐标N=0, 开孔坐标R=100, 最大孔深=4)
                          for h in ("A", "B")]
    data["测斜表"]["rows"] = [dict(工程号=h, 深度=0, 方位角=0, 倾角=-90) for h in ("A", "B")]
    data["化验表"]["rows"] = [dict(工程号="A", 从=0, 至=4, TFe=1)]
    data["岩性表"]["rows"] = [dict(工程号="A", 从=a, 至=b) for a, b in lithology]
    return data


@pytest.mark.parametrize("lithology,gaps", [([], [(0, 4)]), ([(0, 1), (2, 4)], [(1, 2)]), ([(0, 4)], [])])
def test_read_hook_and_missing_whole_holes(monkeypatch, lithology, gaps):
    calls = []

    def read(path):
        calls.append(path)
        return _tables(lithology)

    monkeypatch.setattr(d, "read_mdb", read)
    path = Path("in-memory.mdb")
    report = d.audit_mdb(path)
    assert calls == [path]
    assert report["blocked"] is False
    findings = report["interval_findings"]
    assert findings["岩性表"]["A"]["gaps"] == gaps
    assert findings["岩性表"]["B"]["gaps"] == [(0, 4)]
    assert findings["组合样表"]["A"]["gaps"] == [(0, 4)]
    assert report["unassayed_holes"]["B"]["gaps"] == [(0, 4)]
    assert list(report["composites"]) == ["A"]


def test_sdk_resolves_audit_facade_at_runtime(monkeypatch):
    from dmine_agent import sdk

    def audit(path, *, grade_field, length):
        return (path, grade_field, length)

    monkeypatch.setattr(d, "audit_mdb", audit)
    assert sdk.audit_mdb(Path("fixture.mdb"), grade_field="Cu", length=4) == (Path("fixture.mdb"), "Cu", 4)
