"""Sidecar identities and facet fingerprints for geo-icd bundles."""

import re

from ._common import digest, json_bytes


FACETS = ("crs", "axis_order", "units", "topology", "entity_semantics", "geology",
          "assay_units", "lineage", "consumption")
ENCODINGS = {"utf-8", "gb18030"}
_HEX = re.compile(r"[a-f0-9]{64}")


def _sha(value):
    if type(value) is not str or not _HEX.fullmatch(value):
        raise ValueError("a SHA-256 digest is required")


def _fingerprints(doc):
    f, features = doc["facets"], doc["features"]
    components = [
        f["crs"], f["axis_order"], f["units"],
        [f["topology"], [[x["id"], x["kind"], x["coordinates"], x["faces"]] for x in features]],
        [f["entity_semantics"], [[x["id"], x["semantic"]] for x in features]],
        [f["geology"], [x["geology"] for x in features], doc["drillholes"], doc["blocks"]],
        [f["assay_units"], [x["assays"] for x in features]], f["lineage"], f["consumption"],
    ]
    return {name: digest(json_bytes(value)) for name, value in zip(FACETS, components, strict=True)}
