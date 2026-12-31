"""Canonical report seals and benchmark statistics."""

from datetime import datetime, timezone
from math import sqrt

from ...interchange import digest, json_bytes


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def seal(document):
    if "sha256" in document:
        raise ValueError("report has an existing seal")
    return document | {"sha256": digest(json_bytes(document))}


def open_sealed(document):
    expected = document.get("sha256")
    body = {key: value for key, value in document.items() if key != "sha256"}
    if digest(json_bytes(body)) != expected:
        raise ValueError("report integrity seal differs")
    return body


def wilson(successes, trials):
    if type(successes) is not int or type(trials) is not int or not 0 <= successes <= trials or trials <= 0:
        raise ValueError("invalid binomial observations")
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [0.0 if successes == 0 else centre - half, 1.0 if successes == trials else centre + half]


def statistics(results):
    passed = sum(row["ok"] is True for row in results)
    total = len(results)
    return {"passed": passed, "total": total, "rate": passed / total,
            "wilson_95": wilson(passed, total), "seconds": sum(row["seconds"] for row in results)}
