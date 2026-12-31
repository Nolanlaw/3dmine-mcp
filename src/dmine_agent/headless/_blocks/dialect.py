"""Streaming codec detection and logical record probing for block exports."""

from codecs import BOM_UTF8, getincrementaldecoder
import csv
from itertools import chain
import unicodedata


XYZ = {"x", "y", "z"}
CATEGORY = {"type", "domain", "rock", "lithology"}
_DELIMITERS = (",", ";", "\t")
_MINING = ("品位", "密度", "矿石", "岩性", "矿体", "矿种", "类型", "比重", "块体", "储量")


def _score(text):
    # Prefer recognizable mining terms over a possible but mixed-script decode.
    score = 4 * sum(term in text for term in _MINING)
    scripts = {unicodedata.name(c, "").partition(" ")[0]
               for c in text if not c.isascii() and c.isalpha()}
    if len(scripts) > 1 and "CJK" not in scripts:
        score -= 1
    return score


def block_encoding(stream):
    """ASCII retains the legacy default. On a multilingual tie prefer UTF-8."""
    utf = getincrementaldecoder("utf-8")("strict")
    gb = getincrementaldecoder("gb18030")("strict")
    first = True
    multibyte = False
    samples = []
    while True:
        chunk = stream.read(65536)
        if first and chunk.startswith(BOM_UTF8):
            return "utf-8-sig"
        first = False
        if chunk and chunk.isascii() and not utf.getstate()[0] and not (gb and gb.getstate()[0]):
            continue
        try:
            text = utf.decode(chunk, final=not chunk)
        except UnicodeDecodeError:
            return "gb18030"
        if gb:
            try:
                legacy = gb.decode(chunk, final=not chunk)
                if text != legacy and len(samples) < 2:
                    samples.append((text, legacy))
            except UnicodeDecodeError:
                gb = None
        if not chunk:
            break
        multibyte = True
    if not multibyte or (gb and sum(_score(b) - _score(a) for a, b in samples) > 0):
        return "gb18030"
    return "utf-8"


def _labels(row):
    return [value.strip().casefold() for value in row]


def _candidate(lines, delimiter):
    reader = csv.reader(lines, delimiter=delimiter, strict=True)
    header = _labels(next(reader))
    try:
        data = next(reader, None)
    except csv.Error:
        # A damaged data record must not hide an otherwise valid header.
        data = None
    return XYZ <= set(header), data is not None and len(header) == len(data), len(header)


def block_delimiter(sample, remainder=None):
    """Trial parse the first two logical records. A comma inside quotes is data."""
    sample = sample.removeprefix("\ufeff")
    if not hasattr(remainder, "seek"):
        remainder = None
    choices = [d for d in _DELIMITERS if d in sample]
    if remainder is not None and '"' in sample:
        choices = _DELIMITERS
    if len(choices) < 2:
        return choices[0] if choices else None
    position = remainder.tell() if remainder is not None else None
    scores = {}
    for delimiter in choices:
        try:
            lines = chain([sample], remainder if remainder is not None else ())
            scores[delimiter] = _candidate(lines, delimiter)
        except csv.Error:
            continue
        finally:
            if remainder is not None:
                remainder.seek(position)
    if scores and any(score[0] for score in scores.values()):
        return max(scores, key=scores.get)
    return next((d for d in choices if d in sample), None)


def block_rows(sample, remainder):
    if "\0" in sample:
        raise ValueError("binary data cannot be treated as block text")
    delimiter = block_delimiter(sample, remainder)
    lines = chain([sample.removeprefix("\ufeff")], remainder)
    if delimiter:
        return csv.reader(lines, delimiter=delimiter, strict=True)
    return (line.split() for line in lines)


def read_header(stream):
    sample = stream.readline()
    if not sample:
        raise ValueError("missing block text header")
    rows = block_rows(sample, stream)
    try:
        names = _labels(next(rows))
    except csv.Error as exc:
        raise ValueError(f"invalid block header at line 1: {exc}") from exc
    if any("\0" in name for name in names):
        raise ValueError("binary data cannot be treated as block text")
    if any(len(name) > csv.field_size_limit() for name in names):
        raise ValueError(f"field larger than field limit ({csv.field_size_limit()}) at line 1")
    if not XYZ <= set(names) or len(set(names)) != len(names) or "" in names:
        raise ValueError("XYZ headers and unique column names are required")
    return names, rows.dialect.delimiter if hasattr(rows, "dialect") else None
