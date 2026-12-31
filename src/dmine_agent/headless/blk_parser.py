"""Read native headers, text geometry and streaming XYZ block exports."""

import csv
import io
from itertools import chain
from pathlib import Path

import numpy as np

from ._blocks.dialect import (CATEGORY, XYZ, block_delimiter as _block_delimiter,
                              block_encoding as _block_encoding, block_rows as _block_rows, read_header)
from ._blocks.native import (BLK_MAGIC, SOLID_MAGIC, audit_native, block_header, line_header,
                             read_3ds_xyz, solid_header)
from ._blocks.stats import Column


__all__ = [
    "BLK_MAGIC", "SOLID_MAGIC", "audit_native", "block_header", "block_text_stats",
    "line_header", "read_3ds_xyz", "solid_header", "_block_delimiter", "_block_rows",
]


def _category(value):
    if not value.strip():
        raise ValueError("empty category")
    return 0.


def _fixed_decimals(chunk, width, delimiter):
    """Fast path for short, signed ASCII decimals.

    At most 15 positions including the decimal point keep all intermediate
    integers exactly representable. Perform just one rounded division per
    value. More general floats and irregular records go through loadtxt/CSV.
    """
    if not delimiter or not chunk.isascii():
        return None
    raw = chunk.replace("\r\n", "\n").encode("ascii")
    if not raw.endswith(b"\n"):
        raw += b"\n"
    table = bytearray([255]) * 256
    for code, char in enumerate(b"0123456789.-" + delimiter.encode("ascii") + b"\n"):
        table[char] = code
    digits = np.frombuffer(raw.translate(table), dtype=np.uint8)
    if digits.max() > 13:
        return None
    ends = np.flatnonzero(digits >= 12)
    # Require one line break at every width-th separator. Checking only the
    # total number of tokens would allow a short row to borrow the next one.
    if (len(ends) != width * raw.count(b"\n") or
            not np.all(digits[ends[width - 1::width]] == 13)):
        return None
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    negative = digits[starts] == 11
    lengths = (ends - starts - negative).reshape(-1, width).T.copy()
    if lengths.min() <= 0 or lengths.max() > 15:
        return None
    ends = ends.reshape(-1, width).T.copy()
    values = np.empty(ends.shape)
    for last, size, out in zip(ends, lengths, values):
        shortest = size.min()
        out[:] = digits[last - 1]
        if out.max() > 9:
            return None
        scale = None
        for k in range(2, size.max() + 1):
            digit = digits[last - k]
            if k > shortest:
                digit[size < k] = 0
            high = digit.max()
            if high >= 10:
                if high > 10:
                    return None
                dot = digit == 10
                if scale is None:
                    scale = np.ones(len(out))
                elif (dot & (scale != 1)).any():
                    return None  # a second decimal point in the same field
                # Shift lower digits once to leave a zero at the dot.
                # Columns may mix integers and different decimal precisions.
                scale[dot] = 10. ** k
                digit[dot] = 0
                np.multiply(out, 10., out=out, where=dot)
            out += digit * (10. ** (k - 1))
        if scale is not None:
            out /= scale
    result = values.T
    np.negative(result, out=result, where=negative.reshape(result.shape))
    return result


def _text_chunks(stream, width, delimiter, converters):
    # About 16k typical rows. Read through the last physical record so even
    # an oversized row is parsed once. Preserve CR/LF in quoted fields.
    while chunk := stream.read(256 * 1024):
        if not chunk.endswith("\n"):
            chunk += stream.readline()
        if "\0" in chunk:
            raise ValueError("binary data cannot be treated as block text")
        quoted = '"' in chunk
        if not quoted and not converters and len(chunk) >= 8192 and csv.field_size_limit() >= 16:
            values = _fixed_decimals(chunk, width, delimiter)
            if values is not None and np.isfinite(values).all():
                yield values, None
                continue
        if quoted or "\r" in chunk:
            lines = io.StringIO(chunk, newline="").readlines()
        else:
            lines = chunk.removesuffix("\n").split("\n")
        values = None if quoted else _numeric_chunk(lines, width, delimiter, converters)
        yield values, lines


def _numeric_chunk(lines, width, delimiter, converters):
    """Let loadtxt check *each* record width, including ignored categorical fields."""
    # Hand long records to the same field-size guard as quoted CSV.
    if not lines[0].strip() or max(map(len, lines)) > csv.field_size_limit():
        return None
    try:
        values = np.loadtxt(lines, delimiter=delimiter, comments=None, converters=converters or None,
                            dtype=np.float64, ndmin=2, encoding="utf-8")
    except ValueError:
        return None
    if values.shape != (len(lines), width) or not np.isfinite(values).all():
        return None
    return values


def _fallback_rows(lines, stream, delimiter):
    if delimiter is None:
        yield from (line.split() for line in lines)
        return
    # Finish the last quoted record even if it crosses a chunk boundary.
    reader = csv.reader(chain(lines, stream), delimiter=delimiter, strict=True)
    while reader.line_num < len(lines):
        yield next(reader)


def _statistics(stream, names, delimiter, sentinel):
    numeric = [(i, name, Column()) for i, name in enumerate(names) if name not in CATEGORY]
    converters = {i: _category for i, name in enumerate(names) if name in CATEGORY}
    n, line = 0, 1
    for values, lines in _text_chunks(stream, len(names), delimiter, converters):
        if values is not None:
            n += len(values)
            line += len(values)
            for col, name, stats in numeric:
                valid = values[:, col]
                stats.batch(valid if name in XYZ else valid[valid != sentinel])
            continue
        try:
            for row in _fallback_rows(lines, stream, delimiter):
                line += 1
                if any("\0" in value for value in row):
                    raise ValueError("binary data cannot be treated as block text")
                if delimiter is None and any(len(value) > csv.field_size_limit() for value in row):
                    raise ValueError(f"field larger than field limit ({csv.field_size_limit()}) at line {line}")
                if not any(value.strip() for value in row):
                    continue
                if len(row) != len(names):
                    raise ValueError(f"block text column mismatch at line {line}")
                n += 1
                for col, name, stats in numeric:
                    stats.scalar(row[col], name, sentinel, line)
        except csv.Error as exc:
            raise ValueError(f"{exc} at line {line + 1}") from exc
    return n, {name: stats.summary(n) for _, name, stats in numeric}


def block_text_stats(path: Path, *, encoding: str | None = None, sentinel=-99.0) -> dict:
    """Stream XYZ text. Every field shares csv.field_size_limit() in characters."""
    source = Path(path)
    with (source.open("rb") if encoding is None else source.open(encoding=encoding, newline="")) as stream:
        if isinstance(stream, io.TextIOBase):
            encoding = encoding or stream.encoding or "unicode"
        else:
            if encoding is None:
                encoding = _block_encoding(stream)
            stream.seek(0)
            stream = io.TextIOWrapper(stream, encoding=encoding, errors="strict", newline="")
        names, delimiter = read_header(stream)
        n, statistics = _statistics(stream, names, delimiter, sentinel)
    return {"encoding": encoding, "rows": n, "columns": names, "statistics": statistics}
