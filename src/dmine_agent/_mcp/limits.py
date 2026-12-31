"""Bounded reads before JSON decoding."""

import os

MAX_STDIO_LINE_BYTES = 8 * 1024 * 1024
MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024


def byte_limit(value, variable, default):
    limit = int(os.environ.get(variable, default)) if value is None else value
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"{variable} must be a positive integer")
    return limit


def stdio_lines(stream, limit):
    """Yield None once per oversized line, draining it in bounded chunks."""
    while line := stream.readline(limit + 1):
        binary = isinstance(line, bytes)
        size = len(line) if binary else len(line.encode("utf-8", "surrogatepass"))
        if size <= limit:
            yield line
            continue
        newline = b"\n" if binary else "\n"
        while line and not line.endswith(newline):
            line = stream.readline(64 * 1024)
        yield None
