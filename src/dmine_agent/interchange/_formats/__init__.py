"""Shared checks for the vector exchange profiles."""

from numbers import Integral


def check_triangle(face, vertex_count):
    if (len(face) != 3 or any(not isinstance(v, Integral) or isinstance(v, bool)
                              or not 0 <= v < vertex_count for v in face) or len(set(face)) != 3):
        raise ValueError("triangle requires three distinct valid vertex indices")
