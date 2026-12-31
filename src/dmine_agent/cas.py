"""Immutable SHA-256 blobs and atomic replacement on a single filesystem."""

import hashlib
import os
from pathlib import Path
import re

from ._infra.atomic import atomic_write
from ._infra.files import is_link, sha256


def verify_artifact(path: Path, digest: str) -> None:
    """Validate the delivered file independently of the CAS receipt."""
    if (any(is_link(parent) for parent in path.parents) or is_link(path) or
            not path.is_file() or sha256(path) != digest):
        raise ValueError(f"native artifact missing, linked or changed (SHA-256): {path}")


def bind_file(staged: Path, target: Path) -> None:
    """Publish without overwriting. A crash may leave both names for one inode."""
    if staged.parent != target.parent or is_link(staged) or not staged.is_file():
        raise ValueError("invalid native staging file")
    try:
        os.link(staged, target)
    except FileExistsError:
        if is_link(target) or not target.samefile(staged):
            raise


class ContentStore:
    def __init__(self, root: Path):
        self.root = root

    def _path(self, digest: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid SHA-256 digest")
        path = self.root / digest[:2] / digest[2:]
        if is_link(self.root) or is_link(path.parent) or is_link(path):
            raise ValueError("CAS blobs must be physical files")
        return path

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        atomic_write(self._path(digest), data, immutable=True)
        self.get(digest)
        return digest

    def get(self, digest: str) -> bytes:
        data = self._path(digest).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("CAS blob failed SHA-256 verification")
        return data
