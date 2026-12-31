"""Physical file checks and the installation's opaque license policy."""

import hashlib
import os
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory

from .paths import SHADOW_CACHE

OPAQUE_LICENSES = {"common/config/lisense.ini", "common/config/remotefile.lic"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_reparse(info) -> bool:
    """True for symbolic links and junctions. OneDrive files are reparse points as well, but real files."""
    name_surrogate = 0x20000000
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0) & name_surrogate)


def is_link(path: Path) -> bool:
    try:
        return is_reparse(path.lstat())
    except (FileNotFoundError, NotADirectoryError):
        return False


def physical_digest(path, *, root, link_check=is_link):
    """Verify the path, then hash and measure the same open regular file."""
    parents = tuple(root / part for part in path.relative_to(root).parents)

    def linked():
        return link_check(path) or any(link_check(parent) for parent in parents)

    if linked():
        raise ValueError(f"unexpected reparse point in installation: {path}")
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or is_reparse(before):
        raise ValueError(f"expected a physical file: {path}")

    def verify(stream):
        info = os.fstat(stream.fileno())
        current = path.lstat()
        if (linked() or is_reparse(info) or is_reparse(current)
                or not os.path.samestat(before, info) or not os.path.samestat(info, current)
                or (info.st_size, info.st_mtime_ns) != (before.st_size, before.st_mtime_ns)):
            raise ValueError(f"physical file changed or became a reparse point: {path}")

    with path.open("rb") as stream:
        verify(stream)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        verify(stream)
    return ["file", before.st_size, digest]


def installation_digest(source: Path, relative: str) -> str:
    """Fingerprint opaque license material through a private, disposable copy."""
    if relative.casefold() not in OPAQUE_LICENSES:
        return sha256(source)
    cache = SHADOW_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    if is_link(cache):
        raise ValueError("opaque staging cache must be physical")
    with TemporaryDirectory(prefix=".opaque-audit-", dir=cache) as folder:
        target = Path(folder) / "opaque.bin"
        shutil.copyfile(source, target)
        return sha256(target)
