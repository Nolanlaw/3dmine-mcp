"""Prepare protected, physical copies of the 3DMine runtime inside the workspace."""

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from tempfile import mkdtemp

from ._infra.atomic import atomic_write
from ._infra.files import OPAQUE_LICENSES, is_link, physical_digest, sha256
from ._infra.locks import file_lock
from ._infra.paths import BASELINE, INSTALL, PROJECT, SHADOW_CACHE
from .baseline import load_baseline

__all__ = [
    "BASELINE", "BINARY", "BRIDGE", "EVERYONE", "INSTALL", "MODULES", "OPAQUE_LICENSES", "PROJECT",
    "PYTHON_MODULE", "RUNTIME_RESOURCES", "SETTING", "SHADOW_CACHE", "WINDOWS_PROTECTION", "is_link",
    "prepare_native_shadow", "prepare_shadow", "_check_writes", "_fast_inventory", "_protect",
]

BINARY = "bin/nt_x64"
SETTING = "common/config/appsetting.txt"
MODULES = "common/config/app_module.txt"
BRIDGE = "Module_99_AgentBridge.dll"
PYTHON_MODULE = "Module_40_Python.dll"
RUNTIME_RESOURCES = frozenset("""
    block_ref color config cui database device dwgTemplate excel fonts holegraphic
    linetype marker pat register Slib texture var_template vent
""".split())
EVERYONE = "*S-1-1-0"
WINDOWS_PROTECTION = r"""
$ErrorActionPreference = 'Stop'
$path = $env:DMINE_SHADOW_PROTECT
$acl = Get-Acl -LiteralPath $path
$world = [Security.Principal.SecurityIdentifier]::new('S-1-1-0')
$rights = [Security.AccessControl.FileSystemRights] 'WriteData, AppendData, WriteExtendedAttributes, WriteAttributes, Delete, DeleteSubdirectoriesAndFiles'
$inheritance = [Security.AccessControl.InheritanceFlags] 'ContainerInherit, ObjectInherit'
$rule = [Security.AccessControl.FileSystemAccessRule]::new($world, $rights, $inheritance, 'None', 'Deny')
$acl.AddAccessRule($rule)
Set-Acl -LiteralPath $path -AclObject $acl
"""


def _fast_inventory(root: Path) -> dict:
    """Apply baseline.inventory's physical-tree checks while hashing binaries in parallel."""
    if is_link(root) or not root.is_dir():
        raise ValueError("installation root must be a physical directory")

    def file_entry(path):
        return physical_digest(path, root=root, link_check=is_link)

    entries, files = {}, {}
    pending = [root]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        while pending:
            directory = pending.pop()
            if is_link(directory):
                raise ValueError(f"unexpected reparse point in installation: {directory}")
            for path in directory.iterdir():
                name = path.relative_to(root).as_posix()
                if is_link(path):
                    raise ValueError(f"unexpected reparse point in installation: {name}")
                if path.is_dir():
                    entries[name] = ["dir"]
                    pending.append(path)
                elif path.is_file():
                    files[name] = pool.submit(file_entry, path)
                else:
                    raise ValueError(f"unexpected installation entry: {name}")
        for name, future in files.items():
            entries[name] = future.result()
    return entries


def _icacls(path: Path, *args) -> None:
    executor = Path(os.environ["SystemRoot"]) / "System32/icacls.exe"
    subprocess.run([str(executor), str(path), *args], check=True, capture_output=True)


def _protect(tree: Path) -> None:
    for path in tree.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD)
    if os.name == "nt":
        # icacls /deny adds SYNCHRONIZE, which Win32 reads also request.
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-EncodedCommand",
                        b64encode(WINDOWS_PROTECTION.encode("utf-16-le")).decode("ascii")],
                       env={**os.environ, "DMINE_SHADOW_PROTECT": str(tree)}, check=True, capture_output=True)
    else:
        for path in [*tree.rglob("*"), tree]:
            if path.is_dir():
                path.chmod(0o555)


def _remove_staging(stage: Path) -> None:
    """Release protection from a staging tree created by this invocation."""
    tree = stage / BINARY
    if tree.exists():
        if os.name == "nt":
            _icacls(tree, "/remove:d", EVERYONE)
        else:
            for path in [tree, *tree.rglob("*")]:
                if path.is_dir():
                    path.chmod(0o755)
        for path in tree.rglob("*"):
            if path.is_file():
                path.chmod(stat.S_IREAD | stat.S_IWRITE)
    shutil.rmtree(stage)


def _check_writes(directory: Path, file: Path) -> dict:
    try:
        with file.open("r+b"):
            pass
    except PermissionError:
        file_denied = True
    else:
        file_denied = False
    marker = directory / f".write-probe-{os.getpid()}"
    try:
        with marker.open("xb"):
            pass
    except PermissionError:
        directory_denied = True
    else:
        marker.unlink()
        directory_denied = False
    return {"file_write_denied": file_denied, "directory_create_denied": directory_denied}


def _patch_setting(raw: bytes, final: Path) -> bytes:
    text = raw.decode("gb18030")
    for key, target in {"m_current_fold": final / "work",
                        "m_mapGisFloder": final / "common/Slib/default"}.items():
        text, count = re.subn(rf"(?m)^{key}=[^\r\n]*", lambda _: f"{key}={target}", text)
        if count != 1:
            raise ValueError(f"expected exactly one {key} in appsetting")
    if "\r" in str(final) or "\n" in str(final):
        raise ValueError("invalid shadow path for line-oriented configuration")
    return text.encode("gb18030")


def prepare_shadow(install: Path = INSTALL, baseline: Path = BASELINE,
                   cache: Path = SHADOW_CACHE, *,
                   binary_mirror: Path | None = None, instance: str | None = None,
                   bridge: Path | None = None, enable_py27: bool = False,
                   graphics_device: int | None = None) -> dict:
    return _prepare(install, baseline, cache, binary_mirror, instance, bridge, enable_py27,
                    graphics_device, use_base=False)


def prepare_native_shadow(install: Path = INSTALL, baseline: Path = BASELINE,
                          cache: Path = SHADOW_CACHE, *, instance: str, bridge: Path,
                          enable_py27: bool = True, graphics_device: int = 0) -> dict:
    """Verify a runtime directly, preparing its base mirror only for a cold copy."""
    if instance is None:
        raise ValueError("a runtime instance is required for native staging")
    return _prepare(install, baseline, cache, None, instance, bridge, enable_py27,
                    graphics_device, use_base=True)


def _prepare_inputs(install, baseline, cache, binary_mirror, instance, bridge, enable_py27, graphics_device):
    root = install.resolve(strict=True)
    if is_link(cache):
        raise ValueError("shadow cache must be physical")
    cache = cache.resolve()
    if not cache.is_relative_to(PROJECT) or cache.is_relative_to(root) or root.is_relative_to(cache):
        raise ValueError("shadow cache must be inside the workspace and outside the installation")
    expected = load_baseline(baseline)
    binary = {name[len(BINARY) + 1:]: entry for name, entry in expected.items()
              if name.startswith(BINARY + "/")}
    if not binary or any(is_link(install / p) for p in (".", "common", "common/config", SETTING)):
        raise ValueError("expected physical installation binaries and configuration")
    if instance is None:
        if binary_mirror is not None or bridge is not None or enable_py27 or graphics_device is not None:
            raise ValueError("a runtime instance is required for native staging")
    elif re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", instance) is None:
        raise ValueError("invalid runtime instance name")
    source_binary = (binary_mirror or root) / BINARY
    if binary_mirror is not None and (not binary_mirror.resolve().is_relative_to(cache) or
                                      is_link(binary_mirror) or is_link(binary_mirror / "bin")):
        raise ValueError("binary mirror must be physical and inside the shadow cache")
    if is_link(source_binary.parent) or is_link(source_binary):
        raise ValueError("source binaries differ from frozen installation")
    raw = (root / SETTING).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected[SETTING][2]:
        raise ValueError("source appsetting does not match frozen installation")
    return root, cache, expected, binary, source_binary, raw


def _runtime_modules(root, expected, enable_py27, bridge, binary_expected):
    modules_source = root / MODULES
    if is_link(modules_source):
        raise ValueError("source module list does not match frozen installation")
    modules = modules_source.read_bytes()
    if hashlib.sha256(modules).hexdigest() != expected[MODULES][2]:
        raise ValueError("source module list does not match frozen installation")
    modules = modules.rstrip(b"\r\n") + b"\r\n"
    if enable_py27:
        modules += PYTHON_MODULE.encode("ascii") + b"\r\n"
    if bridge is not None:
        if not bridge.resolve().is_relative_to(PROJECT) or is_link(bridge) or bridge.name != BRIDGE:
            raise ValueError("expected a physical workspace bridge build")
        binary_expected[BRIDGE] = ["file", bridge.stat().st_size, sha256(bridge)]
        modules += BRIDGE.encode("ascii") + b"\r\n"
    return modules


def _runtime_setting(raw, final, graphics_device):
    patched = _patch_setting(raw, final)
    if graphics_device is not None:
        if type(graphics_device) is not int or graphics_device not in {0, 1, 2}:
            raise ValueError("graphics device must be OpenGL (0), OpenGL2 (1) or DX9 (2)")
        patched, changes = re.subn(rb"(?m)^m_graphicDevice=[012](?=\r?$)",
                                   f"m_graphicDevice={graphics_device}".encode("ascii"), patched)
        if changes != 1:
            raise ValueError("expected exactly one supported m_graphicDevice setting")
    return patched


def _prepare(install, baseline, cache, binary_mirror, instance, bridge, enable_py27,
             graphics_device, *, use_base):
    root, cache, expected, binary, source_binary, raw = _prepare_inputs(
        install, baseline, cache, binary_mirror, instance, bridge, enable_py27, graphics_device)
    cache.mkdir(parents=True, exist_ok=True)
    base = final = cache / ("2017.5-" + sha256(baseline)[:16])
    binary_expected = binary.copy()
    modules = None
    if instance is not None:
        final = final.with_name(final.name + "-runtime-" + instance)
        modules = _runtime_modules(root, expected, enable_py27, bridge, binary_expected)
    patched = _runtime_setting(raw, final, graphics_device)
    protected_file = sorted(name for name, entry in binary.items() if entry[0] == "file")[0]
    with file_lock(cache / "prepare.lock"):
        if not use_base or not final.exists():
            if _fast_inventory(source_binary) != binary:
                raise ValueError("source binaries differ from frozen installation")
            if use_base:
                # Both copies stay under the same lock. Never trust a caller-supplied manifest.
                _materialize(base, source_binary, binary, protected_file, _patch_setting(raw, base))
                source_binary = base / BINARY
        return _materialize(final, source_binary, binary_expected, protected_file, patched,
                            modules=modules, bridge=bridge, root=root, expected=expected)


def _materialize(final, source_binary, binary_expected, protected_file, patched, *,
                 modules=None, bridge=None, root=None, expected=None):
    """Validate or install one tree while holding prepare.lock."""
    files = sum(x[0] == "file" for x in binary_expected.values())
    if is_link(final):
        raise ValueError("existing shadow cache was modified")
    if final.exists():
        if (is_link(final / "bin") or _fast_inventory(final / BINARY) != binary_expected or
                any(is_link(final / p) for p in ("common", "common/config", SETTING, "work")) or
                not (final / "work").is_dir() or (final / SETTING).read_bytes() != patched or
                modules is not None and (is_link(final / MODULES) or (final / MODULES).read_bytes() != modules)):
            raise ValueError("existing shadow cache was modified")
        if modules is not None:
            scratch = final / "common/temp"
            scratch.mkdir(exist_ok=True)
            if is_link(scratch) or not scratch.is_dir():
                raise ValueError("shadow scratch directory must be physical")
        protections = _check_writes(final / BINARY, final / BINARY / protected_file)
        if not all(protections.values()):
            raise PermissionError("existing shadow cache permits writing")
        return {"path": str(final), "reused": True, "files": files, **protections}
    stage = Path(mkdtemp(prefix=".prepare-", dir=final.parent))
    try:
        shutil.copytree(source_binary, stage / BINARY, copy_function=shutil.copyfile)
        if bridge is not None:
            shutil.copyfile(bridge, stage / BINARY / BRIDGE)
        if _fast_inventory(stage / BINARY) != binary_expected:
            raise ValueError("copied binaries failed SHA-256 verification")
        if modules is not None:
            _copy_resources(root, stage, expected)
            (stage / "common/temp").mkdir(parents=True, exist_ok=True)
        os.makedirs(stage / "work")
        os.makedirs(stage / "common/Slib/default", exist_ok=True)
        atomic_write(stage / SETTING, patched)
        if modules is not None:
            atomic_write(stage / MODULES, modules)
        _protect(stage / BINARY)
        if _fast_inventory(stage / BINARY) != binary_expected:
            raise ValueError("protected copy failed readback")
        protections = _check_writes(stage / BINARY, stage / BINARY / protected_file)
        if not all(protections.values()):
            raise PermissionError("shadow binary write protection failed")
        stage.rename(final)
    finally:
        if stage.exists():
            _remove_staging(stage)
    return {"path": str(final), "reused": False, "files": files, **protections}


def _copy_resources(install: Path, stage: Path, expected: dict) -> None:
    for relative in sorted(expected):
        parts = relative.split("/")
        if len(parts) < 2 or parts[0] != "common" or parts[1] not in RUNTIME_RESOURCES:
            continue
        source, target = install / relative, stage / relative
        entry = expected[relative]
        if is_link(source):
            raise ValueError(f"reparse point in runtime resource: {relative}")
        if entry == ["dir"]:
            target.mkdir(parents=True, exist_ok=True)
        else:
            shutil.copyfile(source, target)
            # License files are opaque inputs. Do not open or hash either copy here.
            if target.stat().st_size != entry[1] or (relative not in OPAQUE_LICENSES and sha256(target) != entry[2]):
                raise ValueError(f"runtime resource differs from frozen installation: {relative}")
