"""Build the deterministic MCPB and verify its complete inventory before publication."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from generate_sbom import NATIVE, ROOT, release_digests


RELEASE = ROOT / "packaging/release-manifest.json"
COMMANDS = "native/Module_99_AgentBridge/build/commands.inc"


def inputs():
    files = {"launch.py": ROOT / "packaging/mcpb/launch.py",
             "manifest.json": ROOT / "packaging/mcpb/manifest.json",
             "SKILL.md": ROOT / "packaging/skill/SKILL.md"}
    for name in ("LICENSE", "NOTICE.md", "data/dmine-baseline-2017.5.json", "data/reachability-ledger.json",
                 "packaging/sbom.spdx.json", COMMANDS):
        files[name] = ROOT / name
    for path in [*NATIVE.values(), *(ROOT / "src/dmine_agent").rglob("*.py")]:
        files[path.relative_to(ROOT).as_posix()] = path
    return files


def check_release(files, version):
    if json.loads(files["manifest.json"].read_bytes())["version"] != version:
        raise ValueError("MCPB manifest version differs from pyproject.toml")
    sbom = json.loads(files["packaging/sbom.spdx.json"].read_bytes())
    packages = {row["SPDXID"]: row for row in sbom["packages"]}
    for identifier, digest in release_digests().items():
        package = packages[identifier]
        if (package["versionInfo"] != version or
                package["checksums"] != [{"algorithm": "SHA256", "checksumValue": digest}]):
            raise ValueError(f"stale SBOM for {identifier}, regenerate it before packaging")


def fingerprint(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def inventory(files, version):
    rows = {name: fingerprint(path.read_bytes()) for name, path in files.items()}
    result = {"schema": "3dmine-release/v1", "version": version, "files": rows}
    return (json.dumps(result, sort_keys=True, indent=2) + "\n").encode("utf-8")


@contextmanager
def staging_file(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def verify_archive(path, files):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != files.keys():
            raise ValueError("MCPB has duplicate, missing or unexpected entries")
        records = json.loads(files[RELEASE.name].read_bytes())["files"]
        if records.keys() != files.keys() - {RELEASE.name}:
            raise ValueError("release manifest coverage differs")
        for name, source in files.items():
            actual = fingerprint(archive.read(name))
            if actual != fingerprint(source.read_bytes()) or (name in records and records[name] != actual):
                raise ValueError(f"MCPB checksum drift: {name}")


def build(output, version):
    files = inputs()
    with staging_file(output) as bundle, staging_file(RELEASE) as manifest:
        manifest.write_bytes(inventory(files, version))
        check_release(files, version)
        files[RELEASE.name] = manifest
        with ZipFile(bundle, "w") as archive:
            for name, path in sorted(files.items()):
                info = ZipInfo(name)  # Fixed epoch, host and file mode.
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
        verify_archive(bundle, files)
        os.replace(bundle, output)
        os.replace(manifest, RELEASE)
    files[RELEASE.name] = RELEASE
    verify_archive(output, files)
    return {"path": str(output), "entries": len(files), "drifted": 0, "missing": 0,
            **fingerprint(output.read_bytes())}


def main():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / f".wave5/3dmine-mcp-{version}.mcpb")
    args = parser.parse_args()
    print(json.dumps(build(args.output, version)))


if __name__ == "__main__":
    main()
