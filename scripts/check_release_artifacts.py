#!/usr/bin/env python3
"""Fail closed if a release archive omits or changes Mermin's Python sources."""
from __future__ import annotations

import argparse
import email
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tomllib
import zipfile


def dependency_name(req: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9_.-]+)", req)
    if not match:
        raise ValueError(f"Cannot parse requirement: {req!r}")
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def package_source(repo: Path) -> dict[str, bytes]:
    root = repo / "python" / "mermin"
    files = {f.relative_to(root).as_posix(): f.read_bytes()
             for f in root.rglob("*.py") if f.is_file()}
    if not {"__init__.py", "pipeline.py", "segment.py"} <= files.keys():
        raise ValueError("Source tree lacks the expected public Python wrapper")
    return files


def check_wheel(path: Path, files: dict[str, bytes], project: dict) -> None:
    with zipfile.ZipFile(path) as wheel:
        names = set(wheel.namelist())
        for rel, expected in files.items():
            name = f"mermin/{rel}"
            if name not in names:
                raise ValueError(f"{path.name}: missing {name}")
            if wheel.read(name) != expected:
                raise ValueError(f"{path.name}: source mismatch {name}")
        if not any(re.fullmatch(r"mermin/_native(?:\.[^/]+)?\.(?:so|pyd|dylib)", n)
                   for n in names):
            raise ValueError(f"{path.name}: missing native extension")
        metadata_paths = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ValueError(f"{path.name}: expected exactly one METADATA")
        meta = email.message_from_bytes(wheel.read(metadata_paths[0]))
        if dependency_name(meta.get("Name", "")) != dependency_name(project["name"]):
            raise ValueError(f"{path.name}: incorrect distribution name")
        if meta.get("Requires-Python", "") != project["requires-python"]:
            raise ValueError(f"{path.name}: incorrect Requires-Python")
        required = {dependency_name(r) for r in project["dependencies"]}
        actual = {dependency_name(r) for r in meta.get_all("Requires-Dist", [])}
        if not required <= actual:
            raise ValueError(f"{path.name}: missing dependency metadata {sorted(required-actual)}")


def check_sdist(path: Path, files: dict[str, bytes], project: dict) -> None:
    with tarfile.open(path, "r:gz") as archive:
        members = {m.name: m for m in archive.getmembers() if m.isfile()}
        roots = {PurePosixPath(n).parts[0] for n in members}
        if len(roots) != 1:
            raise ValueError(f"{path.name}: expected one source-distribution directory")
        root = next(iter(roots))
        for rel, expected in files.items():
            name = f"{root}/python/mermin/{rel}"
            if name not in members:
                raise ValueError(f"{path.name}: missing {name}")
            if archive.extractfile(members[name]).read() != expected:
                raise ValueError(f"{path.name}: source mismatch {name}")
        pyproject = f"{root}/pyproject.toml"
        if pyproject not in members:
            raise ValueError(f"{path.name}: missing root pyproject.toml")
        meta = tomllib.loads(archive.extractfile(members[pyproject]).read().decode())
        if meta["project"]["name"] != project["name"]:
            raise ValueError(f"{path.name}: incorrect project name")
        maturin = meta["tool"]["maturin"]
        if maturin.get("module-name") != "mermin._native":
            raise ValueError(f"{path.name}: incorrect native module name")
        if maturin.get("manifest-path") != "mermin-py/Cargo.toml":
            raise ValueError(f"{path.name}: incorrect native manifest path")
        if maturin.get("python-source") != "python":
            raise ValueError(f"{path.name}: sdist python-source not normalized to python")


def check_release(repo: Path, dist: Path) -> None:
    files = package_source(repo)
    project = tomllib.loads((repo / "pyproject.toml").read_text())["project"]
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    if not wheels or not sdists:
        raise ValueError("Expected at least one wheel and one source distribution")
    for path in wheels:
        check_wheel(path, files, project)
        print(f"PASS {path.name}")
    for path in sdists:
        check_sdist(path, files, project)
        print(f"PASS {path.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    args = parser.parse_args()
    try:
        check_release(args.repo, args.dist)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile, tarfile.TarError) as err:
        print(f"FAIL {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
