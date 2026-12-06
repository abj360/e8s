#!/usr/bin/env python3

"""
test_sdist_workspace.py --- checks that the sdist's Cargo workspace agrees with its Cargo.lock

maturin writes the sdist's root Cargo.toml with only the workspace members that e8s-py reaches
through path dependencies, but ships the root Cargo.lock unchanged. A member outside that set
leaves its registry packages in the sdist's lock, and a `--locked` wheel build from the sdist
then refuses to prune them. So every root member is one e8s-py reaches, and the wasm crate is
its own workspace with its own lock, kept in step with the root workspace's settings.

Contains:
    path_dependencies(): lists the crate folders one manifest names as path dependencies
    reached_crates(): lists the crate folders a manifest reaches through path dependencies
    test_regression_every_root_member_ships_in_the_sdist: the root members are exactly the
        extension crate and the crates it reaches, as maturin keeps them
    test_regression_wasm_crate_is_its_own_workspace_root: the wasm manifest declares an empty
        workspace table and the root workspace excludes exactly it and fuzz/
    test_wasm_manifest_matches_the_root_workspace: the wasm crate repeats the root's package
        fields, lints and every root profile except the extension-only fma-check
    test_regression_sdist_lock_matches_its_workspace: cargo accepts the built sdist's Cargo.lock
        under --locked
    test_regression_rust_session_wasm_holds_no_checkout_path: the wasm module `nox -s rust`
        builds never names the folder the repository is checked out in
"""

import json
import os
import shutil
import subprocess
import tarfile
import tomllib
from pathlib import Path

import pytest

from tests.unit.tooling.test_noxfile import ROOT

ROOT_MANIFEST = ROOT / "Cargo.toml"
EXTENSION_CRATE = Path("crates/e8s-py")
WASM_CRATE = Path("crates/e8s-wasm")
MANIFEST_NAME = "Cargo.toml"
DEPENDENCY_TABLES = ("dependencies", "build-dependencies")
INHERITED_PACKAGE_FIELDS = ("version", "edition", "license", "rust-version", "publish")
WASM_PROFILES = ("release", "dist")
# fma-check builds only the extension; every other root profile must be mirrored in WASM_PROFILES.
ROOT_PROFILES = {*WASM_PROFILES, "fma-check"}
ROOT_EXCLUDES = ["crates/e8s-wasm", "fuzz"]
LOCKED_BUILD = {"MATURIN_PEP517_ARGS": "--locked"}
WASM_MODULE = Path("wasm32-unknown-unknown") / "dist" / "e8s_wasm.wasm"
RUST_SESSION = "uv run nox -s rust"


def _manifest(path: Path) -> dict[str, object]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def path_dependencies(crate: Path, root: Path = ROOT) -> set[Path]:
    """Lists the crate folders one manifest names as path dependencies.

    Args:
        crate: The crate's folder, relative to root.
        root: The repository checkout.

    Returns:
        crates: Each path dependency's folder, relative to root.
    """
    manifest = _manifest(root / crate / MANIFEST_NAME)
    found: set[Path] = set()
    for table in DEPENDENCY_TABLES:
        dependencies = manifest.get(table, {})
        assert isinstance(dependencies, dict)
        for spec in dependencies.values():
            if isinstance(spec, dict) and "path" in spec:
                folder = (root / crate / spec["path"]).resolve()
                found.add(folder.relative_to(root.resolve()))
    return found


def reached_crates(crate: Path, root: Path = ROOT) -> set[Path]:
    """Lists the crate folders a manifest reaches through path dependencies, itself included.

    Args:
        crate: The crate's folder, relative to root.
        root: The repository checkout.

    Returns:
        crates: The crate and every crate it reaches, relative to root.
    """
    reached = {crate}
    pending = [crate]
    while pending:
        for dependency in path_dependencies(pending.pop(), root) - reached:
            reached.add(dependency)
            pending.append(dependency)
    return reached


def test_regression_every_root_member_ships_in_the_sdist() -> None:
    """maturin dropped e8s-wasm from the sdist's members but kept its wasm-bindgen in the lock,
    so `nox -s wheels` failed: cannot update the lock file because --locked was passed."""
    workspace = _manifest(ROOT_MANIFEST)["workspace"]
    assert isinstance(workspace, dict)
    members = {Path(member) for member in workspace["members"]}
    assert members == reached_crates(EXTENSION_CRATE)


def test_regression_wasm_crate_is_its_own_workspace_root() -> None:
    manifest = _manifest(ROOT / WASM_CRATE / MANIFEST_NAME)
    workspace = _manifest(ROOT_MANIFEST)["workspace"]
    assert isinstance(workspace, dict)
    assert manifest["workspace"] == {}
    assert sorted(workspace["exclude"]) == ROOT_EXCLUDES
    assert (ROOT / WASM_CRATE / "Cargo.lock").is_file()


def test_wasm_manifest_matches_the_root_workspace() -> None:
    root = _manifest(ROOT_MANIFEST)
    wasm = _manifest(ROOT / WASM_CRATE / MANIFEST_NAME)
    workspace = root["workspace"]
    package = wasm["package"]
    assert isinstance(workspace, dict)
    assert isinstance(package, dict)
    for field in INHERITED_PACKAGE_FIELDS:
        assert package[field] == workspace["package"][field], field
    assert wasm["lints"] == workspace["lints"]
    root_profiles = root["profile"]
    assert isinstance(root_profiles, dict)
    assert set(root_profiles) <= ROOT_PROFILES
    assert wasm["profile"] == {name: root_profiles[name] for name in WASM_PROFILES}


@pytest.mark.cargo_tools
@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_regression_sdist_lock_matches_its_workspace(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    built = subprocess.run(
        ["uv", "build", "--sdist", "--out-dir", str(dist), str(ROOT)],
        capture_output=True,
        encoding="utf-8",
        check=False,
        env={**os.environ, **LOCKED_BUILD},
    )
    assert built.returncode == 0, built.stderr
    (sdist,) = dist.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        archive.extractall(tmp_path / "unpacked", filter="data")
    (source,) = (tmp_path / "unpacked").iterdir()
    resolved = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        cwd=source,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert resolved.returncode == 0, resolved.stderr


@pytest.mark.cargo_tools
@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
def test_regression_rust_session_wasm_holds_no_checkout_path() -> None:
    """Once the wasm crate left the root workspace, its panic locations named e8s-core's sources
    by absolute path, so the wasm bytes changed with the folder the repository sat in."""
    manifest = ROOT / WASM_CRATE / MANIFEST_NAME
    metadata = subprocess.run(
        [
            "cargo",
            "metadata",
            "--manifest-path",
            str(manifest),
            "--format-version",
            "1",
            "--no-deps",
        ],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    wasm = Path(json.loads(metadata.stdout)["target_directory"]) / WASM_MODULE
    assert wasm.is_file(), f"E: {wasm} is missing; run: {RUST_SESSION}"
    assert str(ROOT).encode() not in wasm.read_bytes()
