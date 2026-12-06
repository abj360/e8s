#!/usr/bin/env python3

"""
check_release_version.py --- refuses a release tag that names another version than Cargo.toml

`[workspace.package] version` in Cargo.toml is the one source of the version maturin writes into
every wheel, and the release commit bumps it, so a tag vX.Y.Z must name that version exactly.
The wasm crate is its own Cargo workspace and cannot inherit that version, so its manifest
repeats it, and every lock file records our crates at it: the root lock (e8s-core, e8s-py), the
wasm lock (e8s-core, e8s-wasm) and the fuzz lock (e8s-core). The release commit bumps every copy,
and a copy that differs fails the check. Runs on the runner's system Python, so it uses the
standard library only.

Contains:
    CARGO_TOML: the repository's Cargo.toml, which main checks a tag against
    WASM_MANIFEST: the wasm crate's manifest, relative to the checkout
    WASM_LOCK: the wasm workspace's lock file, relative to the checkout
    LOCKED_COPIES: each lock file, relative to the checkout, and the crates of ours it records
    error_exit(): prints an `E:` line and returns the SystemExit that ends the check
    read_toml(): reads one TOML file of the checkout, exiting 1 when it is missing
    workspace_version(): reads `[workspace.package] version` from a Cargo.toml
    version_copies(): reads each copy of the version that the manifests and locks keep
    check_release_version(): exits 1 when a tag or a copy differs from the Cargo.toml version
    main(): checks the one tag given on the command line against CARGO_TOML
"""

import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

CARGO_TOML = Path(__file__).resolve().parents[1] / "Cargo.toml"
WASM_MANIFEST = Path("crates/e8s-wasm/Cargo.toml")
WASM_LOCK = Path("crates/e8s-wasm/Cargo.lock")
LOCKED_COPIES = (
    (Path("Cargo.lock"), ("e8s-core", "e8s-py")),
    (WASM_LOCK, ("e8s-core", "e8s-wasm")),
    (Path("fuzz/Cargo.lock"), ("e8s-core",)),
)
TAG_PREFIX = "v"
FAILED = 1
USAGE_ERROR = 2


def error_exit(message: str, code: int = FAILED) -> SystemExit:
    """Prints an `E:` line to stderr and returns the SystemExit that ends the check."""
    print(f"E: {message}", file=sys.stderr)
    return SystemExit(code)


def read_toml(checkout: Path, relative: Path) -> dict[str, object]:
    """Reads one TOML file of the checkout, exiting 1 with an `E:` line when it is missing.

    Args:
        checkout: The folder that holds the root Cargo.toml.
        relative: The file, relative to checkout, as an error names it.

    Returns:
        document: The parsed file.
    """
    try:
        return tomllib.loads((checkout / relative).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise error_exit(f"{relative.as_posix()} is missing") from None


def workspace_version(cargo_toml: Path) -> str:
    """Reads `[workspace.package] version` from a Cargo.toml.

    Args:
        cargo_toml: The workspace manifest.

    Returns:
        version: The workspace version, as Cargo.toml spells it.
    """
    manifest = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
    version = manifest.get("workspace", {}).get("package", {}).get("version")
    if not isinstance(version, str) or not version:
        raise error_exit(f"{cargo_toml.name} has no [workspace.package] version")
    return version


def version_copies(checkout: Path) -> dict[str, object]:
    """Reads each copy of the version that the wasm manifest and the lock files keep.

    Args:
        checkout: The folder that holds the root Cargo.toml.

    Returns:
        versions: Each copy's place, as an error names it, to the version found there; None
            where the copy is missing.
    """
    package = read_toml(checkout, WASM_MANIFEST).get("package", {})
    versions: dict[str, object] = {
        WASM_MANIFEST.as_posix(): package.get("version") if isinstance(package, dict) else None
    }
    for lock_file, crates in LOCKED_COPIES:
        entries = read_toml(checkout, lock_file).get("package", [])
        packages = entries if isinstance(entries, list) else []
        locked = {entry.get("name"): entry.get("version") for entry in packages}
        for name in crates:
            versions[f"{lock_file.as_posix()} {name}"] = locked.get(name)
    return versions


def check_release_version(tag: str, cargo_toml: Path) -> None:
    """Exits 1 unless the tag and every copy of the version name the Cargo.toml workspace version.

    Args:
        tag: The release tag, such as v0.6.0.
        cargo_toml: The workspace manifest that holds the version, at the checkout's root.
    """
    version = workspace_version(cargo_toml)
    for place, found in version_copies(cargo_toml.parent).items():
        if found != version:
            raise error_exit(f"{place} version {found} does not match {cargo_toml.name} {version}")
    if tag != f"{TAG_PREFIX}{version}":
        raise error_exit(f"tag {tag} does not match {cargo_toml.name} version {version}")
    print(f"Tag {tag} matches {cargo_toml.name} version {version}")


def main(argv: Sequence[str] | None = None) -> None:
    """Checks the one tag given on the command line against CARGO_TOML.

    Args:
        argv: The command-line arguments after the script name; sys.argv[1:] when None.
    """
    arguments = sys.argv[1:] if argv is None else list(argv)
    if len(arguments) != 1:
        raise error_exit("usage: check_release_version.py vX.Y.Z", USAGE_ERROR)
    check_release_version(arguments[0], CARGO_TOML)


if __name__ == "__main__":
    main()
