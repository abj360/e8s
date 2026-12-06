#!/usr/bin/env python3

"""
test_check_release_version.py --- tests that a release tag must name the Cargo.toml version

Contains:
    write_manifest(): writes a Cargo.toml holding one workspace version, the wasm crate's
        manifest and every lock file, each at that version unless told otherwise
    test_refuses_a_tag_that_differs_from_cargo: exits 1 with the exact `E:` line
    test_accepts_the_matching_tag: passes for v plus the workspace version
    test_regression_refuses_a_tag_without_the_v_prefix: 0.6.0 is not the tag v0.6.0
    test_regression_refuses_a_manifest_without_a_workspace_version: no version exits 1
    test_regression_refuses_a_wasm_manifest_left_behind: a wasm crate version the bump missed
        exits 1 naming it
    test_regression_refuses_a_lock_left_behind: an entry of the root, wasm or fuzz lock that
        the bump missed, or a missing one, exits 1 naming it
    test_regression_refuses_a_missing_version_copy: a missing wasm manifest or lock file exits 1
        with an `E:` line naming it, not a traceback
    test_main_checks_the_repository_manifest: main reads the repository's Cargo.toml
    test_main_refuses_anything_but_one_tag: no tag or two tags exit 2
    test_script_exits_one_on_a_mismatched_tag: the command line fails the job
"""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from scripts.check_release_version import (
    CARGO_TOML,
    LOCKED_COPIES,
    WASM_MANIFEST,
    check_release_version,
    main,
)

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "check_release_version.py"
VERSION = "0.6.0"


def write_manifest(
    folder: Path, package: str, wasm: str = VERSION, locks: dict[str, dict[str, str]] | None = None
) -> Path:
    """Writes a Cargo.toml whose `[workspace.package]` table holds the given lines.

    Args:
        folder: The checkout to write into.
        package: The lines of the root's `[workspace.package]` table.
        wasm: The version the wasm crate's manifest names.
        locks: For each lock file, relative to folder, the version of each crate it lists; every
            lock of LOCKED_COPIES lists its crates at VERSION where this names no other entries.

    Returns:
        manifest: The root Cargo.toml.
    """
    manifest = folder / "Cargo.toml"
    manifest.write_text(
        f'[workspace]\nmembers = ["crates/*"]\n\n[workspace.package]\n{package}', encoding="utf-8"
    )
    wasm_manifest = folder / WASM_MANIFEST
    wasm_manifest.parent.mkdir(parents=True)
    wasm_manifest.write_text(
        f'[package]\nname = "e8s-wasm"\nversion = "{wasm}"\n\n[workspace]\n', encoding="utf-8"
    )
    for lock_file, crates in LOCKED_COPIES:
        entries = (locks or {}).get(lock_file.as_posix(), dict.fromkeys(crates, VERSION))
        lock = "".join(
            f'[[package]]\nname = "{name}"\nversion = "{version}"\n\n'
            for name, version in entries.items()
        )
        (folder / lock_file).parent.mkdir(parents=True, exist_ok=True)
        (folder / lock_file).write_text(f"version = 4\n\n{lock}", encoding="utf-8")
    return manifest


def test_refuses_a_tag_that_differs_from_cargo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = write_manifest(tmp_path, f'version = "{VERSION}"\n')
    with pytest.raises(SystemExit) as stop:
        check_release_version("v0.5.0", manifest)
    assert stop.value.code == 1
    assert capsys.readouterr().err == "E: tag v0.5.0 does not match Cargo.toml version 0.6.0\n"


def test_accepts_the_matching_tag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = write_manifest(tmp_path, f'version = "{VERSION}"\n')
    check_release_version(f"v{VERSION}", manifest)
    assert capsys.readouterr().out == "Tag v0.6.0 matches Cargo.toml version 0.6.0\n"


def test_regression_refuses_a_tag_without_the_v_prefix(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, f'version = "{VERSION}"\n')
    with pytest.raises(SystemExit) as stop:
        check_release_version(VERSION, manifest)
    assert stop.value.code == 1


def test_regression_refuses_a_manifest_without_a_workspace_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = write_manifest(tmp_path, 'edition = "2024"\n')
    with pytest.raises(SystemExit) as stop:
        check_release_version(f"v{VERSION}", manifest)
    assert stop.value.code == 1
    assert capsys.readouterr().err == "E: Cargo.toml has no [workspace.package] version\n"


def test_regression_refuses_a_wasm_manifest_left_behind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The wasm crate cannot inherit the workspace version, so a bump must edit its copy."""
    manifest = write_manifest(tmp_path, f'version = "{VERSION}"\n', wasm="0.5.0")
    with pytest.raises(SystemExit) as stop:
        check_release_version(f"v{VERSION}", manifest)
    assert stop.value.code == 1
    assert capsys.readouterr().err == (
        "E: crates/e8s-wasm/Cargo.toml version 0.5.0 does not match Cargo.toml 0.6.0\n"
    )


@pytest.mark.parametrize(
    ("lock_file", "entries", "message"),
    [
        ("Cargo.lock", {"e8s-core": "0.5.0", "e8s-py": VERSION}, "e8s-core version 0.5.0"),
        ("Cargo.lock", {"e8s-core": VERSION, "e8s-py": "0.5.0"}, "e8s-py version 0.5.0"),
        ("Cargo.lock", {"e8s-core": VERSION}, "e8s-py version None"),
        (
            "crates/e8s-wasm/Cargo.lock",
            {"e8s-core": "0.5.0", "e8s-wasm": VERSION},
            "e8s-core version 0.5.0",
        ),
        (
            "crates/e8s-wasm/Cargo.lock",
            {"e8s-core": VERSION, "e8s-wasm": "0.5.0"},
            "e8s-wasm version 0.5.0",
        ),
        ("crates/e8s-wasm/Cargo.lock", {"e8s-wasm": VERSION}, "e8s-core version None"),
        ("fuzz/Cargo.lock", {"e8s-core": "0.5.0"}, "e8s-core version 0.5.0"),
        ("fuzz/Cargo.lock", {"e8s-fuzz": "0.0.0"}, "e8s-core version None"),
    ],
)
def test_regression_refuses_a_lock_left_behind(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lock_file: str,
    entries: dict[str, str],
    message: str,
) -> None:
    """Every lock file records our crates at the workspace version, so a bump must edit each."""
    manifest = write_manifest(tmp_path, f'version = "{VERSION}"\n', locks={lock_file: entries})
    with pytest.raises(SystemExit) as stop:
        check_release_version(f"v{VERSION}", manifest)
    assert stop.value.code == 1
    assert capsys.readouterr().err == (
        f"E: {lock_file} {message} does not match Cargo.toml 0.6.0\n"
    )


@pytest.mark.parametrize(
    "missing", ["crates/e8s-wasm/Cargo.toml", "crates/e8s-wasm/Cargo.lock", "fuzz/Cargo.lock"]
)
def test_regression_refuses_a_missing_version_copy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    """A missing copy raised FileNotFoundError with a traceback instead of an `E:` line."""
    manifest = write_manifest(tmp_path, f'version = "{VERSION}"\n')
    (tmp_path / missing).unlink()
    with pytest.raises(SystemExit) as stop:
        check_release_version(f"v{VERSION}", manifest)
    assert stop.value.code == 1
    assert capsys.readouterr().err == f"E: {missing} is missing\n"


def test_main_checks_the_repository_manifest() -> None:
    version = tomllib.loads(CARGO_TOML.read_text(encoding="utf-8"))["workspace"]["package"][
        "version"
    ]
    assert CARGO_TOML == ROOT / "Cargo.toml"
    main([f"v{version}"])
    with pytest.raises(SystemExit) as stop:
        main([f"v{version}.1"])
    assert stop.value.code == 1


@pytest.mark.parametrize("argv", [[], ["v0.6.0", "v0.6.1"]])
def test_main_refuses_anything_but_one_tag(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2


def test_script_exits_one_on_a_mismatched_tag() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "v0.0.0-not-a-release"],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 1
    assert result.stderr.startswith("E: tag v0.0.0-not-a-release does not match Cargo.toml")
