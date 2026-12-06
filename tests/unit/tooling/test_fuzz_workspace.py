#!/usr/bin/env python3

"""
test_fuzz_workspace.py --- checks that the fuzz crate is its own workspace root wherever it sits

Contains:
    test_regression_fuzz_crate_is_its_own_workspace_root: the manifest declares an empty
        workspace table, so a Cargo workspace above a nested checkout never claims it
    test_regression_fuzz_manifest_resolves_inside_another_workspace: cargo accepts the manifest
        when a workspace that does not list it sits above it, as the main checkout's does for
        every worktree under it
"""

import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from tests.unit.tooling.test_noxfile import ROOT

FUZZ_MANIFEST = ROOT / "fuzz" / "Cargo.toml"
OUTER_WORKSPACE = '[workspace]\nmembers = []\nresolver = "3"\n'


def test_regression_fuzz_crate_is_its_own_workspace_root() -> None:
    manifest = tomllib.loads(FUZZ_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["workspace"] == {}


@pytest.mark.cargo_tools
@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
def test_regression_fuzz_manifest_resolves_inside_another_workspace(tmp_path: Path) -> None:
    (tmp_path / "Cargo.toml").write_text(OUTER_WORKSPACE, encoding="utf-8")
    nested = tmp_path / "worktrees" / "lane" / "fuzz"
    nested.mkdir(parents=True)
    copied = nested / "Cargo.toml"
    shutil.copyfile(FUZZ_MANIFEST, copied)
    located = subprocess.run(
        ["cargo", "locate-project", "--workspace", "--manifest-path", str(copied)],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert located.returncode == 0, located.stderr
    assert Path(json.loads(located.stdout)["root"]) == copied
