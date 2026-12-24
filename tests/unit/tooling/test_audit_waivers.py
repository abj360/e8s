#!/usr/bin/env python3

"""
test_audit_waivers.py --- tests that each pip-audit waiver stays as narrow as when it was granted

Contains:
    audit_waivers(): reads the AUDIT_WAIVERS literal from the noxfile without importing it
    locked_versions(): maps each package in uv.lock to its locked version
    names_module(): tells whether Python source imports or reads a module by name
    test_each_waiver_names_an_advisory_and_an_exact_pin: keys are advisory IDs, values name==ver
    test_regression_waiver_lapses_when_the_waived_package_moves: a waiver covers only the locked
        version it names, so a bump fails until the waiver is removed or renewed
    test_regression_waived_pillow_imagemath_is_never_used: no source file imports or reads
        ImageMath, the module the pillow advisory affects
    test_names_module_finds_each_way_to_reach_a_module: the detector is able to fail
"""

import ast
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NOXFILE = ROOT / "noxfile.py"
LOCKFILE = ROOT / "uv.lock"
WAIVERS_NAME = "AUDIT_WAIVERS"
ADVISORY_ID = re.compile(r"^(GHSA(-[23456789cfghjmpqrvwx]{4}){3}|CVE-\d{4}-\d{4,})$")
EXACT_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^=\s]+)$")
PILLOW_ADVISORY = "GHSA-rr9w-vmjp-9cg9"
AFFECTED_MODULE = "ImageMath"
SOURCE_ROOTS = ("e8s", "scripts", "tests", "noxfile.py")


def audit_waivers() -> dict[str, str]:
    """Reads the AUDIT_WAIVERS literal from the noxfile without importing it.

    Returns:
        waivers: Each waived advisory ID mapped to the exact pin it covers.
    """
    tree = ast.parse(NOXFILE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == WAIVERS_NAME for target in node.targets
        ):
            waivers = ast.literal_eval(node.value)
            assert isinstance(waivers, dict)
            return {str(key): str(value) for key, value in waivers.items()}
    raise AssertionError(f"{WAIVERS_NAME} not found in {NOXFILE}")


def locked_versions() -> dict[str, str]:
    """Maps each package in uv.lock to its locked version.

    Returns:
        versions: Each locked package name, lower-cased, mapped to its version.
    """
    lock = tomllib.loads(LOCKFILE.read_text(encoding="utf-8"))
    return {
        package["name"].lower(): package["version"]
        for package in lock["package"]
        if "version" in package
    }


def names_module(source: str, module: str) -> bool:
    """Tells whether Python source imports or reads a module by name.

    Args:
        source: The text of one Python file.
        module: The last component of the module's dotted name, such as ImageMath.

    Returns:
        is_named: True when an import, an import-from or an attribute access reaches the module.
    """
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(
            alias.name.split(".")[-1] == module for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and (
            (node.module or "").split(".")[-1] == module
            or any(alias.name == module for alias in node.names)
        ):
            return True
        if isinstance(node, ast.Attribute) and node.attr == module:
            return True
    return False


def test_names_module_finds_each_way_to_reach_a_module() -> None:
    assert names_module("import PIL.ImageMath\n", AFFECTED_MODULE)
    assert names_module("from PIL import ImageMath\n", AFFECTED_MODULE)
    assert names_module("from PIL.ImageMath import lambda_eval\n", AFFECTED_MODULE)
    assert names_module("import PIL\nPIL.ImageMath.lambda_eval\n", AFFECTED_MODULE)
    assert not names_module("# ImageMath is not used\nfrom PIL import Image\n", AFFECTED_MODULE)


def test_each_waiver_names_an_advisory_and_an_exact_pin() -> None:
    for advisory, pin in audit_waivers().items():
        assert ADVISORY_ID.match(advisory), advisory
        assert EXACT_PIN.match(pin), pin


def test_regression_waiver_lapses_when_the_waived_package_moves() -> None:
    versions = locked_versions()
    for advisory, pin in audit_waivers().items():
        match = EXACT_PIN.match(pin)
        assert match, pin
        name, version = match.groups()
        assert versions.get(name.lower()) == version, (
            f"{advisory} waives {pin}, but uv.lock holds {name} {versions.get(name.lower())}: "
            f"remove the waiver from {WAIVERS_NAME} or re-check the advisory"
        )


def test_regression_waived_pillow_imagemath_is_never_used() -> None:
    if PILLOW_ADVISORY not in audit_waivers():
        return
    sources = [
        path
        for root in SOURCE_ROOTS
        for path in ([ROOT / root] if root.endswith(".py") else (ROOT / root).rglob("*.py"))
    ]
    users = [
        str(path.relative_to(ROOT))
        for path in sources
        if names_module(path.read_text(encoding="utf-8"), AFFECTED_MODULE)
    ]
    assert not users, f"{PILLOW_ADVISORY} is waived only while nothing uses {AFFECTED_MODULE}"
