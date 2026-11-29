#!/usr/bin/env python3

"""
test_run_capped.py --- tests the memory-capped launcher the mutation runs start their tests with

Contains:
    test_run_capped_fails_a_child_that_allocates_past_the_cap: a MemoryError and a nonzero exit,
        never a success, and the test process lives on
    test_run_capped_runs_a_child_under_the_cap_to_its_own_exit_code: the cap stays out of the way
    test_run_capped_caps_every_process_the_command_forks: a forked grandchild is capped too
    test_run_capped_keeps_a_lower_limit_already_in_force: never raises an existing soft limit
    test_lowest_limit_keeps_the_lowest_finite_limit: the cap, the soft or the hard limit
    test_cap_memory_is_off_where_the_kernel_does_not_enforce_it: no limit outside Linux
    test_run_capped_refuses_to_run_uncapped_under_ci: an `E:` line and exit 1 where it cannot cap
    test_regression_run_capped_warns_and_runs_uncapped_outside_ci: a `W:` line, then the
        command, through exec on POSIX and as a child process on Windows
    test_run_capped_refuses_a_missing_command_or_a_cap_below_one_byte: usage errors exit 2
"""

import os
import subprocess
import sys

import pytest

from scripts.run_capped import cap_memory, lowest_limit
from scripts.run_mutants import LAUNCHER, ROOT

CAP_BYTES = 256 * 1024**2
OVER_CAP_BYTES = 2 * CAP_BYTES
UNDER_CAP_BYTES = 16 * 1024**2
ALLOCATE = "import sys; buffer = bytearray({size}); sys.exit({code})"
FORK_AND_ALLOCATE = """
import os, sys
pid = os.fork()
if pid == 0:
    try:
        bytearray({size})
    except MemoryError:
        os._exit(7)
    os._exit(0)
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""
LOWER_SOFT_BYTES = 128 * 1024**2
UNLIMITED = -1
# Lowers the soft limit only, then starts the launcher, whose child prints the limits it got.
LOWER_THEN_LAUNCH = """
import os, resource, sys
resource.setrlimit(resource.RLIMIT_DATA, ({soft}, resource.RLIM_INFINITY))
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
"""
PRINT_LIMITS = "import resource; print(*resource.getrlimit(resource.RLIMIT_DATA))"
# Runs the launcher as it runs on a platform that cannot cap memory, whatever the host.
AS_UNCAPPED_PLATFORM = """
import sys
sys.path.insert(0, {root!r})
from scripts.run_capped import main
sys.exit(main(sys.argv[1:], platform={platform!r}))
"""
CI_VARIABLE = "CI"
# Faking win32 takes the launcher's subprocess branch, which runs on every host; faking a POSIX
# platform takes os.execvp, which on Windows starts the command and exits the caller with 0.
UNCAPPED_PLATFORMS = [
    "win32",
    pytest.param(
        "darwin",
        marks=pytest.mark.skipif(
            sys.platform == "win32", reason="Windows exec returns 0 before the command ends"
        ),
    ),
]
linux_only = pytest.mark.skipif(
    sys.platform != "linux", reason="only Linux enforces RLIMIT_DATA on allocations"
)


def _environment(*, is_ci: bool) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if key != CI_VARIABLE}
    return {**environment, CI_VARIABLE: "true"} if is_ci else environment


def _run_capped(script: str, cap: int = CAP_BYTES) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(LAUNCHER), "--bytes", str(cap), "--", sys.executable, "-c"]
    return subprocess.run(
        [*command, script],
        capture_output=True,
        encoding="utf-8",
        check=False,
        env=_environment(is_ci=False),
    )


def _run_as_uncapped_platform(platform: str, *, is_ci: bool) -> subprocess.CompletedProcess[str]:
    child = [sys.executable, "-c", ALLOCATE.format(size=UNDER_CAP_BYTES, code=5)]
    script = AS_UNCAPPED_PLATFORM.format(root=str(ROOT), platform=platform)
    return subprocess.run(
        [sys.executable, "-c", script, "--bytes", str(CAP_BYTES), "--", *child],
        capture_output=True,
        encoding="utf-8",
        check=False,
        env=_environment(is_ci=is_ci),
    )


@linux_only
def test_run_capped_fails_a_child_that_allocates_past_the_cap() -> None:
    uncapped = subprocess.run(
        [sys.executable, "-c", ALLOCATE.format(size=OVER_CAP_BYTES, code=0)], check=False
    )
    assert uncapped.returncode == 0
    capped = _run_capped(ALLOCATE.format(size=OVER_CAP_BYTES, code=0))
    assert capped.returncode != 0
    assert "MemoryError" in capped.stderr


def test_run_capped_runs_a_child_under_the_cap_to_its_own_exit_code() -> None:
    result = _run_capped(ALLOCATE.format(size=UNDER_CAP_BYTES, code=3))
    assert result.returncode == 3


@linux_only
def test_run_capped_caps_every_process_the_command_forks() -> None:
    assert _run_capped(FORK_AND_ALLOCATE.format(size=OVER_CAP_BYTES)).returncode == 7
    assert _run_capped(FORK_AND_ALLOCATE.format(size=UNDER_CAP_BYTES)).returncode == 0


@linux_only
def test_run_capped_keeps_a_lower_limit_already_in_force() -> None:
    script = LOWER_THEN_LAUNCH.format(soft=LOWER_SOFT_BYTES)
    launch = [str(LAUNCHER), "--bytes", str(CAP_BYTES), "--", sys.executable, "-c", PRINT_LIMITS]
    result = subprocess.run(
        [sys.executable, "-c", script, *launch], capture_output=True, encoding="utf-8", check=True
    )
    assert result.stdout.split() == [str(LOWER_SOFT_BYTES), str(LOWER_SOFT_BYTES)]


@pytest.mark.parametrize(
    ("soft", "hard", "expected"),
    [
        (UNLIMITED, UNLIMITED, CAP_BYTES),
        (LOWER_SOFT_BYTES, UNLIMITED, LOWER_SOFT_BYTES),
        (UNLIMITED, LOWER_SOFT_BYTES, LOWER_SOFT_BYTES),
        (OVER_CAP_BYTES, OVER_CAP_BYTES, CAP_BYTES),
    ],
)
def test_lowest_limit_keeps_the_lowest_finite_limit(soft: int, hard: int, expected: int) -> None:
    assert lowest_limit(CAP_BYTES, soft, hard, unlimited=UNLIMITED) == expected


def test_cap_memory_is_off_where_the_kernel_does_not_enforce_it() -> None:
    assert cap_memory(CAP_BYTES, platform="darwin") is False
    assert cap_memory(CAP_BYTES, platform="win32") is False


@pytest.mark.parametrize("platform", UNCAPPED_PLATFORMS)
def test_run_capped_refuses_to_run_uncapped_under_ci(platform: str) -> None:
    result = _run_as_uncapped_platform(platform, is_ci=True)
    assert result.returncode == 1
    assert result.stderr.startswith(f"E: {platform} does not enforce a memory cap")


@pytest.mark.parametrize("platform", UNCAPPED_PLATFORMS)
def test_regression_run_capped_warns_and_runs_uncapped_outside_ci(platform: str) -> None:
    result = _run_as_uncapped_platform(platform, is_ci=False)
    assert result.returncode == 5
    assert result.stderr.startswith(f"W: {platform} does not enforce a memory cap")


@pytest.mark.parametrize(
    "arguments", [["--bytes", "0", "--", "true"], ["--bytes", "1"], ["--bytes", "1", "--"]]
)
def test_run_capped_refuses_a_missing_command_or_a_cap_below_one_byte(
    arguments: list[str],
) -> None:
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), *arguments],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 2
