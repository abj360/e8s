#!/usr/bin/env python3

"""
run_capped.py --- runs a command with each of its processes limited to a fixed amount of memory

`run_capped.py --bytes N -- COMMAND...` lowers its own RLIMIT_DATA to N, then replaces itself with
the command, so the command and every process it starts or forks inherit the cap. RLIMIT_DATA
bounds a process's private writable memory, heap and anonymous mappings alike, which is what a
runaway allocation fills; address space that is reserved but never writable does not count, so a
normal start is not refused. An allocation past the cap fails, as a MemoryError in Python or an
abort in Rust, and the process exits nonzero instead of exhausting the machine. Only Linux
enforces the limit. Elsewhere the command runs uncapped after a warning, except under CI (the
`CI` environment variable is set), where the launcher refuses and exits 1, so a runner on the
wrong platform never runs a test uncapped.

Contains:
    ENFORCING_PLATFORM: the platform whose kernel enforces the cap
    CI_VARIABLE: the environment variable that marks a CI run, where running uncapped is refused
    lowest_limit(): picks the cap or a lower limit already in force, whichever is lowest
    cap_memory(): limits this process's private writable memory, where the platform enforces it
    main(): parses the cap and the command, caps this process and runs the command in its place
"""

import argparse
import os
import subprocess
import sys

ENFORCING_PLATFORM = "linux"
COMMAND_SEPARATOR = "--"
CI_VARIABLE = "CI"
REFUSED = 1


def lowest_limit(limit_bytes: int, soft: int, hard: int, *, unlimited: int) -> int:
    """Picks the cap or a lower soft or hard limit already in force, whichever is lowest.

    Args:
        limit_bytes: The cap asked for.
        soft: The soft limit in force.
        hard: The hard limit in force.
        unlimited: The value that marks a limit as absent.

    Returns:
        limit: The lowest of the three, leaving out absent limits.
    """
    return min([limit_bytes, *(value for value in (soft, hard) if value != unlimited)])


def cap_memory(limit_bytes: int, platform: str = sys.platform) -> bool:
    """Limits this process's private writable memory, and that of its future children.

    A lower soft or hard limit already in force is kept: the launcher only ever lowers it.

    Args:
        limit_bytes: The cap asked for.
        platform: The host, as `sys.platform` names it.

    Returns:
        is_capped: True when the cap is in force, False on a platform that does not enforce it.
    """
    if platform != ENFORCING_PLATFORM:
        return False
    # Imported here: Windows has no resource module.
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    cap = lowest_limit(limit_bytes, soft, hard, unlimited=resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
    return True


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"the cap must be at least 1 byte, got {value}")
    return value


def main(argv: list[str] | None = None, platform: str | None = None) -> int:
    """Caps this process's memory, then runs the command in its place and returns its exit code.

    Where the platform cannot cap memory, a CI run is refused with exit code 1 and a local run
    goes ahead uncapped after a warning. On POSIX the command replaces this process, so a parent
    that kills this process kills the command. On Windows, which has no exec, the command runs as
    a child.

    Args:
        argv: The arguments after the program name; the process's own by default.
        platform: The host, as `sys.platform` names it; the running one by default.
    """
    host = platform or sys.platform
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    parser.add_argument("--bytes", type=_positive, required=True, help="the cap, in bytes")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the command to run")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == [COMMAND_SEPARATOR] else args.command
    if not command:
        parser.error("name the command to run after --")
    if not cap_memory(args.bytes, host):
        uncapped = f"{host} does not enforce a memory cap"
        if os.environ.get(CI_VARIABLE):
            print(f"E: {uncapped}; refusing to run uncapped under CI", file=sys.stderr)
            return REFUSED
        print(f"W: {uncapped}; running uncapped", file=sys.stderr)
    if host == "win32":
        return subprocess.run(command, check=False).returncode
    os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
