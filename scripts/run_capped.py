#!/usr/bin/env python3

"""
run_capped.py --- runs a command with each of its processes limited to a fixed amount of memory

`run_capped.py --bytes N -- COMMAND...` lowers its own RLIMIT_DATA to N, then replaces itself with
the command, so the command and every process it starts or forks inherit the cap. RLIMIT_DATA
bounds a process's private writable memory, heap and anonymous mappings alike, which is what a
runaway allocation fills; address space that is reserved but never writable does not count, so a
normal start is not refused. An allocation past the cap fails, as a MemoryError in Python or an
abort in Rust, and the process exits nonzero instead of exhausting the machine. Only Linux
enforces the limit; elsewhere the command runs uncapped after a warning.

Contains:
    ENFORCING_PLATFORM: the platform whose kernel enforces the cap
    cap_memory(): limits this process's private writable memory, where the platform enforces it
    main(): parses the cap and the command, caps this process and runs the command in its place
"""

import argparse
import os
import subprocess
import sys

ENFORCING_PLATFORM = "linux"
COMMAND_SEPARATOR = "--"


def cap_memory(limit_bytes: int, platform: str = sys.platform) -> bool:
    """Limits this process's private writable memory, and that of its future children.

    Args:
        limit_bytes: The cap; a lower hard limit already in force is kept.
        platform: The host, as `sys.platform` names it.

    Returns:
        is_capped: True when the cap is in force, False on a platform that does not enforce it.
    """
    if platform != ENFORCING_PLATFORM:
        return False
    # Imported here: Windows has no resource module.
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    cap = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
    resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
    return True


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"the cap must be at least 1 byte, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    """Caps this process's memory, then runs the command in its place and returns its exit code.

    On POSIX the command replaces this process, so a parent that kills this process kills the
    command. On Windows, which has no exec, the command runs as a child.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    parser.add_argument("--bytes", type=_positive, required=True, help="the cap, in bytes")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the command to run")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == [COMMAND_SEPARATOR] else args.command
    if not command:
        parser.error("name the command to run after --")
    if not cap_memory(args.bytes):
        print(f"W: {sys.platform} does not enforce a memory cap; running uncapped", file=sys.stderr)
    if sys.platform == "win32":
        return subprocess.run(command, check=False).returncode
    os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
