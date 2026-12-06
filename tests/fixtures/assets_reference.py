#!/usr/bin/env python3

"""
assets_reference.py --- the asset writes as written before their descriptor fix, as an oracle

The library's asset writes close or hand over each descriptor exactly once. These functions keep
the earlier form, which stored the same bytes and raised the same errors, so tests can compare
every write with it. A file created in place gets the library's mode for files created in place,
0o600, not the earlier form's 0o644. They read `assets.CREATE_FLAGS` and
`durable_io.CREATED_FILE_MODE` at call time, so a test's swap of the flags applies to both; the
library binds the mode by name at import, so a swap of the mode on `durable_io` reaches only
these functions.

Contains:
    create_in_place(): creates an asset file exclusively at mode 0o600 and writes it
    link_from_temp(): writes a temp file and links it into place, as the earlier form did
"""

import os
import tempfile
from pathlib import Path

from e8s.show import assets, durable_io
from e8s.show.layout1 import TEMP_PREFIX


def create_in_place(path: Path, data: bytes) -> None:
    """Creates `path` exclusively at mode 0o600 and writes `data`, removing it if writing fails."""
    try:
        descriptor = os.open(path, assets.CREATE_FLAGS, durable_io.CREATED_FILE_MODE)
    except FileExistsError:
        return
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def link_from_temp(temp_dir: Path, path: Path, data: bytes) -> None:
    """Writes `data` to a temp file and links it to `path`, or creates `path` without links."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=temp_dir, prefix=TEMP_PREFIX)
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            return
        except OSError as error:
            if not assets._lacks_hard_links(error):
                raise
            create_in_place(path, data)
    finally:
        temp.unlink(missing_ok=True)
