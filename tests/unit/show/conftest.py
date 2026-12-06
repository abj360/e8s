#!/usr/bin/env python3

"""
conftest.py --- shares fixtures among the show tests

Contains:
    no_reread_pauses: skips the pauses a torn-file reread waits, so damaged roots check at once
    no_hang_dump: cancels pytest's per-test hang dump for a test that races many threads
"""

import faulthandler
import time

import pytest


@pytest.fixture
def no_reread_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replaces time.sleep with a no-op for one test."""
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


@pytest.fixture
def no_hang_dump() -> None:
    """Cancels the stack dump pytest arms for one test that outlasts faulthandler_timeout."""
    # The dump reads racing threads' frames without the GIL and can fault; timeout marks name hangs.
    faulthandler.cancel_dump_traceback_later()
