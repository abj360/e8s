#!/usr/bin/env python3

"""
test_parity_time.py --- gates the compiled clock against the v0.4.0 oracle and against its own
wasm build

Contains:
    test_clock_matches_v040_on_10000_timelines: converts counts to seconds and reads the tempo on
        10,000 seeded timelines within 4 ulp of v0.4.0, bit for bit where no section ramps, and
        round-trips the counts of those without a ramp bit for bit
    test_clock_cases_match_v040: gives the 200-timeline and the timed conversions as v0.4.0 did
    test_measure_labels_match_v040: labels counts with measures, finds them back and refuses
        lookups as v0.4.0 did, on 300 seeded settings
    test_timeline_findings_match_v040: reports the findings of 400 seeded unchecked timelines
        with the codes, order, places, messages and hints v0.4.0 reported
    flat_timeline(): encodes a timeline in the flat form the wasm build reads
    wasm_build(): builds the wasm crate with the dist profile, the checkout's folder stripped
    test_regression_wasm_build_holds_no_checkout_path: the wasm bytes never name the folder the
        repository is checked out in
    wasm_glue(): builds the wasm crate and its Node glue with the pinned wasm-bindgen
    test_wasm_clock_matches_native_on_10000_timelines: the wasm build, run under Node, gives
        every value the native core gives, bit for bit
"""

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt

import e8s
from e8s._core import time as core_time
from e8s.time.models import Timeline
from tests.parity.cases import Output
from tests.parity.cases_time import MANY_TIMELINES, seeded_timelines
from tests.parity.run import REPO_ROOT, AreaRun

PREFIX = "time."
MANY_CASE = "clock_on_10000_seeded_timelines"
VALUE_KEYS = ("val:seconds", "val:tempo")
STEADY_ROUND_TRIP = "val:counts_back_steady"
FLAT_MODES = {"counts": 0.0, "seconds": 1.0, "cues": 2.0}
WASM_TARGET = "wasm32-unknown-unknown"
WASM_MANIFEST = "crates/e8s-wasm/Cargo.toml"
WASM_PROFILE = "dist"
WASM_FILE = "e8s_wasm.wasm"
# e8s-core is a path dependency from outside the wasm workspace, so rustc sees its absolute
# paths; the build strips the checkout's folder from them, as `nox -s rust` does.
WASM_REMAP_KEY = f"target.{WASM_TARGET}.rustflags"
GLUE_FILE = "e8s_wasm.js"
EXECUTABLE_SUFFIX = ".exe" if sys.platform == "win32" else ""
WASM_BINDGEN = REPO_ROOT / ".cargo-tools" / "bin" / f"wasm-bindgen{EXECUTABLE_SUFFIX}"
NODE_RUNNER = Path(__file__).resolve().with_name("wasm_clock.mjs")
LITTLE_ENDIAN_F64 = "<f8"
MEASURE_CASE = "measure_labels_on_seeded_settings"
MEASURE_REFUSALS = "measure_refusals"
IN_MEASURE = "val:count_in_measure"
FINDINGS_CASE = "timeline_findings_on_seeded_timelines"
TIMELINE_CODES = (
    "TEMPO_MISSING",
    "TEMPO_START",
    "TEMPO_ORDER",
    "TEMPO_NONPOSITIVE",
    "RAMP_INCOMPLETE",
    "RAMP_LENGTH",
    "RAMP_CUT",
    "HOLD_NEGATIVE",
    "HOLD_OVERLAP",
    "MARKER_RANGE",
    "MARKER_DUPLICATE",
    "CUE_NEGATIVE",
    "CUE_DUPLICATE",
    "MEASURE_LENGTH",
    "AUDIO_RANGE",
    "AUDIO_DUPLICATE",
)


def _passed(run: AreaRun, case: str) -> None:
    report = run.reports[f"{PREFIX}{case}"]
    assert report.discrete_mismatches == ()
    assert report.past_gate == ()


def _bits(values: Output) -> npt.NDArray[np.int64]:
    assert isinstance(values, np.ndarray)
    return np.asarray(values, dtype=np.float64).view(np.int64)


def test_clock_matches_v040_on_10000_timelines(parity_area: Callable[[str], AreaRun]) -> None:
    served = (e8s.count_to_seconds, e8s.seconds_to_count, e8s.tempo_at)
    assert served == (
        core_time.count_to_seconds,
        core_time.seconds_to_count,
        core_time.tempo_at,
    )
    run = parity_area("time")
    _passed(run, MANY_CASE)
    oracle, core = run.oracle[f"{PREFIX}{MANY_CASE}"], run.core[f"{PREFIX}{MANY_CASE}"]
    queries = np.asarray(oracle["queries"], dtype=np.int64)
    ramps = np.asarray(oracle["ramps"], dtype=np.int64)
    assert len(queries) == MANY_TIMELINES
    steady = np.repeat(ramps, queries) == 0
    assert 0 < int(steady.sum()) < len(steady)
    for key in VALUE_KEYS:
        assert np.array_equal(_bits(oracle[key])[steady], _bits(core[key])[steady]), key
    oracle_back = _bits(oracle[STEADY_ROUND_TRIP])
    assert len(oracle_back) == int(steady.sum())
    assert np.array_equal(oracle_back, _bits(core[STEADY_ROUND_TRIP]))


def test_clock_cases_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    run = parity_area("time")
    _passed(run, "clock_on_200_seeded_timelines")
    _passed(run, "count_to_seconds_timed")
    assert run.reports[f"{PREFIX}count_to_seconds_timed"].values > 0


def _served_by_the_core(names: tuple[str, ...]) -> None:
    for name in names:
        assert getattr(e8s, name) is getattr(core_time, name), name


def test_measure_labels_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    _served_by_the_core(("count_to_measure", "measure_to_count"))
    run = parity_area("time")
    _passed(run, MEASURE_CASE)
    _passed(run, MEASURE_REFUSALS)
    refusals = f"{PREFIX}{MEASURE_REFUSALS}"
    assert run.oracle[refusals]["refusals"] == run.core[refusals]["refusals"]
    oracle, core = run.oracle[f"{PREFIX}{MEASURE_CASE}"], run.core[f"{PREFIX}{MEASURE_CASE}"]
    assert oracle["lookups"] == core["lookups"]
    measures = np.asarray(oracle["measures"], dtype=np.int64)
    assert np.array_equal(measures, np.asarray(core["measures"], dtype=np.int64))
    assert np.array_equal(_bits(oracle[IN_MEASURE]), _bits(core[IN_MEASURE]))
    lookups = core["lookups"]
    assert isinstance(lookups, list)
    errors = {str(record.get("error")) for record in lookups if isinstance(record, dict)}
    assert {"None", "TimeRangeError"} <= errors


def test_timeline_findings_match_v040(parity_area: Callable[[str], AreaRun]) -> None:
    _served_by_the_core(("validate_timeline",))
    run = parity_area("time")
    _passed(run, FINDINGS_CASE)
    oracle, core = run.oracle[f"{PREFIX}{FINDINGS_CASE}"], run.core[f"{PREFIX}{FINDINGS_CASE}"]
    assert oracle["findings"] == core["findings"]
    findings = core["findings"]
    assert isinstance(findings, list)
    codes = {
        str(issue[1])
        for report in findings
        if isinstance(report, dict) and isinstance(report["issues"], list)
        for issue in report["issues"]
        if isinstance(issue, list)
    }
    assert codes == set(TIMELINE_CODES)


def flat_timeline(timeline: Timeline) -> list[float]:
    """Encodes a timeline in the flat form the wasm build reads.

    Args:
        timeline: The timeline to encode.

    Returns:
        flat: The mode code, the section count, four numbers per section with NaN for a missing
            ramp value, the hold count and two numbers per hold.
    """
    flat = [FLAT_MODES[timeline.mode.value], float(len(timeline.tempos))]
    for section in timeline.tempos:
        ramp_to = np.nan if section.ramp_to is None else section.ramp_to
        ramp_counts = np.nan if section.ramp_counts is None else section.ramp_counts
        flat += [section.at_count, section.counts_per_minute, ramp_to, ramp_counts]
    flat.append(float(len(timeline.holds)))
    for hold in timeline.holds:
        flat += [hold.at_count, hold.seconds]
    return flat


def _run(command: list[str]) -> str:
    done = subprocess.run(
        command, cwd=REPO_ROOT, capture_output=True, encoding="utf-8", check=False
    )
    assert done.returncode == 0, f"{' '.join(command)}\n{done.stderr}"
    return done.stdout


def wasm_build() -> Path:
    """Builds the wasm crate with the dist profile, the checkout's folder stripped from its paths.

    Returns:
        wasm: The path of the built WebAssembly module.
    """
    manifest = ["--manifest-path", WASM_MANIFEST]
    remap = json.dumps(f"--remap-path-prefix={REPO_ROOT}=")
    build = ["cargo", "build", *manifest, "--target", WASM_TARGET, "--profile", WASM_PROFILE]
    _run([*build, "--locked", "--config", f"{WASM_REMAP_KEY} = [{remap}]"])
    metadata = json.loads(
        _run(["cargo", "metadata", *manifest, "--format-version", "1", "--no-deps"])
    )
    return Path(metadata["target_directory"]) / WASM_TARGET / WASM_PROFILE / WASM_FILE


def test_regression_wasm_build_holds_no_checkout_path() -> None:
    """Once the wasm crate left the root workspace, its panic locations named e8s-core's sources
    by absolute path, so the wasm bytes changed with the folder the repository sat in."""
    wasm = wasm_build().read_bytes()
    assert str(REPO_ROOT).encode() not in wasm


def wasm_glue(out: Path) -> Path:
    """Builds the wasm crate and its Node glue with the pinned wasm-bindgen.

    Args:
        out: The folder the glue is written to.

    Returns:
        glue: The path of the glue's CommonJS module.
    """
    assert WASM_BINDGEN.is_file(), f"E: {WASM_BINDGEN} is missing; run `nox -s parity -- time`"
    wasm = wasm_build()
    _run([str(WASM_BINDGEN), "--target", "nodejs", "--out-dir", str(out), str(wasm)])
    return out / GLUE_FILE


def test_wasm_clock_matches_native_on_10000_timelines(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None, "E: Node is not on PATH"
    glue = wasm_glue(tmp_path / "glue")
    stream: list[float] = [float(MANY_TIMELINES)]
    native: list[npt.NDArray[np.float64]] = []
    for timeline, counts in seeded_timelines(e8s, MANY_TIMELINES):
        flat = flat_timeline(timeline)
        stream += [float(len(flat)), *flat, float(len(counts)), *counts]
        native.append(core_time.count_to_seconds_batch(timeline, np.array(counts)))
    cases, out = tmp_path / "cases.f64", tmp_path / "wasm.f64"
    np.asarray(stream, dtype=LITTLE_ENDIAN_F64).tofile(cases)
    _run([node, str(NODE_RUNNER), str(glue), str(cases), str(out)])
    expected = np.concatenate(native)
    wasm = np.fromfile(out, dtype=LITTLE_ENDIAN_F64)
    assert len(wasm) == len(expected)
    assert np.array_equal(_bits(wasm), _bits(expected))
