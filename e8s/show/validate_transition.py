"""
validate_transition.py --- checks one transition's paths: the spots they name, counts and compile

Contains:
    compile_issues(): compiles chosen spots' paths through the engine and reports failures
    path_checks(): checks the spots a transition's paths name or face, and its counts
    validate_paths(): checks a transition's paths, including continuity through the engine
    skips_transition(): tells whether validate_show leaves a transition's paths unchecked
    transition_issues(): checks one consecutive transition's paths as validate_show does
"""

import math
from collections.abc import Iterable

from e8s.choreo.engine import PathEngine
from e8s.choreo.models import Set
from e8s.choreo.motion import DEFAULT_MOTIONS, MotionRegistry
from e8s.choreo.path_models import TransitionSpec
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import ContinuityError, E8sError
from e8s.core.ids import SetId, TransitionId, format_tid
from e8s.core.validation import ValidationIssue, ValidationReport
from e8s.show.change_models import ItemKey
from e8s.show.item_table import transition_key
from e8s.show.models import Show
from e8s.show.set_keys import set_key
from e8s.show.validate_issue import ERROR, make_issue
from e8s.show.validate_path_refs import path_spot_issues
from e8s.show.validate_values import NonFiniteScan


def _with_spec(show: Show, spec: TransitionSpec) -> Show:
    if show.transition(spec.id) == spec:
        return show
    others = tuple(t for t in show.transitions if t.id != spec.id)
    return show.replace(transitions=(*others, spec))


def _folder(show: Show, tid: tuple[str, str]) -> str:
    return transition_key({set_id: set_key(show.set(set_id)) for set_id in tid}, tid)


def _compile_issue(error: E8sError, where: str, item: ItemKey) -> ValidationIssue:
    code = ErrorCode.CONTINUITY if isinstance(error, ContinuityError) else error.code
    return make_issue(ERROR, code, where, error.message, error.hint, {"item": item.to_json()})


def compile_issues(
    show: Show,
    spec: TransitionSpec,
    entities: Iterable[str],
    *,
    motions: MotionRegistry = DEFAULT_MOTIONS,
) -> list[ValidationIssue]:
    """Compiles each given spot's path through the engine and reports the ones that fail.

    A spot not placed in both sets of the transition is skipped. A custom row compiles with the
    motion `motions` holds under its name; a name it lacks is reported as UNKNOWN_REF.

    Args:
        show: The show the transition belongs to.
        spec: The transition's paths, stored or candidate.
        entities: The spots to compile, in report order.
        motions: The custom motions that custom rows may name.

    Returns:
        issues: One issue per spot whose path does not compile, in the order given.

    >>> import numpy as np
    >>> from e8s.choreo.motion import DEFAULT_MOTIONS, register_motion
    >>> from e8s.choreo.paths import custom_path
    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> compile_issues(show, show.transition(("1", "2")), show.cast.ids())
    []
    >>> glide = lambda u, start, end, params: np.linspace(start, end, len(u))
    >>> motions = register_motion(DEFAULT_MOTIONS, "glide", glide)
    >>> spec = custom_path(show.transition(("1", "2")), ["T1"], "glide", motions)
    >>> compile_issues(show, spec, show.cast.ids(), motions=motions)
    []
    >>> [str(issue.code) for issue in compile_issues(show, spec, show.cast.ids())]
    ['UNKNOWN_REF']
    """
    trial = _with_spec(show, spec)
    where = format_tid(spec.id)
    issues = []
    a, b = trial.set(spec.id[0]), trial.set(spec.id[1])
    placed = frozenset(a.entity_ids()) & frozenset(b.entity_ids())
    engine = PathEngine(trial, cache=False, motions=motions)
    folder = _folder(show, spec.id)
    for entity in entities:
        if entity not in placed:
            continue
        try:
            engine.compile_entity(entity, spec.id)
        except E8sError as error:
            item = ItemKey(kind="path_row", path=(folder, entity))
            issues.append(_compile_issue(error, f"{where} {entity}", item))
    return issues


def path_checks(show: Show, spec: TransitionSpec) -> list[ValidationIssue]:
    """Checks a transition's paths without the engine: the spots they name or face, and counts.

    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> path_checks(show, show.transition(("1", "2")))
    []

    Args:
        show: The show the transition belongs to.
        spec: The transition's paths, stored or candidate.

    Returns:
        issues: Unknown or faced spots outside the cast, then a counts mismatch, if any.
    """
    issues = path_spot_issues(show, [spec])
    expected = show.set(spec.id[1]).counts
    if not math.isclose(spec.counts, expected):
        issues.append(
            make_issue(
                ERROR,
                ErrorCode.COUNTS_MISMATCH,
                format_tid(spec.id),
                f"paths span {spec.counts} counts, set {spec.id[1]} has {expected}",
                "retime with set_counts",
                {
                    "item": ItemKey(kind="transition", path=(_folder(show, spec.id),)).to_json(),
                    "counts": spec.counts,
                    "expected": expected,
                },
            )
        )
    return issues


def validate_paths(
    show: Show, spec: TransitionSpec, *, motions: MotionRegistry = DEFAULT_MOTIONS
) -> ValidationReport:
    """Checks a transition's paths: known spots, counts, windows, style params, continuity.

    >>> import numpy as np
    >>> from e8s.choreo.motion import DEFAULT_MOTIONS, register_motion
    >>> from e8s.choreo.paths import custom_path
    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> validate_paths(show, show.transition(("1", "2"))).ok
    True
    >>> glide = lambda u, start, end, params: np.linspace(start, end, len(u))
    >>> motions = register_motion(DEFAULT_MOTIONS, "glide", glide)
    >>> spec = custom_path(show.transition(("1", "2")), ["T1"], "glide", motions)
    >>> validate_paths(show, spec, motions=motions).ok
    True

    Args:
        show: The show the transition belongs to.
        spec: The transition's paths, stored or candidate.
        motions: The custom motions that custom rows may name.

    Returns:
        report: The path checks' issues, then one issue per spot whose path does not compile.
    """
    entities = show.cast.ids()
    issues = path_checks(show, spec) + compile_issues(show, spec, entities, motions=motions)
    return ValidationReport(issues=tuple(issues))


def _counterpart(known: Show, set_id: SetId) -> Set | None:
    position = known.lookup.positions.get(set_id)
    return None if position is None else known.sets[position]


def skips_transition(
    show: Show, tid: TransitionId, known: Show | None = None, *, scan: NonFiniteScan | None = None
) -> bool:
    """Tells whether validate_show leaves a transition's paths unchecked.

    It does when either set or the stored paths hold a non-finite number, which NOT_FINITE
    reports, or when the destination set has negative counts, which TIME_RANGE reports.

    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> skips_transition(show, show.transition_ids()[0])
    False

    Args:
        show: The show the transition belongs to.
        tid: One of the show's consecutive transitions.
        known: An earlier show that holds no non-finite number; parts of `show` that are the
            very objects found at the same place in it are not searched.
        scan: A scan shared with other searches of the same show; a fresh one by default.

    Returns:
        skipped: Whether the transition's paths go unchecked.
    """
    search = NonFiniteScan() if scan is None else scan
    parts = (show.set(tid.from_set), show.set(tid.to_set), show.lookup.stored.get(tid))
    counterparts: tuple[object, ...] = (None, None, None)
    if known is not None:
        counterparts = (
            _counterpart(known, tid.from_set),
            _counterpart(known, tid.to_set),
            known.lookup.stored.get(tid),
        )
    if any(
        part is not None and search.holds(part, counterpart)
        for part, counterpart in zip(parts, counterparts, strict=True)
    ):
        return True
    return show.set(tid.to_set).counts < 0


def transition_issues(
    show: Show,
    tid: TransitionId,
    *,
    scan: NonFiniteScan | None = None,
    motions: MotionRegistry = DEFAULT_MOTIONS,
) -> list[ValidationIssue]:
    """Checks one consecutive transition's paths as validate_show does.

    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> transition_issues(show, show.transition_ids()[0])
    []

    Args:
        show: The show the transition belongs to.
        tid: One of the show's consecutive transitions.
        scan: A scan shared with other searches of the same show; a fresh one by default.
        motions: The custom motions that custom rows may name.

    Returns:
        issues: The paths' issues; none when skips_transition says the paths go unchecked.
    """
    if skips_transition(show, tid, scan=scan):
        return []
    return list(validate_paths(show, show.transition(tid), motions=motions).issues)
