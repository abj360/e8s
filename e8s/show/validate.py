"""
validate.py --- structural validation of sets, paths, dependencies and whole shows

Validators never raise on bad data: every problem becomes a ValidationIssue with a code,
a location and a hint. Safety rules (collisions, speed, bounds) belong to a consumer checker.
One transition's path checks are defined in validate_transition and importable from here.

Contains:
    validate_set(): checks a candidate set against the show
    compile_issues(): compiles chosen spots' paths through the engine and reports failures
    path_checks(): checks the spots a transition's paths name or face, and its counts
    validate_paths(): checks a transition's paths, including continuity through the engine
    validate_dependencies(): checks that the sheet reference resolves and is pinned
    skips_transition(): tells whether validate_show leaves a transition's paths unchecked
    transition_issues(): checks one consecutive transition's paths as validate_show does
    ShowChecks: supplies the per-set, per-transition and per-area checks of a whole-show run
    whole_show_checks(): returns the checks that read the whole show
    run_checks(): runs validate_show's checks in its issue order from the checks given
    validate_show(): checks everything plus set sequence, transitions, references and the timeline
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

from e8s.choreo.models import Placement, Set
from e8s.choreo.motion import DEFAULT_MOTIONS, MotionRegistry
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import E8sError
from e8s.core.ids import TransitionId, parse_ref
from e8s.core.json_types import JsonValue
from e8s.core.validation import ValidationIssue, ValidationReport
from e8s.sheet.templates import SheetStore, get_sheet
from e8s.show.change_models import ItemKey
from e8s.show.collab_models import Comment
from e8s.show.item_table import DRILL, FORMS, PIN, PLACEMENTS
from e8s.show.models import Show
from e8s.show.set_keys import set_key
from e8s.show.validate_comments import comment_issues
from e8s.show.validate_issue import ERROR, WARNING, make_issue
from e8s.show.validate_placements import placement_issues
from e8s.show.validate_refs import reference_issues
from e8s.show.validate_transition import compile_issues as compile_issues
from e8s.show.validate_transition import path_checks as path_checks
from e8s.show.validate_transition import skips_transition as skips_transition
from e8s.show.validate_transition import transition_issues as transition_issues
from e8s.show.validate_transition import validate_paths as validate_paths
from e8s.show.validate_values import (
    NonFiniteScan,
    first_set_issues,
    form_key_issues,
    id_issues,
    negative_count_issues,
    non_finite_issues,
    selection_issues,
    sequence_issues,
    too_long_issues,
)
from e8s.time.validate import validate_timeline


def _set_item(candidate: Set, role: str, **extra: JsonValue) -> dict[str, JsonValue]:
    return {"item": ItemKey(kind="set", path=(set_key(candidate),), role=role).to_json(), **extra}


def _placement_item(
    candidate: Set, entity: str, role: str, **extra: JsonValue
) -> dict[str, JsonValue]:
    item = ItemKey(kind="placement", path=(set_key(candidate), entity), role=role)
    return {"item": item.to_json(), **extra}


def _membership(show: Show, candidate: Set) -> list[ValidationIssue]:
    where = f"set {candidate.id}"
    cast_ids = set(show.cast.ids())
    placed = set(candidate.entity_ids())
    issues = [
        make_issue(
            ERROR,
            ErrorCode.MISSING_SPOT,
            where,
            f"{e} has no placement",
            "every spot is placed in every set",
            _set_item(candidate, PLACEMENTS, spot=e),
        )
        for e in show.cast.ids()
        if e not in placed
    ]
    issues += [
        make_issue(
            ERROR,
            ErrorCode.UNKNOWN_SPOT,
            where,
            f"{e} is not in the cast",
            "add the spot or remove the row",
            _set_item(candidate, PLACEMENTS, spot=e),
        )
        for e in candidate.entity_ids()
        if e not in cast_ids
    ]
    return issues


def _pins(show: Show, candidate: Set) -> list[ValidationIssue]:
    if candidate.id not in show.set_ids():
        return []
    stored = show.set(candidate.id)
    return [
        make_issue(
            ERROR,
            ErrorCode.PINNED_CHANGED,
            f"set {candidate.id} {p.entity}",
            "a pinned placement changed",
            "unpin it before editing",
            _placement_item(candidate, p.entity, PIN),
        )
        for p in stored.placements
        if p.pinned and p.entity in candidate.entity_ids() and candidate.get(p.entity) != p
    ]


def _form_issue(show: Show, candidate: Set, p: Placement) -> ValidationIssue | None:
    """Reports a placement naming a missing form, a form it is not in, or an unlisted form."""
    if p.form is None:
        return None
    form = show.forms.get(p.form)
    if form is None:
        return make_issue(
            ERROR,
            ErrorCode.UNKNOWN_FORM,
            f"set {candidate.id} {p.entity}",
            f"form {p.form} does not exist",
            "rebuild the form or clear the placement's form",
            _placement_item(candidate, p.entity, DRILL, form=p.form),
        )
    if p.entity not in form.members or form.set != candidate.id:
        return make_issue(
            ERROR,
            ErrorCode.NOT_IN_FORM,
            f"set {candidate.id} {p.entity}",
            f"not a member of {p.form} in this set",
            "add it to the form's members",
            _placement_item(candidate, p.entity, DRILL, form=p.form),
        )
    if p.form not in candidate.forms:
        return make_issue(
            ERROR,
            ErrorCode.UNLISTED_FORM,
            f"set {candidate.id} {p.entity}",
            f"set {candidate.id} does not list form {p.form}",
            "rebuild the form to list it on the set, or clear the placement's form",
            _placement_item(candidate, p.entity, DRILL, form=p.form),
        )
    return None


def _forms(show: Show, candidate: Set) -> list[ValidationIssue]:
    found = (_form_issue(show, candidate, p) for p in candidate.placements)
    return [issue for issue in found if issue is not None]


def _stale_forms(show: Show, candidate: Set) -> list[ValidationIssue]:
    """Warns about each form of the set with members, none of which stands on it in the set."""
    carried = {p.form for p in candidate.placements if p.form is not None}
    return [
        make_issue(
            WARNING,
            ErrorCode.STALE_FORM,
            f"set {candidate.id} form {form_id}",
            f"no spot of set {candidate.id} stands on form {form_id}",
            "place the set again with the form (rebuild works unless other forms took its spots),"
            " or delete it with delete_form()",
            _set_item(candidate, FORMS, form=form_id),
        )
        for form_id, form in show.forms.items()
        if form.set == candidate.id and form.spots and form_id not in carried
    ]


def validate_set(show: Show, candidate: Set) -> ValidationReport:
    """Checks a candidate set: every spot once, known IDs, forms, pins unchanged.

    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> validate_set(show, show.set("1")).ok
    True
    """
    issues = _membership(show, candidate) + _pins(show, candidate) + _forms(show, candidate)
    if candidate.id in show.set_ids():
        issues += _stale_forms(show, candidate)
    return ValidationReport(issues=tuple(issues))


def validate_dependencies(show: Show, store: SheetStore | None = None) -> ValidationReport:
    """Checks that the sheet reference resolves and its version is pinned in dependencies.

    >>> from e8s.examples import two_set_show
    >>> [str(i.code) for i in validate_dependencies(two_set_show()).issues]
    ['UNKNOWN_SHEET']
    """
    ref = show.sheet.ref
    kind, ref_id, version = parse_ref(ref)
    issues = []
    if show.dependencies.get(f"{kind}:{ref_id}") != version:
        issues.append(
            make_issue(
                ERROR,
                ErrorCode.UNPINNED_SHEET,
                "dependencies",
                f"{ref} is not pinned",
                "pin it with upgrade_dependency",
            )
        )
    try:
        get_sheet(ref, store)
    except E8sError as error:
        issues.append(
            make_issue(ERROR, ErrorCode.UNKNOWN_SHEET, "sheet", error.message, error.hint)
        )
    return ValidationReport(issues=tuple(issues))


class ShowChecks(NamedTuple):
    """Supplies the checks validate_show runs per set, per transition and over whole areas.

    An incremental run passes checks that reuse earlier results; validate_show passes checks
    that read the whole show. Either way run_checks keeps one issue order.

    Attributes:
        set_issues: Issues of one set, as validate_set reports them.
        transition_issues: Issues of one consecutive transition, as transition_issues reports.
        non_finite: Non-finite number issues, as non_finite_issues reports.
        references: Reference issues, as reference_issues reports.
        placements: Placement issues, as placement_issues reports.
    """

    set_issues: Callable[[Set], Sequence[ValidationIssue]]
    transition_issues: Callable[[TransitionId], Sequence[ValidationIssue]]
    non_finite: Callable[[], Sequence[ValidationIssue]]
    references: Callable[[], Sequence[ValidationIssue]]
    placements: Callable[[], Sequence[ValidationIssue]]


def whole_show_checks(show: Show, *, motions: MotionRegistry = DEFAULT_MOTIONS) -> ShowChecks:
    """Returns the checks that read the whole show, as validate_show runs them.

    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> list(whole_show_checks(show).set_issues(show.sets[0]))
    []

    Args:
        show: The show to check.
        motions: The custom motions that custom rows may name.

    Returns:
        checks: The per-set, per-transition and per-area checks of the whole show.
    """
    scan = NonFiniteScan()
    return ShowChecks(
        set_issues=lambda candidate: validate_set(show, candidate).issues,
        transition_issues=lambda tid: transition_issues(show, tid, scan=scan, motions=motions),
        non_finite=lambda: non_finite_issues(show, scan=scan),
        references=lambda: reference_issues(show),
        placements=lambda: placement_issues(show),
    )


def run_checks(
    show: Show, checks: ShowChecks, *, comments: Sequence[Comment] = ()
) -> ValidationReport:
    """Runs validate_show's checks in its issue order, without the sheet store's check.

    Sets come first, then transitions (unless the show is too long), then counts, sequence,
    form keys, selections, IDs, non-finite numbers, references, placements, comments and the
    timeline. Checks of counts, sequence, keys, selections, IDs, comments and the timeline
    always read the whole show.

    >>> from e8s.examples import two_set_show
    >>> show = two_set_show()
    >>> run_checks(show, whole_show_checks(show)).ok
    True

    Args:
        show: The show to check.
        checks: Where the per-set, per-transition and per-area issues come from.
        comments: Review comments whose anchors must resolve in the show.

    Returns:
        report: Every issue found, in validate_show's order.
    """
    issues = [issue for candidate in show.sets for issue in checks.set_issues(candidate)]
    too_long = too_long_issues(show)
    if not too_long:
        issues += [i for tid in show.transition_ids() for i in checks.transition_issues(tid)]
    issues += too_long + sequence_issues(show) + first_set_issues(show)
    issues += negative_count_issues(show)
    issues += form_key_issues(show) + selection_issues(show) + id_issues(show)
    issues += [*checks.non_finite(), *checks.references(), *checks.placements()]
    issues += comment_issues(show, comments)
    issues += validate_timeline(show.timeline).issues
    return ValidationReport(issues=tuple(issues))


def validate_show(
    show: Show,
    store: SheetStore | None = None,
    *,
    comments: Sequence[Comment] = (),
    motions: MotionRegistry = DEFAULT_MOTIONS,
) -> ValidationReport:
    """Checks sets, paths, dependencies (when a store is given), sequence and timeline.

    Comments live outside the show, so their anchors are checked only for the comments given.
    A show stores only a custom row's motion name, so paths compile with the motions passed;
    a name they lack is reported as UNKNOWN_REF.

    >>> import numpy as np
    >>> from e8s.choreo.motion import DEFAULT_MOTIONS, register_motion
    >>> from e8s.choreo.paths import custom_path
    >>> from e8s.examples import two_set_show
    >>> validate_show(two_set_show()).ok
    True
    >>> glide = lambda u, start, end, params: np.linspace(start, end, len(u))
    >>> motions = register_motion(DEFAULT_MOTIONS, "glide", glide)
    >>> show = two_set_show()
    >>> spec = custom_path(show.transition(("1", "2")), ["T1"], "glide", motions)
    >>> show = show.replace(transitions=(spec,))
    >>> validate_show(show, motions=motions).ok
    True
    >>> validate_show(show).ok
    False

    Args:
        show: The show to check.
        store: Sheet store that resolves the sheet reference; None skips that check.
        comments: Review comments whose anchors must resolve in the show.
        motions: The custom motions that custom rows may name.

    Returns:
        report: Every issue found; validation never raises on bad data.
    """
    report = run_checks(show, whole_show_checks(show, motions=motions), comments=comments)
    if store is None:
        return report
    return ValidationReport.merge(report, validate_dependencies(show, store))
