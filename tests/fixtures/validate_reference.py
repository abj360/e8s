#!/usr/bin/env python3

"""
validate_reference.py --- whole-show validation as written before its work was cut, as an oracle

The library's whole-show validation avoids repeated work. These functions keep the earlier, plainer
form: both sets' spots listed again for every spot compiled, every set searched for non-finite
numbers by each transition that reaches it, then the whole show searched again. Property tests
compare the two on valid and invalid shows.

Contains:
    has_non_finite(): tells whether a value holds an infinite or NaN number, by a full search
    non_finite_issues(): reports the first non-finite numbers by field path, by a full search
    skips_transition(): tells whether validate_show leaves a transition's paths unchecked
    compile_issues(): compiles each given spot's path, listing both sets' spots per spot
    validate_paths(): checks a transition's paths with the reference compile step
    transition_issues(): checks one consecutive transition's paths as validate_show does
    whole_show_checks(): returns the reference checks that read the whole show
    validate_show(): runs validate_show's checks with the reference functions
"""

import math
from collections.abc import Iterable, Iterator, Mapping
from itertools import islice

from e8s.choreo.engine import PathEngine
from e8s.choreo.path_models import TransitionSpec
from e8s.core.error_codes import ErrorCode
from e8s.core.errors import E8sError
from e8s.core.ids import TransitionId, format_tid
from e8s.core.types import FrozenModel
from e8s.core.validation import ValidationIssue, ValidationReport
from e8s.show.change_models import ItemKey
from e8s.show.models import Show
from e8s.show.validate import ShowChecks, path_checks, run_checks, validate_set
from e8s.show.validate_issue import ERROR
from e8s.show.validate_placements import placement_issues
from e8s.show.validate_refs import reference_issues
from e8s.show.validate_transition import _compile_issue, _counterpart, _folder, _with_spec
from e8s.show.validate_values import MAX_NON_FINITE_ISSUES


def _non_finite_values(value: object, path: str, known: object) -> Iterator[tuple[str, float]]:
    if value is known:
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            yield path, value
    elif isinstance(value, FrozenModel):
        same = type(known) is type(value)
        for name in type(value)._field_names():
            inner = getattr(known, name) if same else None
            yield from _non_finite_values(
                getattr(value, name), f"{path}.{name}" if path else name, inner
            )
    elif isinstance(value, Mapping):
        for key, item in value.items():
            inner = known.get(key) if isinstance(known, Mapping) else None
            yield from _non_finite_values(item, f"{path}.{key}", inner)
    elif isinstance(value, tuple | list):
        for index, item in enumerate(value):
            inner = known[index] if isinstance(known, tuple | list) and index < len(known) else None
            yield from _non_finite_values(item, f"{path}[{index}]", inner)


def has_non_finite(value: object, known: object = None) -> bool:
    """Tells whether a value holds an infinite or NaN number, by a full search."""
    return next(_non_finite_values(value, "", known), None) is not None


def non_finite_issues(show: Show, known: Show | None = None) -> list[ValidationIssue]:
    """Reports the first MAX_NON_FINITE_ISSUES non-finite numbers by field path."""
    found = islice(_non_finite_values(show, "", known), MAX_NON_FINITE_ISSUES)
    return [
        ValidationIssue(
            level=ERROR,
            code=ErrorCode.NOT_FINITE,
            where=path,
            message=f"{path} is {value}",
            hint="use a finite number",
            context={"path": path, "value": str(value)},
        )
        for path, value in found
    ]


def skips_transition(show: Show, tid: TransitionId, known: Show | None = None) -> bool:
    """Tells whether validate_show leaves a transition's paths unchecked, by full searches."""
    parts = (show.set(tid.from_set), show.set(tid.to_set), show.lookup.stored.get(tid))
    counterparts: tuple[object, ...] = (None, None, None)
    if known is not None:
        counterparts = (
            _counterpart(known, tid.from_set),
            _counterpart(known, tid.to_set),
            known.lookup.stored.get(tid),
        )
    if any(
        part is not None and has_non_finite(part, counterpart)
        for part, counterpart in zip(parts, counterparts, strict=True)
    ):
        return True
    return show.set(tid.to_set).counts < 0


def compile_issues(
    show: Show, spec: TransitionSpec, entities: Iterable[str]
) -> list[ValidationIssue]:
    """Compiles each given spot's path, listing both sets' spots again for every spot."""
    trial = _with_spec(show, spec)
    where = format_tid(spec.id)
    issues = []
    a, b = trial.set(spec.id[0]), trial.set(spec.id[1])
    engine = PathEngine(trial, cache=False)
    folder = _folder(show, spec.id)
    for entity in entities:
        if entity not in a.entity_ids() or entity not in b.entity_ids():
            continue
        try:
            engine.compile_entity(entity, spec.id)
        except E8sError as error:
            item = ItemKey(kind="path_row", path=(folder, entity))
            issues.append(_compile_issue(error, f"{where} {entity}", item))
    return issues


def validate_paths(show: Show, spec: TransitionSpec) -> ValidationReport:
    """Checks a transition's paths with the reference compile step."""
    issues = path_checks(show, spec) + compile_issues(show, spec, show.cast.ids())
    return ValidationReport(issues=tuple(issues))


def transition_issues(show: Show, tid: TransitionId) -> list[ValidationIssue]:
    """Checks one consecutive transition's paths as validate_show does."""
    if skips_transition(show, tid):
        return []
    return list(validate_paths(show, show.transition(tid)).issues)


def whole_show_checks(show: Show) -> ShowChecks:
    """Returns the reference checks that read the whole show."""
    return ShowChecks(
        set_issues=lambda candidate: validate_set(show, candidate).issues,
        transition_issues=lambda tid: transition_issues(show, tid),
        non_finite=lambda: non_finite_issues(show),
        references=lambda: reference_issues(show),
        placements=lambda: placement_issues(show),
    )


def validate_show(show: Show) -> ValidationReport:
    """Runs validate_show's checks, with no sheet store and no comments, by the reference."""
    return run_checks(show, whole_show_checks(show))
