"""Gate 2 of spec v0.4 (3.5.1): which new templates are flagged, and which windows that makes
anomalous. Pure functions; none of them takes a label.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set

import numpy as np

from cascadelad.verifiers.new_templates import TemplateKey
from cascadelad.verifiers.template_judge import Judgement, as_array

Answers = Mapping[TemplateKey, Sequence[Judgement]]  # one per asked line, in order of occurrence

# rule name -> the sources it needs
RULES: dict[str, frozenset[str]] = {
    "routing": frozenset(),
    "severity": frozenset({"severity"}),
    "none": frozenset({"main"}),
    "own_confidence": frozenset({"main"}),
    "same_model": frozenset({"main"}),
    "two_models": frozenset({"main", "second"}),
    "llm_severity": frozenset({"main", "severity"}),
    "two_models_severity": frozenset({"main", "second", "severity"}),
}


def _is_fault(judgements: Sequence[Judgement]) -> bool:
    """A has the largest average probability; a tie goes to A and a format error counts as A."""
    if any(j.format_error for j in judgements):
        return True
    a, b, c = as_array(judgements).mean(axis=0)
    return bool(a >= max(b, c))


def flagged_templates(
    rule: str,
    keys: Sequence[TemplateKey],
    *,
    main: Answers | None = None,
    second: Answers | None = None,
    severe: Mapping[TemplateKey, bool] | None = None,
    min_confidence: float | None = None,
) -> frozenset[TemplateKey]:
    """Templates flagged from their first line alone. `severe` is the severity of that line."""
    if rule not in RULES or rule == "same_model":
        raise ValueError(f"{rule!r} is not a rule on the first line")
    given = {"main": main, "second": second, "severity": severe}
    missing = sorted(name for name in RULES[rule] if given[name] is None)
    if missing:
        raise ValueError(f"rule {rule!r} needs {missing}")
    if rule == "own_confidence" and min_confidence is None:
        raise ValueError("rule 'own_confidence' needs min_confidence")

    def flag(key: TemplateKey) -> bool:
        asked = [source[key][0] for name, source in (("main", main), ("second", second))
                 if name in RULES[rule]]  # fmt: skip
        if any(j.format_error for j in asked):
            return True  # step 4: no answer never clears a template
        if "severity" in RULES[rule] and not severe[key]:
            return False
        if rule == "own_confidence" and asked[0].a < min_confidence:
            return False
        return _is_fault(asked) if asked else True

    return frozenset(key for key in keys if flag(key))


def window_flags(
    keys: Sequence[Sequence[TemplateKey | None]], flagged: Set[TemplateKey]
) -> np.ndarray:
    """1 iff the window holds at least one flagged new template."""
    return np.asarray([any(k in flagged for k in window) for window in keys], dtype=np.int8)


def same_model_flags(
    keys: Sequence[Sequence[TemplateKey | None]],
    line_pos: Sequence[Sequence[int]],
    asked_lines: Mapping[TemplateKey, Sequence[int]],
    main: Answers,
) -> np.ndarray:
    """The rule `same_model`: average the answers for the lines seen up to the window's end.

    A template can change state as more of its lines are seen, so the flag is per window.
    """
    flags = np.zeros(len(keys), dtype=np.int8)
    for i, (window, positions) in enumerate(zip(keys, line_pos, strict=True)):
        new = {k for k in window if k is not None}
        if not new:
            continue
        end = max(positions)
        for key in new:
            seen = [j for p, j in zip(asked_lines[key], main[key], strict=True) if p <= end]
            if _is_fault(seen):
                flags[i] = 1
                break
    return flags


def rule_flags(
    rule: str,
    keys: Sequence[Sequence[TemplateKey | None]],
    line_pos: Sequence[Sequence[int]],
    asked_lines: Mapping[TemplateKey, Sequence[int]],
    line_is_severe: np.ndarray | None,
    main: Answers,
    second: Answers | None,
    min_confidence: float,
) -> tuple[np.ndarray, frozenset[TemplateKey] | None]:
    """(window flags, flagged templates) of one rule; no template set for `same_model`."""
    if rule == "same_model":
        return same_model_flags(keys, line_pos, asked_lines, main), None
    severe = None
    if line_is_severe is not None:
        severe = {key: bool(line_is_severe[pos[0]]) for key, pos in asked_lines.items()}
    flagged = flagged_templates(
        rule,
        list(asked_lines),
        main=main,
        second=second,
        severe=severe,
        min_confidence=min_confidence,
    )
    return window_flags(keys, flagged), flagged
