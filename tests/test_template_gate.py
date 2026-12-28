import inspect

import numpy as np
import pytest

from cascadelad.methods import template_gate
from cascadelad.methods.template_gate import RULES, flagged_templates, rule_flags, window_flags
from cascadelad.verifiers.template_judge import FORMAT_ERROR, Judgement, first_lines

FAULT, WEAK, HANDLED = Judgement(0.9, 0.1, 0.0), Judgement(0.5, 0.3, 0.2), Judgement(0.1, 0.8, 0.1)
K1, K2, K3, K4 = ("E1", None), ("E2", None), ("E3", None), ("E4", "wide <*>")
KEYS = [K1, K2, K3, K4]
MAIN = {K1: [FAULT], K2: [WEAK], K3: [HANDLED], K4: [FAULT]}
SECOND = {K1: [FAULT], K2: [HANDLED], K3: [FAULT], K4: [HANDLED]}
SEVERE = {K1: True, K2: True, K3: True, K4: False}


def flagged(rule, main=MAIN, second=SECOND, severe=SEVERE):
    return flagged_templates(
        rule, KEYS, main=main, second=second, severe=severe, min_confidence=0.7
    )


@pytest.mark.parametrize(
    "rule, expected",
    [
        ("routing", {K1, K2, K3, K4}),
        ("severity", {K1, K2, K3}),
        ("none", {K1, K2, K4}),
        ("own_confidence", {K1, K4}),
        # averages of a, b: K2 (.3, .55), K3 (.5, .45), K4 (.5, .45)
        ("two_models", {K1, K3, K4}),
        ("llm_severity", {K1, K2}),
        ("two_models_severity", {K1, K3}),
    ],
)
def test_each_rule(rule, expected):
    assert flagged(rule) == expected


def test_tie_goes_to_a():
    tie = {k: [Judgement(0.4, 0.4, 0.2)] for k in KEYS}
    assert flagged("none", main=tie) == set(KEYS)


@pytest.mark.parametrize("rule", sorted(r for r in RULES if "main" in RULES[r]))
def test_format_error_is_flagged(rule):
    main = {**MAIN, K3: [FORMAT_ERROR]}
    severe = {**SEVERE, K3: False}
    if rule == "same_model":
        got, _ = rule_flags(rule, [[K3]], [[0]], {K3: [0]}, None, main, None, 0.7)
        assert got.tolist() == [1]
    else:
        assert K3 in flagged(rule, main=main, severe=severe)


@pytest.mark.parametrize("rule", ["llm_severity", "severity", "two_models"])
def test_missing_source_raises(rule):
    with pytest.raises(ValueError, match="needs"):
        flagged_templates(rule, KEYS, main=MAIN)


def test_window_flag_needs_one_flagged_template():
    keys = [[None, None], [None, K2], [K2, K1], []]
    assert window_flags(keys, {K1}).tolist() == [0, 0, 1, 0]
    assert window_flags(keys, set()).tolist() == [0, 0, 0, 0]


def test_same_model_is_causal():
    # First line looks like a fault, the two later ones do not.
    answers = {K1: [FAULT, HANDLED, HANDLED]}
    keys = [[K1, None], [K1, None], [None, None], [K1, K1]]
    pos = [[0, 1], [2, 3], [4, 5], [6, 7]]
    got, templates = rule_flags("same_model", keys, pos, {K1: [0, 6, 7]}, None, answers, None, 0.7)
    assert got.tolist() == [1, 1, 0, 0]  # window 1 must not know about lines 6 and 7
    assert templates is None


def test_truncated_log_gives_same_flags():
    rng = np.random.default_rng(0)
    n, size = 60, 4
    pool = [None, *KEYS]
    keys = [[pool[j] for j in rng.integers(0, 5, size)] for _ in range(n)]
    pos = [list(range(i * size, (i + 1) * size)) for i in range(n)]
    content = [f"line {i}" for i in range(n * size)]
    severe = rng.random(n * size) < 0.5
    draw = {p: Judgement(*rng.dirichlet((1, 1, 1))) for p in range(n * size)}
    draw2 = {p: Judgement(*rng.dirichlet((1, 1, 1))) for p in range(n * size)}

    def run(rule, m):
        lines = first_lines(keys[:m], pos[:m], content, 3)
        main = {k: [draw[p] for p in ps] for k, ps in lines.items()}
        second = {k: [draw2[p] for p in ps] for k, ps in lines.items()}
        return rule_flags(rule, keys[:m], pos[:m], lines, severe[: m * size], main, second, 0.7)[0]

    for rule in RULES:
        full = run(rule, n)
        for m in (1, 2, 5, 20, 59):
            assert run(rule, m).tolist() == full[:m].tolist(), rule


def test_no_rule_takes_labels():
    for name, fn in inspect.getmembers(template_gate, inspect.isfunction):
        for param in inspect.signature(fn).parameters:
            assert "label" not in param and "y_true" not in param, f"{name}({param})"
