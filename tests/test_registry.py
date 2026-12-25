"""Template registry, spec 3.5 step 7 (criterion S9-1)."""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from dataclasses import replace

import pytest

from cascadelad.verifiers import registry
from cascadelad.verifiers.registry import RegistryPolicy, State, TemplateRegistry

POLICY = RegistryPolicy(k=3, a=3, u=3, cited_only=True)
E1 = ("E1", None)
E2 = ("E2", None)


def _verify(
    reg: TemplateRegistry,
    window: str,
    verdict: str | None,
    keys: Iterable = (E1,),
    cited: Iterable = (),
    digest: bytes | None = None,
) -> str | None:
    """Observe a window and apply its verdict; the digest defaults to one per window."""
    keys = list(keys)
    reg.observe(keys, window)
    return reg.update(
        keys, window.encode() if digest is None else digest, verdict, frozenset(cited), window
    )


def _counters(reg: TemplateRegistry, key: tuple = E1) -> tuple[int, int, int]:
    row = reg.rows[key]
    return row.normal, row.anomalous, row.uncertain


def test_s9_1_k_normal_on_distinct_windows_allows() -> None:
    reg = TemplateRegistry(POLICY)
    assert reg.rows == {}
    assert reg.state(E1) is State.NEW
    for window in ("w1", "w2"):
        assert _verify(reg, window, "normal") is None
        assert reg.state(E1) is State.PENDING
        assert reg.rows[E1].settled_at is None
    _verify(reg, "w3", "normal")
    row = reg.rows[E1]
    assert row.state is State.ALLOWED
    assert (row.first_seen, row.last_seen, row.settled_at) == ("w1", "w3", "w3")
    assert reg.open_keys([E1]) == frozenset()


def test_s9_1_a_cited_anomalous_on_distinct_windows_flags() -> None:
    reg = TemplateRegistry(POLICY)
    for window in ("w1", "w2"):
        _verify(reg, window, "anomalous", cited=[E1])
        assert reg.state(E1) is State.PENDING
    _verify(reg, "w3", "anomalous", cited=[E1])
    assert reg.state(E1) is State.FLAGGED
    assert reg.rows[E1].settled_at == "w3"
    assert _counters(reg) == (0, 3, 0)


def test_s9_1_u_uncertain_on_distinct_windows_escalates() -> None:
    reg = TemplateRegistry(POLICY)
    for window in ("w1", "w2"):
        _verify(reg, window, "uncertain")
        assert reg.state(E1) is State.PENDING
    _verify(reg, "w3", "uncertain")
    assert reg.state(E1) is State.ESCALATED
    assert reg.rows[E1].settled_at == "w3"
    assert _counters(reg) == (0, 0, 3)


def test_s9_1_same_window_counts_once_for_each_counter() -> None:
    for verdict in ("normal", "anomalous", "uncertain"):
        reg = TemplateRegistry(POLICY)
        _verify(reg, "w1", verdict, cited=[E1], digest=b"d")
        for window in ("w2", "w3"):
            assert _verify(reg, window, verdict, cited=[E1], digest=b"d") == "already_counted"
        assert sum(_counters(reg)) == 1
        assert reg.state(E1) is State.PENDING
    # One `counted` set per template, shared by the three counters.
    reg = TemplateRegistry(POLICY)
    _verify(reg, "w1", "normal", digest=b"d")
    assert _verify(reg, "w2", "anomalous", cited=[E1], digest=b"d") == "already_counted"
    assert _verify(reg, "w3", "uncertain", digest=b"d") == "already_counted"
    assert _counters(reg) == (1, 0, 0)
    assert reg.rows[E1].counted == {b"d"}


def test_s9_1_uncited_anomalous_leaves_template_unchanged() -> None:
    reg = TemplateRegistry(POLICY)
    assert _verify(reg, "w1", "anomalous", cited=[E2], digest=b"d") == "no_cited_open_template"
    assert reg.state(E1) is State.NEW
    assert _counters(reg) == (0, 0, 0)
    assert reg.rows[E1].counted == set()
    # The uncited verdict did not use up the window for this template.
    assert _verify(reg, "w2", "normal", digest=b"d") is None
    assert _counters(reg) == (1, 0, 0)


def test_s9_1_first_counter_at_limit_settles() -> None:
    reg = TemplateRegistry(POLICY)
    _verify(reg, "w1", "anomalous", cited=[E1])
    _verify(reg, "w2", "anomalous", cited=[E1])
    for window in ("w3", "w4", "w5"):
        _verify(reg, window, "normal")
    assert reg.state(E1) is State.ALLOWED
    assert reg.rows[E1].settled_at == "w5"
    _verify(reg, "w6", "anomalous", cited=[E1], keys=[E1, E2])
    assert reg.state(E1) is State.ALLOWED
    assert _counters(reg) == (3, 2, 0)
    # A lower limit on one counter settles on that counter first.
    reg = TemplateRegistry(replace(POLICY, a=1))
    _verify(reg, "w1", "normal")
    _verify(reg, "w2", "anomalous", cited=[E1])
    assert reg.state(E1) is State.FLAGGED


def test_s9_1_uncertain_counts_toward_neither_k_nor_a() -> None:
    reg = TemplateRegistry(POLICY)
    for window, verdict in enumerate(
        ("normal", "normal", "anomalous", "anomalous", "uncertain", "uncertain")
    ):
        _verify(reg, f"w{window}", verdict, cited=[E1])
    assert reg.state(E1) is State.PENDING
    assert _counters(reg) == (2, 2, 2)


def test_s9_1_format_error_changes_nothing() -> None:
    reg = TemplateRegistry(POLICY)
    assert _verify(reg, "w1", None, cited=[E1], digest=b"d") == "format_error"
    assert reg.state(E1) is State.NEW
    assert _counters(reg) == (0, 0, 0)
    assert reg.rows[E1].counted == set()
    _verify(reg, "w2", "normal")
    assert _verify(reg, "w3", None) == "format_error"
    assert reg.state(E1) is State.PENDING
    assert _counters(reg) == (1, 0, 0)


def test_s9_1_settled_template_never_changes() -> None:
    for first, settled in (
        ("normal", State.ALLOWED),
        ("anomalous", State.FLAGGED),
        ("uncertain", State.ESCALATED),
    ):
        reg = TemplateRegistry(RegistryPolicy(k=1, a=1, u=1, cited_only=False))
        _verify(reg, "w1", first)
        assert reg.state(E1) is settled
        before = replace(reg.rows[E1], counted=set(reg.rows[E1].counted))
        for window, verdict in (("w2", "normal"), ("w3", "anomalous"), ("w4", "uncertain")):
            _verify(reg, window, verdict, keys=[E1, (f"new-{window}", None)], cited=[E1])
        # observe() still moves last_seen; nothing else moves.
        assert reg.rows[E1] == replace(before, last_seen="w4")


def test_s9_1_many_templates_only_cited_ones_updated() -> None:
    keys = [(f"E{i}", None) for i in range(45)]
    cited = [keys[3], keys[40]]
    reg = TemplateRegistry(POLICY)
    reg.observe(keys, "w1")
    reg.count_call(keys)
    assert reg.update(keys, b"d", "anomalous", frozenset(cited), "w1") is None
    assert len(reg.rows) == 45
    for key in keys:
        row = reg.rows[key]
        assert row.n_verified == 1
        if key in cited:
            assert (row.state, row.anomalous, row.counted) == (State.PENDING, 1, {b"d"})
        else:
            assert (row.state, row.anomalous, row.counted) == (State.NEW, 0, set())


def test_s9_1_all_open_policy_updates_uncited() -> None:
    reg = TemplateRegistry(replace(POLICY, cited_only=False))
    assert _verify(reg, "w1", "anomalous", keys=[E1, E2], cited=[E1]) is None
    assert _verify(reg, "w2", "anomalous", keys=[E1, E2]) is None
    for key in (E1, E2):
        assert _counters(reg, key) == (0, 2, 0)
        assert reg.state(key) is State.PENDING


def test_s9_1_widened_and_new_id_are_separate_rows() -> None:
    new_id, widened = ("E1", None), ("E1", "failed: <*>")
    reg = TemplateRegistry(replace(POLICY, k=1))
    reg.observe([new_id, widened], "w1")
    assert len(reg.rows) == 2
    reg.update([new_id], b"d", "normal", frozenset(), "w1")
    assert reg.state(new_id) is State.ALLOWED
    assert reg.state(widened) is State.NEW
    assert reg.open_keys([new_id, widened]) == {widened}


def test_s9_1_update_returns_reason_when_no_counter_rises() -> None:
    reg = TemplateRegistry(POLICY)
    assert _verify(reg, "w1", "normal", digest=b"d") is None
    assert _verify(reg, "w2", "normal", digest=b"d") == "already_counted"
    assert _verify(reg, "w3", "anomalous") == "no_cited_open_template"
    assert _verify(reg, "w4", None, digest=b"d") == "format_error"
    # One rising counter is enough for None.
    assert _verify(reg, "w5", "normal", keys=[E1, E2], digest=b"d") is None
    with pytest.raises(ValueError, match="verdict"):
        _verify(reg, "w6", "benign")
    with pytest.raises(KeyError, match="never observed"):
        reg.update([("E9", None)], b"x", "normal", frozenset(), "w7")
    with pytest.raises(KeyError, match="never observed"):
        reg.count_call([("E9", None)])
    assert ("E9", None) not in reg.rows

    settled = TemplateRegistry(replace(POLICY, k=1))
    _verify(settled, "w1", "normal")
    for keys in ([E1], []):
        with pytest.raises(ValueError, match="open"):
            settled.update(keys, b"x", "normal", frozenset(), "w2")

    for limit in ("k", "a", "u"):
        with pytest.raises(ValueError, match=limit):
            replace(POLICY, **{limit: 0})


def test_s9_1_no_label_argument() -> None:
    functions = []
    for name, obj in vars(registry).items():
        if name.startswith("_") or getattr(obj, "__module__", None) != registry.__name__:
            continue
        if inspect.isfunction(obj):
            functions.append(obj)
        elif inspect.isclass(obj):
            functions += [
                member
                for member_name, member in vars(obj).items()
                if inspect.isfunction(member)
                and (member_name == "__init__" or not member_name.startswith("_"))
            ]
    assert TemplateRegistry.update in functions
    for function in functions:
        for parameter in inspect.signature(function).parameters:
            assert "label" not in parameter.lower(), f"{function.__qualname__}({parameter})"
