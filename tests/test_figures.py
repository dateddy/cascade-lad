"""Interval plots: marks sit on their values, and what cannot be drawn is refused."""

import xml.etree.ElementTree as ET

import pytest

from cascadelad.evaluation.figures import LABELS, PANEL, Mark, Panel, forest

NS = "{http://www.w3.org/2000/svg}"
ROWS = {"a": "A & a", "b": "B"}


def _draw(a, b, **panel):
    svg = forest([Panel("P <1>", {"a": a, "b": b}, **panel)], ROWS, xlabel="x", ticks=[0, 1])
    return ET.fromstring(svg)


def test_marks_sit_on_the_values():
    root = _draw(Mark(0.5, 0.25, 1.0), Mark(0.0, 0.0, 0.0), main="b")
    assert [float(c.get("cx")) for c in root.iter(f"{NS}circle")] == [LABELS + PANEL / 2]
    first = next(root.iter(f"{NS}path")).get("d")
    assert first.startswith(f"M{LABELS + PANEL / 4:.1f} ")
    assert f"H{LABELS + PANEL:.1f}M" in first
    (diamond,) = root.iter(f"{NS}polygon")
    assert diamond.get("points").split()[1].startswith(f"{LABELS:.1f},")
    assert {"P <1>", "A & a"} <= {t.text for t in root.iter(f"{NS}text")}


def test_absent_row_is_written_not_drawn():
    root = _draw(Mark(0.5, 0.4, 0.6), "not run")
    assert len(list(root.iter(f"{NS}circle"))) == 1
    assert "not run" in [t.text for t in root.iter(f"{NS}text")]


@pytest.mark.parametrize(
    "mark", [Mark(0.5, 0.4, 1.2), Mark(0.3, 0.4, 0.5), Mark(float("nan"), 0, 1)]
)
def test_refuses_what_it_cannot_draw(mark):
    with pytest.raises(ValueError, match="not ordered inside"):
        _draw(mark, "not run")
    with pytest.raises(ValueError, match="rows differ"):
        forest([Panel("p", {"a": Mark(0, 0, 0)})], ROWS, xlabel="x", ticks=[0, 1])
    with pytest.raises(ValueError, match="has no mark"):
        _draw(Mark(0, 0, 0), "not run", main="b")
