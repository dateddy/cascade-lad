"""Interval plots: marks sit on their values, and what cannot be drawn is refused."""

import xml.etree.ElementTree as ET

import pytest

from cascadelad.evaluation.figures import (
    CELL,
    LABELS,
    LEFT,
    PANEL,
    TOP,
    ZERO,
    CostPoint,
    Mark,
    Panel,
    cost_grid,
    forest,
)

NS = "{http://www.w3.org/2000/svg}"
ROWS = {"a": "A & a", "b": "B"}
MARK = Mark(0.5, 0.25, 1.0)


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


def _grid(*points, ticks=(10, 1000)):
    costs = {"calls": {"label": "Calls", "ticks": ticks}}
    return ET.fromstring(cost_grid(points, {"f1": "F1"}, costs, ticks=[0, 0.5, 1]))


def _point(cost, shape="circle", mark=MARK, label="A"):
    return CostPoint(label, shape, {"calls": cost}, {"f1": mark})


def _centres(root):
    """Circles of the plot; the legend below it holds one more per label."""
    found = [(float(c.get("cx")), float(c.get("cy"))) for c in root.iter(f"{NS}circle")]
    return [c for c in found if c[1] < TOP + CELL]


def test_cost_grid_places_points_on_log_axis():
    low, mid, high = _centres(_grid(_point(10), _point(100), _point(1000)))
    assert mid[0] == pytest.approx((low[0] + high[0]) / 2, abs=0.1)
    assert low[0] == pytest.approx(LEFT + ZERO, abs=0.1)
    assert {y for _, y in (low, mid, high)} == {TOP + CELL / 2}
    bar = next(_grid(_point(10)).iter(f"{NS}path")).get("d")
    assert f"{TOP + CELL * 0.75:.1f}V{TOP:.1f}" in bar  # 0.25 to 1
    rings = _grid(_point(10, "ring", label="B"), _point(20, "ring", label="B"))
    assert not list(rings.iter(f"{NS}path"))  # no interval
    assert [t.text for t in rings.iter(f"{NS}text")].count("B") == 1


def test_cost_grid_puts_zero_cost_in_its_own_column():
    root = _grid(_point(0), _point(0), _point(10))
    first, second, paid = (x for x, _ in _centres(root))
    (border,) = [float(e.get("x1")) for e in root.iter(f"{NS}line") if e.get("stroke-dasharray")]
    assert LEFT < first < second < border < paid
    assert "0" in [t.text for t in root.iter(f"{NS}text")]


@pytest.mark.parametrize(
    ("point", "message"),
    [
        (_point(5), "outside the axis"),
        (_point(2000), "outside the axis"),
        (_point(-1), "outside the axis"),
        (_point(float("nan")), "outside the axis"),
        (_point(10, mark=Mark(0.5, 0.4, 1.2)), "not ordered inside"),
        (_point(10, mark=Mark(float("nan"), 0, 1)), "not ordered inside"),
        (_point(10, "star"), "unknown shape"),
    ],
)
def test_cost_grid_refuses_value_outside_axis(point, message):
    with pytest.raises(ValueError, match=message):
        _grid(_point(10), point)
