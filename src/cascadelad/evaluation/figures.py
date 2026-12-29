"""Interval plots as standalone SVG, written without a plotting library."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

# px at 96 dpi; three panels are 7.2 in wide, a full page width, so the text prints at 8 to 9 pt
FONT, SMALL = 12, 11
LABELS, PANEL, GAP, RIGHT = 171, 147, 30, 16
ROW, TOP, BOTTOM = 22, 30, 44
INK, GREY, GRID, MAIN = "#222222", "#5f6368", "#e3e5e8", "#0b5cad"


@dataclass(frozen=True)
class Mark:
    """A point with its interval."""

    point: float
    low: float
    high: float


@dataclass(frozen=True)
class Panel:
    title: str
    marks: Mapping[str, Mark | str]  # a text says why the row has no mark; it is never a zero
    main: str | None = None  # drawn as a blue diamond


def _text(x: float, y: float, text: str, anchor: str = "start", size=FONT, fill=INK) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
        f'fill="{fill}">{escape(text)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float, dash="") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}"{extra}/>'
    )


def _check(panels: Sequence[Panel], rows: Mapping[str, str], lo: float, hi: float) -> None:
    for panel in panels:
        if set(panel.marks) != set(rows):
            raise ValueError(f"{panel.title}: rows differ: {sorted(set(panel.marks) ^ set(rows))}")
        if panel.main is not None and not isinstance(panel.marks.get(panel.main), Mark):
            raise ValueError(f"{panel.title}: main row {panel.main} has no mark")
        for name, m in panel.marks.items():
            if isinstance(m, Mark) and not lo <= m.low <= m.point <= m.high <= hi:
                raise ValueError(f"{panel.title}, {name}: {m} is not ordered inside [{lo}, {hi}]")


def forest(
    panels: Sequence[Panel],
    rows: Mapping[str, str],
    *,
    xlabel: str,
    ticks: Sequence[float],
    zero: bool = False,
) -> str:
    """One panel per period, one line per row, point and interval on a shared axis.

    `rows` maps a row name to its label, top to bottom. `zero` marks the line of no difference.
    A value outside the ticks raises: a clipped interval would look shorter than it is.
    """
    if not panels or not rows or len(ticks) < 2:
        raise ValueError("need at least one panel, one row and two ticks")
    lo, hi = min(ticks), max(ticks)
    _check(panels, rows, lo, hi)
    bottom = TOP + ROW * len(rows)
    height = bottom + BOTTOM
    width = LABELS + len(panels) * (PANEL + GAP) - GAP + RIGHT
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    centre = {name: TOP + ROW * (i + 0.5) for i, name in enumerate(rows)}
    out += [_text(LABELS - 12, centre[k] + 4, label, "end") for k, label in rows.items()]
    for p, panel in enumerate(panels):
        left = LABELS + p * (PANEL + GAP)

        def x(value: float, left: float = left) -> float:
            return left + (value - lo) / (hi - lo) * PANEL

        out.append(_text(left, TOP - 12, panel.title))
        for t in ticks:
            style = (GREY, 1, "4 3") if zero and t == 0 else (GRID, 1)
            out.append(_line(x(t), TOP, x(t), bottom, *style))
            out.append(_text(x(t), bottom + 15, f"{t:g}".replace("-", "−"), "middle", SMALL, GREY))
        for name, y in centre.items():
            m = panel.marks[name]
            if isinstance(m, str):
                blank = f'width="{PANEL + 2}" height="{ROW}" fill="#ffffff"'  # no grid under text
                out.append(f'<rect x="{left - 1}" y="{y - ROW / 2}" {blank}/>')
                out.append(_text(left + 4, y + 4, m, size=SMALL, fill=GREY))
                continue
            main = name == panel.main
            colour, a, b = MAIN if main else INK, x(m.low), x(m.high)
            # end caps are taller than the point, so a short interval still shows
            shape = f"M{a:.1f} {y - 6}V{y + 6}M{a:.1f} {y}H{b:.1f}M{b:.1f} {y - 6}V{y + 6}"
            out.append(f'<path d="{shape}" stroke="{colour}" stroke-width="1.2" fill="none"/>')
            cx = x(m.point)
            if main:
                corners = f"{cx - 5:.1f},{y} {cx:.1f},{y - 5} {cx + 5:.1f},{y} {cx:.1f},{y + 5}"
                out.append(f'<polygon points="{corners}" fill="{colour}"/>')
            else:
                out.append(f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="2.8" fill="{colour}"/>')
    out.append(_text((LABELS + width - RIGHT) / 2, bottom + 35, xlabel, "middle"))
    return "\n".join([*out, "</svg>"]) + "\n"
