"""A curve that falls, its lowest point ruled, the span after it shaded.

What this module draws
    One series over its steps (epochs, search levels). A vertical rule and a
    dot mark its earliest lowest value, with a label. Every step after it is
    shaded: the span a stopping rule would have saved.

Origin
    Ported from sprezzature-figures' ``make_loss-curve.py``, Copyright (c)
    2025-2026, Warith Harchaoui, BSD 3-Clause licence.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

from autostat.figures._canvas import Canvas, Circle, Poly, Rect, Text, save
from autostat.figures._layout import heading
from autostat.figures._style import (
    BG,
    BLUE,
    GRIDLINE,
    INK,
    SECONDARY,
    nice_ticks,
    readable,
)
from autostat.figures._text import tick_label

#: Left edge of the plot and of the title, in pixels.
PLOT_X = 82.0
#: Room right of the plot, for the series name at the end of its line.
RIGHT_MARGIN = 118.0


def _best(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """The step and value of the lowest point, the earliest winning a tie.

    Parameters
    ----------
    points : sequence of tuple of float
        ``(step, value)`` pairs, sorted by step.

    Returns
    -------
    tuple of float
        The step and its value.
    """
    best = points[0]
    for point in points[1:]:
        if point[1] < best[1]:
            best = point
    return best


def _capital(text: str) -> str:
    """The text with its first letter in capitals.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    str
        The same text, first character upper-cased.
    """
    return text[:1].upper() + text[1:]


def loss_curve(
    out: Path | str,
    steps: Sequence[float],
    values: Sequence[float],
    *,
    name: str = "Loss",
    title: str = "",
    subtitle: str = "",
    x_label: str = "Epoch",
    y_label: str = "Loss",
    best_label: str | None = None,
    wasted_label: str | None = None,
    width: int = 900,
    height: int = 420,
) -> Path:
    """Draw one series, its lowest point marked and the steps after it shaded.

    Parameters
    ----------
    out : pathlib.Path or str
        Destination, ``.svg`` or ``.pdf``.
    steps, values : sequence of float
        The series, one value per step.
    name : str, optional
        The series name, written at the end of its line.
    title, subtitle : str, optional
        Figure text.
    x_label, y_label : str, optional
        Axis titles.
    best_label : str, optional
        Label of the lowest point; defaults to its step and value.
    wasted_label : str, optional
        Second line of that label; defaults to the count of steps after it.
    width, height : int, optional
        Page size in pixels.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        When the series is empty or its two sequences differ in length.
    """
    if not steps or len(steps) != len(values):
        raise ValueError("steps and values must be non-empty and of one length")
    points = sorted((float(s), float(v)) for s, v in zip(steps, values, strict=True))
    best_step, best_value = _best(points)
    wasted = sum(1 for s, _ in points if s > best_step)
    lo, hi = min(v for _, v in points), max(v for _, v in points)
    span = (hi - lo) or max(abs(hi), 1.0)
    floor = lo - span * 0.08
    ticks = nice_ticks(max(floor, 0.0) if lo >= 0 else floor, hi + span * 0.06)
    y_lo, y_hi = ticks[0], ticks[-1]
    y_step = ticks[1] - ticks[0]

    canvas = Canvas(
        width,
        height,
        title,
        f"{name} over {len(points)} steps; lowest {best_value:g} at step "
        f"{best_step:g}, {wasted} step(s) after it.",
    )
    bottom = heading(
        canvas,
        title,
        subtitle,
        x=PLOT_X,
        baseline=46.0,
        max_width=width - PLOT_X - 40.0,
    )
    plot_y = bottom + 54.0
    plot_w = width - PLOT_X - RIGHT_MARGIN
    plot_h = height - plot_y - 76.0
    first, last = points[0][0], points[-1][0]

    def px(step: float) -> float:
        """Pixel column of a step.

        Parameters
        ----------
        step : float
            The step.

        Returns
        -------
        float
            Column.
        """
        return PLOT_X + (step - first) / ((last - first) or 1.0) * plot_w

    def py(value: float) -> float:
        """Pixel row of a value.

        Parameters
        ----------
        value : float
            The value.

        Returns
        -------
        float
            Row.
        """
        return plot_y + plot_h - (value - y_lo) / ((y_hi - y_lo) or 1.0) * plot_h

    canvas.add(Text(PLOT_X, plot_y - 14, y_label, 12, SECONDARY))
    if wasted:
        bx = px(best_step)
        canvas.add(Rect(bx, plot_y, PLOT_X + plot_w - bx, plot_h, GRIDLINE, 0.5))
    for t in ticks:
        canvas.add(
            Poly(((PLOT_X, py(t)), (PLOT_X + plot_w, py(t))), GRIDLINE),
            Text(
                PLOT_X - 10,
                py(t) + 4,
                tick_label(t, y_step),
                11,
                SECONDARY,
                "end",
                mono=True,
            ),
        )
    every = max(1, len(points) // 6)
    step_gap = min((b[0] - a[0] for a, b in pairwise(points)), default=1.0)
    for s, _ in points[::every]:
        label = tick_label(s, step_gap or 1.0)
        canvas.add(
            Text(px(s), plot_y + plot_h + 22, label, 11, SECONDARY, "middle", mono=True)
        )
    canvas.add(Text(PLOT_X + plot_w / 2, height - 22, x_label, 12, SECONDARY, "middle"))

    line = tuple((px(s), py(v)) for s, v in points)
    if len(line) > 1:
        canvas.add(Poly(line, BLUE, 2.2))
    end_s, end_v = points[-1]
    canvas.add(Text(px(end_s) + 10, py(end_v) + 4, name, 12, readable(BLUE), bold=True))

    bx = px(best_step)
    canvas.add(
        Poly(((bx, plot_y), (bx, plot_y + plot_h)), INK, 1),
        Circle(bx, py(best_value), 4.6, BLUE, BG, 2),
    )
    texts = [
        Text(
            bx + 8,
            plot_y + 18,
            _capital(best_label or f"Lowest at {best_step:g}: {best_value:g}"),
            13,
            INK,
            bold=True,
        ),
        Text(
            bx + 8,
            plot_y + 36,
            _capital(
                wasted_label
                if wasted_label is not None
                else f"{wasted} step(s) after it"
            ),
            12,
            SECONDARY,
        ),
    ]
    if max(t.left + t.width for t in texts) > width - 8:
        texts = [
            Text(bx - 8, t.y, t.text, t.size, t.fill, "end", t.bold) for t in texts
        ]
    canvas.add(
        *(
            Text(t.x, t.y, t.text, t.size, t.fill, t.anchor, t.bold, halo=True)
            for t in texts
            if t.text
        )
    )
    return save(canvas, out)
