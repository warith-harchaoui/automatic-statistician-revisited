"""A lollipop chart: one labelled row per category, largest value on top.

What this module draws
    Each category on its own row, a thin stem from zero to its value, a dot
    at the value; the rows sorted from the largest value down, on a value
    axis with round ticks.

Origin
    Ported from sprezzature-figures' ``make_lollipop.py``, Copyright (c)
    2025-2026, Warith Harchaoui, BSD 3-Clause licence.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from autostat.figures._canvas import Canvas, Circle, Poly, Text, save
from autostat.figures._layout import heading
from autostat.figures._style import BG, BLUE, GRIDLINE, INK, SECONDARY, nice_ticks
from autostat.figures._text import shorten, text_width, tick_label

STEM = "#C7C7CC"
MARGIN = 40.0


def lollipop(
    out: Path | str,
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str = "",
    subtitle: str = "",
    x_label: str = "Score",
    width: int = 900,
    height: int | None = None,
) -> Path:
    """Draw one stem and dot per category, sorted from the largest value.

    Parameters
    ----------
    out : pathlib.Path or str
        Destination, ``.svg`` or ``.pdf``.
    labels : sequence of str
        Category names, one per row.
    values : sequence of float
        One value per category; negative values grow left of zero.
    title, subtitle : str, optional
        Figure text.
    x_label : str, optional
        Title of the value axis.
    width : int, optional
        Page width in pixels.
    height : int, optional
        Page height; defaults to 40 pixels a row plus the title and axis.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        When there is no row or the two sequences differ in length.
    """
    if not labels or len(labels) != len(values):
        raise ValueError("labels and values must be non-empty and of one length")
    rows = sorted(
        zip(labels, (float(v) for v in values), strict=True), key=lambda r: -r[1]
    )
    ticks = nice_ticks(min(0.0, rows[-1][1]), max(0.0, rows[0][1]))
    step = ticks[1] - ticks[0]
    height = height or 120 + 40 * len(rows)
    canvas = Canvas(
        width,
        height,
        title,
        f"Lollipop chart of {len(rows)} rows; {rows[0][0]} leads at {rows[0][1]:g}.",
    )
    top = heading(canvas, title, subtitle, x=MARGIN, baseline=46.0)
    # The label column takes at most two fifths of the page; longer labels
    # are cut.
    room = 0.4 * width - MARGIN - 14.0
    rows = [(shorten(str(name), room, 13), v) for name, v in rows]
    label_w = max(text_width(name, 13) for name, _ in rows)
    plot_x = max(110.0, MARGIN + label_w + 14.0)
    plot_y = top + 40.0
    plot_w = width - plot_x - MARGIN
    plot_h = max(height - plot_y - 52.0, 20.0 * len(rows))
    row_h = plot_h / len(rows)

    def px(v: float) -> float:
        """Pixel column of a value.

        Parameters
        ----------
        v : float
            The value.

        Returns
        -------
        float
            Column.
        """
        return plot_x + (v - ticks[0]) / (ticks[-1] - ticks[0]) * plot_w

    axis_y = plot_y + plot_h
    for t in ticks:
        canvas.add(
            Poly(((px(t), plot_y), (px(t), axis_y)), GRIDLINE),
            Text(
                px(t),
                axis_y + 20,
                tick_label(t, step),
                11,
                SECONDARY,
                "middle",
                mono=True,
            ),
        )
    canvas.add(Text(plot_x + plot_w / 2, axis_y + 42, x_label, 13, INK, "middle"))
    for i, (name, v) in enumerate(rows):
        cy = plot_y + (i + 0.5) * row_h
        canvas.add(
            Poly(((px(0.0), cy), (px(v), cy)), STEM, 1.5),
            Circle(px(v), cy, 7, BLUE, BG, 1.5),
            Text(plot_x - 12, cy + 4, str(name), 13, INK, "end"),
        )
    canvas.add(Poly(((plot_x, axis_y), (plot_x + plot_w, axis_y)), INK, 1.2))
    return save(canvas, out)
