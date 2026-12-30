"""A forest plot: one estimate and its interval per row, on a log axis.

What this module draws
    Three columns: the row label, the panel and the estimate written out
    with its interval. In the panel each row has a whisker for its interval
    and a square at its estimate, sized after its precision (a narrow
    interval draws a large square). A vertical rule marks the null value.
    Rows keep the order given. No pooled row is added: pooling the rows is
    the caller's decision, never the figure's.

Origin
    Ported from sprezzature-figures' ``make_forest.py``, Copyright (c)
    2025-2026, Warith Harchaoui, BSD 3-Clause licence.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from autostat.figures._canvas import Canvas, Poly, Rect, Text, save
from autostat.figures._layout import heading
from autostat.figures._style import BG, BLUE, INK, SECONDARY
from autostat.figures._text import shorten, text_width

MARGIN = 24.0
ROW_H = 34.0
GAP = 18.0
#: Half-side of the squares, in pixels: the most precise row, the least.
BOX_MAX, BOX_MIN = 15.0, 6.0
#: Candidate ticks of an automatic log axis.
GRID = (
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
)
#: The en dash between the two ends of an interval.
DASH = chr(0x2013)


def _auto_ticks(lo: float, hi: float, null: float) -> list[float]:
    """Up to six ticks of :data:`GRID` inside the axis, the null kept.

    Parameters
    ----------
    lo, hi : float
        The axis range.
    null : float
        The value always ticked.

    Returns
    -------
    list of float
        The ticks, increasing.
    """
    inside = [t for t in GRID if lo <= t <= hi]
    while len(inside) > 6:
        inside = [t for i, t in enumerate(inside) if i % 2 == 0 or t == null]
    return inside or [null]


def forest(
    out: Path | str,
    labels: Sequence[str],
    estimates: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
    *,
    colours: Sequence[str] | None = None,
    title: str = "",
    subtitle: str = "",
    axis_title: str = "Estimate (log scale)",
    row_label_header: str = "",
    estimate_header: str = "Estimate (95% CI)",
    ticks: Sequence[float] | None = None,
    null: float = 1.0,
    width: int = 720,
) -> Path:
    """Draw one row per estimate: whisker, square and the numbers.

    Parameters
    ----------
    out : pathlib.Path or str
        Destination, ``.svg`` or ``.pdf``.
    labels : sequence of str
        Row labels, drawn top to bottom in this order.
    estimates, lows, highs : sequence of float
        Each row's estimate and interval, all positive (log axis).
    colours : sequence of str, optional
        Fill of each row's square; blue by default.
    title, subtitle : str, optional
        Figure text.
    axis_title : str, optional
        Title under the log axis.
    row_label_header, estimate_header : str, optional
        Headers of the label column and of the numbers column.
    ticks : sequence of float, optional
        Axis ticks; by default up to six round values, the null among them.
    null : float, optional
        Where the vertical rule of no effect stands.
    width : int, optional
        Page width in pixels; the height follows the number of rows.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        When the sequences are empty, differ in length, or hold a value
        that is not positive.
    """
    rows = list(zip(labels, estimates, lows, highs, strict=True))
    if not rows:
        raise ValueError("a forest plot needs at least one row")
    if any(min(e, lo, hi) <= 0 for _, e, lo, hi in rows) or null <= 0:
        raise ValueError("a log axis needs positive estimates and intervals")
    fills = list(colours) if colours is not None else [BLUE] * len(rows)
    numbers = [f"{e:.2f} ({lo:.2f}{DASH}{hi:.2f})" for _, e, lo, hi in rows]
    x_min = min([lo for _, _, lo, _ in rows] + [null, *(ticks or [])]) / 1.15
    x_max = max([hi for _, _, _, hi in rows] + [null, *(ticks or [])]) * 1.15
    shown = list(ticks) if ticks is not None else _auto_ticks(x_min, x_max, null)

    # The label column takes at most a third of the page; longer labels are cut.
    room = width / 3.0
    names = [shorten(str(r[0]), room - 8, 13) for r in rows]
    label_w = max([168.0] + [text_width(n, 13) + 8 for n in names])
    est_w = max([150.0] + [text_width(n, 12, mono=True) + 8 for n in numbers])
    panel_x = MARGIN + label_w + GAP
    est_x = width - MARGIN - est_w
    panel_w = est_x - GAP - panel_x
    probe = Canvas(width, 0)
    header_y = (
        heading(
            probe,
            title,
            subtitle,
            x=MARGIN,
            baseline=36.0,
            title_size=18.0,
            subtitle_size=12.5,
        )
        + 34.0
    )
    first_row_y = header_y + 24.0
    axis_bottom = first_row_y + len(rows) * ROW_H + 6.0
    axis_y = axis_bottom + 8.0
    canvas = Canvas(
        width,
        axis_y + 60.0,
        title,
        f"Forest plot of {len(rows)} rows on a log axis, null rule at {null:g}.",
        list(probe.marks),
    )
    lmin, lmax = math.log(x_min), math.log(x_max)

    def sx(v: float) -> float:
        """Pixel column of a value on the log axis.

        Parameters
        ----------
        v : float
            A positive value.

        Returns
        -------
        float
            Column.
        """
        return panel_x + (math.log(v) - lmin) / (lmax - lmin) * panel_w

    canvas.add(
        Text(MARGIN, header_y, row_label_header, 11.5, SECONDARY, bold=True),
        Text(est_x, header_y, estimate_header, 11.5, SECONDARY, bold=True),
        Poly(((sx(null), header_y + 6), (sx(null), axis_bottom)), SECONDARY, 1.4),
    )
    widths = [math.log(hi) - math.log(lo) for _, _, lo, hi in rows]
    weights = [1.0 / (w**2 + 0.05) for w in widths]
    heaviest = max(weights)
    for i, ((_, e, lo, hi), name, fill, weight, number) in enumerate(
        zip(rows, names, fills, weights, numbers, strict=True)
    ):
        cy = first_row_y + (i + 0.5) * ROW_H
        half = max(BOX_MIN, BOX_MAX * math.sqrt(weight / heaviest))
        canvas.add(
            Text(MARGIN, cy + 4, name, 13, INK),
            Poly(((sx(lo), cy), (sx(hi), cy)), SECONDARY, 1.6),
            Poly(((sx(lo), cy - 4), (sx(lo), cy + 4)), SECONDARY, 1.6),
            Poly(((sx(hi), cy - 4), (sx(hi), cy + 4)), SECONDARY, 1.6),
            Rect(
                sx(e) - half,
                cy - half,
                2 * half,
                2 * half,
                fill,
                stroke=BG,
                stroke_width=1.5,
            ),
            Text(est_x, cy + 4, number, 12, INK, mono=True),
        )
    canvas.add(Poly(((sx(x_min), axis_y), (sx(x_max), axis_y)), INK, 1))
    for t in shown:
        canvas.add(
            Poly(((sx(t), axis_y), (sx(t), axis_y + 5)), INK, 1),
            Text(sx(t), axis_y + 19, f"{t:g}", 11, INK, "middle", mono=True),
        )
    centre = (sx(x_min) + sx(x_max)) / 2
    canvas.add(Text(centre, axis_y + 38, axis_title, 12, INK, "middle"))
    return save(canvas, out)
