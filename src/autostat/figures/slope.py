"""A slope chart: each item's value at two or more periods, joined.

What this module draws
    One vertical rule per period, headed by its name; one line per item
    through its values; the item's name and value written at each end,
    spread so that no two labels touch. Items named in ``highlight`` take a
    hue of their own and a thicker line; the others go quiet grey.

Origin
    Ported from sprezzature-figures' ``make_slope.py``, Copyright (c)
    2025-2026, Warith Harchaoui, BSD 3-Clause licence.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from autostat.figures._canvas import Canvas, Circle, Poly, Text, save
from autostat.figures._layout import heading
from autostat.figures._style import (
    BG,
    GRIDLINE,
    INK,
    PALETTE,
    SECONDARY,
    readable,
    tint,
)
from autostat.figures._text import shorten, text_width

LABEL_SIZE = 12.0
QUIET = tint(PALETTE["Gray"], 0.35)


def _decimals(values: Sequence[float]) -> int:
    """How many decimals the end labels need to tell these values apart.

    Parameters
    ----------
    values : sequence of float
        Every value drawn.

    Returns
    -------
    int
        None for whole numbers, else one significant digit below their span.
    """
    if all(float(v).is_integer() for v in values):
        return 0
    span = (max(values) - min(values)) or max(abs(v) for v in values) or 1.0
    return max(0, min(3, 1 - math.floor(math.log10(span))))


def spread(targets: Sequence[float], gap: float, lo: float, hi: float) -> list[float]:
    """Move label centres apart by at least ``gap``, each near its target.

    Labels sorted by target are grouped: a group that would overlap the next
    absorbs it and centres on the mean of its targets. The stack is then
    kept inside ``[lo, hi]``.

    Parameters
    ----------
    targets : sequence of float
        Where each label would sit alone.
    gap : float
        Least distance between two labels.
    lo, hi : float
        Bounds of the stack.

    Returns
    -------
    list of float
        One position per target, in the targets' order.
    """
    order = sorted(range(len(targets)), key=lambda i: targets[i])
    groups: list[tuple[float, list[int]]] = []
    for i in order:
        groups.append((targets[i], [i]))
        while (
            len(groups) > 1 and groups[-2][0] + len(groups[-2][1]) * gap > groups[-1][0]
        ):
            members = groups[-2][1] + groups[-1][1]
            mean = sum(targets[m] for m in members) / len(members)
            groups[-2:] = [(mean - (len(members) - 1) * gap / 2.0, members)]
    placed = [0.0] * len(targets)
    for first, members in groups:
        for k, m in enumerate(members):
            placed[m] = first + k * gap
    for k, m in enumerate(order):
        placed[m] = max(placed[m], lo if k == 0 else placed[order[k - 1]] + gap)
    for k in range(len(order) - 1, -1, -1):
        ceiling = hi if k == len(order) - 1 else placed[order[k + 1]] - gap
        placed[order[k]] = min(placed[order[k]], ceiling)
    return placed


def slope(
    out: Path | str,
    rows: Sequence[Mapping[str, object]],
    *,
    highlight: Mapping[str, str] | None = None,
    title: str = "",
    subtitle: str = "",
    width: int = 480,
    height: int = 520,
) -> Path:
    """Draw one line per item across the periods, labelled at both ends.

    Parameters
    ----------
    out : pathlib.Path or str
        Destination, ``.svg`` or ``.pdf``.
    rows : sequence of mapping
        One row per item and period, with keys ``item``, ``period`` and
        ``v``; periods keep the order of their first appearance.
    highlight : mapping, optional
        Item to hue name of :data:`autostat.figures._style.PALETTE`
        (``"Green"``, ``"Red"``...). With it, every other item goes grey.
    title, subtitle : str, optional
        Figure text, each wrapped to the page.
    width, height : int, optional
        Page size in pixels.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        When there is no row.
    """
    if not rows:
        raise ValueError("a slope chart needs at least one row")
    items = list(dict.fromkeys(str(r["item"]) for r in rows))
    periods = list(dict.fromkeys(str(r["period"]) for r in rows))
    value = {(str(r["item"]), str(r["period"])): float(r["v"]) for r in rows}  # type: ignore[arg-type]
    marked = dict(highlight or {})
    colour = {
        it: PALETTE.get(marked[it], PALETTE["Blue"])
        if it in marked
        else QUIET
        if marked
        else PALETTE["Blue"]
        for it in items
    }
    v_min, v_max = min(value.values()), max(value.values())
    pad = (v_max - v_min) * 0.12 or max(abs(v_max) * 0.12, 1.0)
    places = _decimals(list(value.values()))

    def label(item: str, period: str) -> str:
        """An end label: the item and its value at that period.

        Parameters
        ----------
        item, period : str
            The line and the end.

        Returns
        -------
        str
            ``"item (value)"``, or the item alone when it has no value there;
            an item too long for a third of the page is cut.
        """
        v = value.get((item, period))
        number = "" if v is None else f" ({v:.{places}f})"
        room = width / 3.0 - 30.0 - text_width(number, LABEL_SIZE, bold=True)
        return shorten(item, room, LABEL_SIZE, bold=True) + number

    def gutter(period: str) -> float:
        """Room for the end labels of one side.

        Parameters
        ----------
        period : str
            The first or the last period.

        Returns
        -------
        float
            Width in pixels, at least 90, at most a third of the page.
        """
        widest = max(
            text_width(label(it, period), LABEL_SIZE, bold=True) for it in items
        )
        return min(max(90.0, widest + 30.0), width / 3.0)

    canvas = Canvas(
        width,
        height,
        title or "Slope chart",
        f"Slope chart of {len(items)} items over {len(periods)} periods.",
    )
    bottom = heading(
        canvas,
        title,
        subtitle,
        x=30.0,
        baseline=46.0,
        title_size=21.0,
        subtitle_size=13.0,
        max_width=width - 46.0,
    )
    plot_x, plot_y = gutter(periods[0]), bottom + 48.0
    plot_w = width - plot_x - gutter(periods[-1])
    plot_h = height - plot_y - 60.0

    def px(k: int) -> float:
        """Pixel column of a period.

        Parameters
        ----------
        k : int
            Index of the period.

        Returns
        -------
        float
            Column.
        """
        return plot_x + k / max(1, len(periods) - 1) * plot_w

    def py(v: float) -> float:
        """Pixel row of a value.

        Parameters
        ----------
        v : float
            The value.

        Returns
        -------
        float
            Row.
        """
        return (
            plot_y
            + plot_h
            - (v - (v_min - pad)) / ((v_max + pad) - (v_min - pad)) * plot_h
        )

    for k, period in enumerate(periods):
        canvas.add(
            Poly(((px(k), plot_y), (px(k), plot_y + plot_h)), GRIDLINE),
            Text(px(k), plot_y - 16, period, 13, INK, "middle", bold=True),
        )
    sides = ((0, "end", -1.0), (len(periods) - 1, "start", 1.0))
    ends = {
        k: spread(
            [py(value.get((it, periods[k]), v_min)) for it in items],
            LABEL_SIZE + 3,
            plot_y - 4,
            height - 12,
        )
        for k, _, _ in sides
    }
    labels: list[Text] = []
    for i in sorted(range(len(items)), key=lambda j: items[j] in marked):
        item = items[i]
        strong = item in marked
        ink = readable(colour[item], 3.0)
        pts = [
            (px(k), py(value[(item, p)]))
            for k, p in enumerate(periods)
            if (item, p) in value
        ]
        if len(pts) > 1:
            canvas.add(Poly(tuple(pts), ink, 3.2 if strong else 1.6 if marked else 2.2))
        canvas.add(
            *(Circle(x, y, 4.5 if strong else 3.5, ink, BG, 1.5) for x, y in pts)
        )
        text_fill = readable(colour[item]) if strong else SECONDARY if marked else INK
        for k, anchor, out_dir in sides:
            if (item, periods[k]) not in value:
                continue
            x, y, ly = px(k), py(value[(item, periods[k])]), ends[k][i]
            if abs(ly - y) > 1.5:
                canvas.add(
                    Poly(
                        ((x + out_dir * 6, y), (x + out_dir * 10, ly)), colour[item], 1
                    )
                )
            labels.append(
                Text(
                    x + out_dir * 12,
                    ly + LABEL_SIZE * 0.33,
                    label(item, periods[k]),
                    LABEL_SIZE,
                    text_fill,
                    anchor,
                    strong,
                )
            )
    canvas.add(*labels)
    return save(canvas, out)
