"""A Gaussian-process posterior over its data, or the data alone.

What this module draws
    Given a posterior computed elsewhere (mean and standard deviation on a
    grid), a shaded 95% band, the posterior mean and the data as dots. When
    the grid runs past the data, each edge of the observed range is ruled
    and the outside labelled "extrapolation". Given no posterior, the data
    alone: dots joined in order, the figure a report opens with.

Origin
    Ported from sprezzature-figures' ``make_gaussian-process.py``,
    Copyright (c) 2025-2026, Warith Harchaoui, BSD 3-Clause licence.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from autostat.figures._canvas import Canvas, Circle, Poly, Text, save
from autostat.figures._layout import heading
from autostat.figures._style import BG, BLUE, GRIDLINE, INK, SECONDARY, nice_step
from autostat.figures._text import text_width, tick_label

BAND = "#3E9BFF"
POINT = INK
#: Up to this many data points get a large outlined dot each.
FEW_POINTS = 60
#: Room for a tick label: its digits plus a margin, in pixels.
TICK_GAP = 10.0


def _y_range(values: Sequence[np.ndarray]) -> tuple[float, float]:
    """The value axis: every value drawn, plus a tenth of their span each side.

    Parameters
    ----------
    values : sequence of numpy.ndarray
        Every array drawn on the axis; empty ones are skipped.

    Returns
    -------
    tuple of float
        Lowest and highest value of the axis.
    """
    finite = np.concatenate([np.ravel(v) for v in values if np.size(v)])
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return -1.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    pad = (hi - lo) * 0.1 or max(abs(lo) * 0.1, 1.0)
    return lo - pad, hi + pad


def _x_ticks(lo: float, hi: float, plot_w: float) -> tuple[list[float], float, bool]:
    """Round x ticks, as many as their labels leave room for.

    Parameters
    ----------
    lo, hi : float
        The axis range.
    plot_w : float
        Width of the plot, in pixels.

    Returns
    -------
    tuple
        The ticks inside the range, the step and whether the labels are
        years (whole numbers between 1000 and 3000, written without a
        thousands separator or decimals).
    """
    step = nice_step(hi - lo, 8)
    years = False
    for wanted in (8, 6, 5, 4, 3, 2):
        step = nice_step(hi - lo, wanted)
        years = lo >= 1000 and hi < 3000 and float(step).is_integer()
        label = max(len(tick_label(v, step)) for v in (lo, hi))
        if step / (hi - lo) * plot_w >= label * 0.6 * 11 + TICK_GAP:
            break
    first = np.ceil(lo / step - 1e-9) * step
    ticks = [float(t) for t in np.arange(first, hi + step * 1e-6, step)]
    return ticks, step, years


def gaussian_process(
    out: Path | str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    grid: np.ndarray | None = None,
    mean: np.ndarray | None = None,
    sd: np.ndarray | None = None,
    title: str = "",
    subtitle: str = "",
    x_label: str = "x",
    y_label: str = "Value",
    width: int = 900,
    height: int = 420,
) -> Path:
    """Draw a posterior band and mean over the data, or the data alone.

    Parameters
    ----------
    out : pathlib.Path or str
        Destination, ``.svg`` or ``.pdf``.
    x, y : numpy.ndarray
        The data, drawn as dots.
    grid, mean, sd : numpy.ndarray, optional
        The posterior on a grid: its mean and standard deviation. Without
        them the dots are joined in order and no band is drawn.
    title, subtitle : str, optional
        Figure text.
    x_label, y_label : str, optional
        Axis titles.
    width, height : int, optional
        Page size in pixels.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        When ``grid`` comes without ``mean`` and ``sd``, or when there is
        nothing to draw.
    """
    xs, ys = np.ravel(np.asarray(x, float)), np.ravel(np.asarray(y, float))
    posterior = grid is not None
    if posterior and (mean is None or sd is None):
        raise ValueError("a grid needs its posterior mean and sd")
    if not posterior and not xs.size:
        raise ValueError("no data and no posterior to draw")
    if posterior:
        gx = np.ravel(np.asarray(grid, float))
        order = np.argsort(gx)
        gx, gm = gx[order], np.ravel(np.asarray(mean, float))[order]
        gs = np.abs(np.ravel(np.asarray(sd, float))[order])
        lo_band, hi_band = gm - 1.96 * gs, gm + 1.96 * gs
    else:
        order = np.argsort(xs)
        gx, gm = xs[order], ys[order]
        lo_band = hi_band = gm
    x_lo = float(min(gx.min(), xs.min() if xs.size else gx.min()))
    x_hi = float(max(gx.max(), xs.max() if xs.size else gx.max()))
    if x_hi == x_lo:
        x_lo, x_hi = x_lo - 1.0, x_hi + 1.0
    y_lo, y_hi = _y_range([lo_band, hi_band, ys])
    y_step = nice_step(y_hi - y_lo, 5)
    first = np.ceil(y_lo / y_step - 1e-9) * y_step
    y_ticks = [float(t) for t in np.arange(first, y_hi + y_step * 1e-6, y_step)]

    canvas = Canvas(width, height, title, _description(xs, gx, posterior))
    top = heading(canvas, title, subtitle, x=40.0, baseline=46.0)
    labels = [tick_label(t, y_step) for t in y_ticks]
    widest = max((text_width(s, 11, mono=True) for s in labels), default=0.0)
    plot_x = max(60.0, 30.0 + widest + TICK_GAP)
    plot_y = top + 48.0
    plot_w = width - plot_x - 30.0
    plot_h = height - plot_y - 60.0

    def px(v: float) -> float:
        """Pixel column of an x value.

        Parameters
        ----------
        v : float
            Data value.

        Returns
        -------
        float
            Column.
        """
        return plot_x + (v - x_lo) / (x_hi - x_lo) * plot_w

    def py(v: float) -> float:
        """Pixel row of a y value.

        Parameters
        ----------
        v : float
            Data value.

        Returns
        -------
        float
            Row.
        """
        return plot_y + plot_h - (v - y_lo) / (y_hi - y_lo) * plot_h

    for t, label in zip(y_ticks, labels, strict=True):
        canvas.add(
            Poly(((plot_x, py(t)), (plot_x + plot_w, py(t))), GRIDLINE),
            Text(plot_x - TICK_GAP, py(t) + 4, label, 11, SECONDARY, "end", mono=True),
        )
    canvas.add(Text(18, plot_y + plot_h / 2, y_label, 13, INK, "middle", vertical=True))
    if posterior and xs.size:
        _rule_extrapolation(canvas, px, (x_lo, x_hi), xs, plot_y, plot_h)
        band = [(px(a), py(b)) for a, b in zip(gx, hi_band, strict=True)]
        band += [(px(a), py(b)) for a, b in zip(gx[::-1], lo_band[::-1], strict=True)]
        canvas.add(Poly(tuple(band), None, fill=BAND, opacity=0.22))
    line = tuple((px(a), py(b)) for a, b in zip(gx, gm, strict=True))
    if len(line) > 1:
        canvas.add(Poly(line, BLUE, 2.5 if posterior else 1.2))
    few = xs.size <= FEW_POINTS
    for a, b in zip(xs, ys, strict=True):
        if np.isfinite(b):
            canvas.add(
                Circle(px(a), py(b), 5, POINT, BG, 1.5)
                if few
                else Circle(px(a), py(b), 2, POINT)
            )
    axis_y = plot_y + plot_h
    canvas.add(Poly(((plot_x, axis_y), (plot_x + plot_w, axis_y)), INK, 1.2))
    ticks, step, years = _x_ticks(x_lo, x_hi, plot_w)
    for t in ticks:
        label = f"{t:.0f}" if years else tick_label(t, step)
        canvas.add(Text(px(t), axis_y + 20, label, 11, SECONDARY, "middle", mono=True))
    canvas.add(Text(plot_x + plot_w / 2, axis_y + 42, x_label, 13, INK, "middle"))
    return save(canvas, out)


def _rule_extrapolation(
    canvas: Canvas,
    px: Callable[[float], float],
    x_range: tuple[float, float],
    xs: np.ndarray,
    plot_y: float,
    plot_h: float,
) -> None:
    """Rule each edge of the observed range that the grid runs past.

    Parameters
    ----------
    canvas : Canvas
        The figure, drawn on.
    px : callable
        Maps an x value to its pixel column.
    x_range : tuple of float
        The axis range.
    xs : numpy.ndarray
        The observed inputs.
    plot_y, plot_h : float
        Top and height of the plot.
    """
    edges = (float(xs.min()), float(xs.max()))
    outside = ((x_range[0], edges[0]), (edges[1], x_range[1]))
    for edge, (a, b), anchor, side in zip(
        edges, outside, ("end", "start"), (-1.0, 1.0), strict=True
    ):
        if px(b) - px(a) < 1.0:
            continue
        rule = px(edge)
        canvas.add(Poly(((rule, plot_y), (rule, plot_y + plot_h)), INK, 1, opacity=0.4))
        label = Text(
            rule + side * 4, plot_y - 6, "extrapolation", 11, SECONDARY, anchor
        )
        if label.left >= 0 and label.left + label.width <= canvas.width:
            canvas.add(label)


def _description(xs: np.ndarray, gx: np.ndarray, posterior: bool) -> str:
    """What the figure shows, in one sentence for a screen reader.

    Parameters
    ----------
    xs : numpy.ndarray
        The observed inputs.
    gx : numpy.ndarray
        The grid (the sorted inputs when there is no posterior).
    posterior : bool
        Whether a posterior is drawn.

    Returns
    -------
    str
        The description.
    """
    if posterior:
        return (
            f"Gaussian process posterior on {gx.size} points from {gx.min():.4g} "
            f"to {gx.max():.4g}, over {xs.size} observed points. The shaded band "
            "is the 95% credible interval."
        )
    return (
        f"Observed series of {xs.size} points, from {gx.min():.4g} to {gx.max():.4g}."
    )
