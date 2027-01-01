"""The figures of a report: the data, the BIC per level, each component.

What this module does
    It draws the data alone, the Bayesian information criterion (BIC) of
    the search's winner at each level, the full posterior then each
    component's posterior over the data it explains. The drawing itself is
    :mod:`autostat.figures`; this module computes what is drawn.

Provenance
    The component figures follow ``component_stats_and_plots.m`` (MATLAB)
    from ``github.com/jamesrobertlloyd/gpss-research``.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import kernels as ff
from ..figures import gaussian_process, loss_curve
from ..model import GPModel, posterior
from ..stopping import SearchPath
from .decompose import (
    _sum,
)


def plot_data(
    x: np.ndarray, y: np.ndarray, name: str, out: Path, unit: str, suffix: str
) -> str:
    """Draw the data alone, the figure a report opens with.

    Parameters
    ----------
    x, y : numpy.ndarray
        The data.
    name : str
        Dataset name, for the subtitle.
    out : pathlib.Path
        Destination directory.
    unit : str
        ``"year"`` titles the time axis "Year".
    suffix : str
        ``".svg"`` or ``".pdf"``.

    Returns
    -------
    str
        The file name.
    """
    fname = f"data{suffix}"
    gaussian_process(
        out / fname,
        x[:, 0],
        y,
        title="The data",
        subtitle=f"{name}: {len(y)} observations, before any model.",
        x_label="Year" if unit == "year" else "x",
        y_label="Value",
        width=900,
        height=380,
    )
    return fname


def plot_bic(path: SearchPath, out: Path, suffix: str) -> str:
    """Draw the BIC of each level's winner, the kept level marked.

    Parameters
    ----------
    path : SearchPath
        The search path.
    out : pathlib.Path
        Destination directory.
    suffix : str
        ``".svg"`` or ``".pdf"``.

    Returns
    -------
    str
        The file name.
    """
    settled, floor = path.settled, path.kept.bic
    beyond = sum(1 for s in path.steps if s.level > settled.level)
    # Levels within the tolerance of the lowest BIC are drawn at it, so the
    # mark falls where BIC stopped falling rather than on a later refit that
    # gained a few hundredths. The curve is drawn as the excess over the
    # lowest BIC, which keeps the axis labels short.
    excess = [
        max(s.bic - floor, 0.0) if s.bic > floor + path.tolerance else 0.0
        for s in path.steps
    ]
    fname = f"bic{suffix}"
    loss_curve(
        out / fname,
        [s.level for s in path.steps],
        excess,
        name="BIC",
        title="BIC per search level",
        subtitle=(
            f"Excess over the lowest BIC ({floor:.1f}); lower is better. Shaded: "
            "levels searched after BIC stopped falling "
            f"(within {path.tolerance:g} of its lowest, drawn at 0)."
        ),
        x_label="Search level",
        y_label="BIC above the lowest",
        best_label=f"BIC settles: level {settled.level}",
        wasted_label=f"{beyond} level(s) past it"
        if beyond
        else "no level searched past it",
        width=900,
        height=420,
    )
    return fname


def _plot(
    model: GPModel,
    parts: list[ff.Kernel],
    order: list[int],
    x: np.ndarray,
    y: np.ndarray,
    out: Path,
    unit: str = "year",
    suffix: str = ".svg",
) -> list[str]:
    """Draw the full posterior and each component's posterior.

    The figures are :func:`autostat.figures.gaussian_process`, handed the
    posterior computed here: mean and standard deviation on a grid, the data
    as points.

    Parameters
    ----------
    model : GPModel
        Fitted model.
    parts : list of Kernel
        Its components.
    order : list of int
        Report order.
    x, y : numpy.ndarray
        Data.
    out : pathlib.Path
        Destination directory.
    unit : str, optional
        ``"year"`` titles the time axis "Year".
    suffix : str, optional
        ``".svg"`` for a Markdown report, ``".pdf"`` for a LaTeX one.

    Returns
    -------
    list of str
        File names, full posterior first.
    """
    lo, hi = float(x[:, 0].min()), float(x[:, 0].max())
    grid = np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 500)[:, None]
    inside = np.linspace(lo, hi, 500)[:, None]
    names: list[str] = []

    def panel(
        xs: np.ndarray,
        mean: np.ndarray,
        var: np.ndarray,
        title: str,
        subtitle: str,
        fname: str,
        data: np.ndarray,
    ) -> None:
        """Draw one posterior band over data points.

        Parameters
        ----------
        xs : numpy.ndarray
            Evaluation grid, shape ``(m, 1)``.
        mean, var : numpy.ndarray
            Posterior moments on the grid.
        title, subtitle : str
            Figure text.
        fname : str
            File name inside ``out``.
        data : numpy.ndarray
            Values to scatter at the data inputs.
        """
        gaussian_process(
            out / fname,
            x[:, 0],
            data,
            grid=xs[:, 0],
            mean=mean,
            sd=np.sqrt(np.clip(var, 0.0, None)),
            title=title,
            subtitle=subtitle,
            x_label="Year" if unit == "year" else "x",
            y_label="Value",
            width=900,
            height=420,
        )
        names.append(fname)

    mean, var = posterior(model, x, y, grid)
    panel(
        grid,
        mean,
        var,
        "Data and full model posterior with extrapolation",
        "Posterior mean and 95% band; dots are the data.",
        f"fit{suffix}",
        y,
    )
    for rank, j in enumerate(order):
        m, v = posterior(model, x, y, inside, component=parts[j])
        rest = [p for i, p in enumerate(parts) if i != j]
        # The data with every other component's posterior mean removed, as
        # the original plotted it.
        removed = y - posterior(model, x, y, component=_sum(rest))[0] if rest else y
        panel(
            inside,
            m,
            v,
            f"Posterior of component {rank + 1}",
            "Posterior mean and 95% band; dots are the data minus the other "
            "components' posterior means.",
            f"component_{rank + 1}{suffix}",
            removed,
        )
    return names
