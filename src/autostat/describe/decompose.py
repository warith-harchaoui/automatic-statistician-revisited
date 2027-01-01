"""A fitted model split into additive components, ordered and measured.

What this module does
    It splits a fitted kernel into simplified additive components, orders
    them by how much each reduces extrapolation error under contiguous
    cross-validation folds, then measures each: its signal-to-noise ratio,
    the variance it explains alone then cumulatively, its monotonicity, its
    gradient.

Provenance
    A port of ``component_stats_and_plots.m`` and
    ``order_by_mae_reduction.m`` (MATLAB) from
    ``github.com/jamesrobertlloyd/gpss-research``.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import kernels as ff
from ..model import GPModel, posterior

#: A component counts as active where its envelope exceeds this.
ENV_THRESH = 0.99


def components(model: GPModel) -> list[ff.Kernel]:
    """Split a model's kernel into simplified additive components.

    Parameters
    ----------
    model : GPModel
        A fitted model.

    Returns
    -------
    list of Kernel
        Summands whose sum is the simplified kernel.
    """
    kernel = model.kernel.simplified().canonical()
    parts = ff.SumKernel(kernel.break_into_summands()).simplified().canonical()
    return list(parts.operands) if isinstance(parts, ff.SumKernel) else [parts]


def _sum(parts: list[ff.Kernel]) -> ff.Kernel:
    """Sum kernels, returning a single kernel unchanged.

    Parameters
    ----------
    parts : list of Kernel
        At least one kernel.

    Returns
    -------
    Kernel
        The sum.
    """
    return parts[0] if len(parts) == 1 else ff.SumKernel([p.copy() for p in parts])


def _contiguous_folds(n: int, folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split ``range(n)`` into contiguous validation blocks, as the original.

    Parameters
    ----------
    n : int
        Number of points.
    folds : int
        Number of blocks.

    Returns
    -------
    list of tuple
        ``(train, valid)`` index arrays per fold.
    """
    edges = [int(np.floor(n * f / folds)) for f in range(folds + 1)]
    out = []
    for f in range(folds):
        valid = np.arange(max(edges[f] - 1, 0), edges[f + 1])
        train = np.setdiff1d(np.arange(n), valid)
        out.append((train, valid))
    return out


def order_by_mae(
    model: GPModel,
    parts: list[ff.Kernel],
    x: np.ndarray,
    y: np.ndarray,
    folds: int = 10,
) -> dict[str, Any]:
    """Order components greedily by how much each reduces extrapolation error.

    Each of ten contiguous blocks is predicted from the rest with the full
    model's covariance and, as cross-covariance, only the sum of the
    components chosen so far. Hyperparameters are not refitted, as in the
    original's ``order_by_mae_reduction.m``.

    Parameters
    ----------
    model : GPModel
        Fitted model.
    parts : list of Kernel
        Its components.
    x, y : numpy.ndarray
        Data.
    folds : int, optional
        Number of contiguous blocks.

    Returns
    -------
    dict
        ``order`` (indices into ``parts``), ``maes``, ``mae_reductions`` (per
        cent) and ``mav_data`` (mean absolute value of the data).
    """
    splits = _contiguous_folds(len(y), folds)
    chosen: list[int] = []
    maes: list[float] = []
    reductions: list[float] = []
    previous = float(np.mean(np.abs(y)))
    mav = previous
    for _ in parts:
        best_j, best_mae = -1, math.inf
        for j in range(len(parts)):
            if j in chosen:
                continue
            cumulative = _sum([parts[i] for i in [*chosen, j]])
            errors = []
            for train, valid in splits:
                mean, _ = posterior(
                    model, x[train], y[train], x[valid], component=cumulative
                )
                errors.append(np.mean(np.abs(y[valid] - mean)))
            mae = float(np.mean(errors))
            if mae < best_mae:
                best_j, best_mae = j, mae
        chosen.append(best_j)
        maes.append(best_mae)
        reductions.append((1 - best_mae / previous) * 100)
        previous = best_mae
    return {
        "order": chosen,
        "maes": maes,
        "mae_reductions": reductions,
        "mav_data": mav,
    }


def component_stats(
    model: GPModel,
    parts: list[ff.Kernel],
    order: list[int],
    x: np.ndarray,
    y: np.ndarray,
) -> list[dict[str, float]]:
    """Measure each component and each cumulative sum, in report order.

    Parameters
    ----------
    model : GPModel
        Fitted model.
    parts : list of Kernel
        Its components.
    order : list of int
        Report order, from :func:`order_by_mae`.
    x, y : numpy.ndarray
        Data.

    Returns
    -------
    list of dict
        Per component: ``snr`` (signal-to-noise ratio, in decibels),
        ``var_explained`` and ``cum_var`` (per cent of the data's variance),
        ``cum_resid_var`` (per cent of the previous residual's variance),
        ``monotonic`` (-1, 0 or 1) and ``gradient``.
    """
    out = []
    resid = y
    for rank, j in enumerate(order):
        part = parts[j]
        mean, var = posterior(model, x, y, component=part)
        # The envelope says where a changepoint lets the component act.
        envelope = np.diag(part.cp_structure()(x))
        active = envelope > ENV_THRESH
        diffs = np.diff(mean)[active[:-1] & active[1:]]
        if diffs.size and np.all(diffs > 0):
            monotonic = 1
        elif diffs.size and np.all(diffs < 0):
            monotonic = -1
        else:
            monotonic = 0
        xs, ms = x[active, 0], mean[active]
        gradient = float((ms[-1] - ms[0]) / (xs[-1] - xs[0])) if ms.size > 1 else 0.0
        cumulative = _sum([parts[i] for i in order[: rank + 1]])
        cum_mean, _ = posterior(model, x, y, component=cumulative)
        out.append(
            {
                # A component whose posterior mean vanishes has no signal:
                # its ratio is -inf decibels, not a math domain error.
                "snr": 10
                * math.log10(
                    max(float(np.sum(mean**2)), 1e-300)
                    / max(float(np.sum(var)), 1e-300)
                ),
                "var_explained": (1 - np.var(y - mean) / np.var(y)) * 100,
                "cum_var": (1 - np.var(y - cum_mean) / np.var(y)) * 100,
                "cum_resid_var": (1 - np.var(y - cum_mean) / np.var(resid)) * 100,
                "monotonic": monotonic,
                "gradient": gradient,
            }
        )
        resid = y - cum_mean
    return out
