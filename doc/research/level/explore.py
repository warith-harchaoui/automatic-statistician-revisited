"""Look again at the constant, this time started at the level of the series.

What this script does
    ``run.py`` draws the constant as the search does, at random over several
    orders of magnitude. This script was written after its results were read,
    so it explains them and proves nothing. On each recent series whose kept
    structure ``K`` has no constant, it fits two models from one start each:

    * ``without``: ``K`` itself, each smooth term wider than the spread of the
      data brought down to that spread;
    * ``with``: the same start plus a constant at the mean of the data.

    The first separates what the constant brings from what a new start
    brings. A fit outside the search's bounds is kept and flagged.

Usage
    ``python doc/research/level/explore.py`` writes ``explore.json`` here,
    in a quarter of an hour.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterator

import run
from run import HERE, ROOT, run_2026, scores, with_constant

from autostat import Experiment, SearchResult
from autostat import kernels as ff
from autostat.model import GPModel, fit
from autostat.search import data_shape


def leaves(kernel: ff.Kernel) -> Iterator[ff.Kernel]:
    """Walk the base kernels of an expression.

    Parameters
    ----------
    kernel : Kernel
        Any kernel.

    Yields
    ------
    Kernel
        Each base kernel, left to right.
    """
    operands = getattr(kernel, "operands", None)
    if not operands:
        yield kernel
        return
    for operand in operands:
        yield from leaves(operand)


def started(model: GPModel, s: run_2026.Series) -> GPModel:
    """Set a model's scales from the data: smooth terms first, then a constant.

    Parameters
    ----------
    model : GPModel
        A fitted model, with or without an unset constant.
    s : run_2026.Series
        Its series.

    Returns
    -------
    GPModel
        A copy. Smooth terms have at most the spread of the data; an unset
        constant gets their mean.
    """
    out = model.copy()
    spread = math.log(s.y_train.std())
    for leaf in leaves(out.kernel):
        if isinstance(leaf, ff.SqExpKernel):
            leaf.sf = min(leaf.sf, spread)
        if isinstance(leaf, ff.ConstKernel) and leaf.sf is None:
            leaf.sf = math.log(abs(s.y_train.mean()))
    return out


def one(s: run_2026.Series) -> dict | None:
    """Fit one series with and without the constant, from the same start.

    Parameters
    ----------
    s : run_2026.Series
        One recent series.

    Returns
    -------
    dict or None
        Scores of ``K``, then of both fits; ``None`` when ``K`` has a constant.
    """
    exp = Experiment.abcd_2014(max_depth=5)
    searches = ROOT / "benchmark/results-recent/searches/abcd_2014-depth5"
    kept = SearchResult.load(searches / f"{s.name}.json").best
    offered = with_constant(kept)
    if offered is None:
        return None
    shape = data_shape(s.x_train[:, None], s.y_train, exp)
    row = {"dataset": s.name, "kept": scores(kept, s)}
    for arm, model in (("without", kept), ("with", offered)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = fit(started(model, s), s.x_train, s.y_train, seed=exp.random_seed)
        row[arm] = {**scores(fitted, s), "in_bounds": not fitted.out_of_bounds(shape)}
    return row


def main() -> None:
    """Explore the recent series and write ``explore.json``."""
    run.run_2026.SUITE = "recent"
    rows = []
    for s in run_2026.load_series():
        row = one(s)
        if row is None:
            continue
        rows.append(row)
        print(
            f"{s.name:26s} "
            + "  ".join(
                f"{arm} BIC {row[arm]['bic']:.1f} RMSE {row[arm]['rmse']:.4g}"
                for arm in ("kept", "without", "with")
            )
            + f"  in bounds: {row['with']['in_bounds']}",
            flush=True,
        )
        (HERE / "explore.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
