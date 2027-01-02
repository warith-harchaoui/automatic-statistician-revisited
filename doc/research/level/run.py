"""Offer a constant after the search, so that forecasts stop falling to zero.

What this script does
    The models have a zero mean, as in 2014. A structure without a constant
    therefore forecasts a level that returns to zero. This script reads the
    kept depth-5 searches (nothing is searched again). On each series it
    compares two ways to finish the search, with the same restarts and the
    same optimiser:

    * ``control``: the best structure ``K``, refitted from nine jittered
      copies and from its own parameters, as the search refits its incumbent;
    * ``constant``: ``K + C``, offered when ``K`` has no constant among its
      additive terms, with nine draws of the constant and ``K`` started at
      its fitted parameters.

    ``stage`` is the lower BIC of the two. The held-out tail is read only to
    score the three forecasts.

Usage
    ``python doc/research/level/run.py 2014`` (or ``recent``, or ``earlier``)
    writes ``results-<suite>.json`` here.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

from autostat import Experiment, SearchResult, posterior
from autostat import kernels as ff
from autostat.model import GPModel
from autostat.search import _evaluate, _jitter, _restarts, data_shape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))

import run_2026  # noqa: E402

#: The window of ``make_data.py`` beside the two suites of the benchmark.
run_2026.SUITES["earlier"] = (
    "../../doc/research/level/earlier.parquet",
    "results-earlier",
)
JOBS = 2
#: Half-width of a 90 % Gaussian band, in standard deviations.
Z90 = 1.645


def additive_terms(model: GPModel) -> list[ff.Kernel]:
    """The summands of a model's kernel.

    Parameters
    ----------
    model : GPModel
        A fitted model.

    Returns
    -------
    list of Kernel
        Its operands when the kernel is a sum, the kernel itself otherwise.
    """
    kernel = model.kernel
    return list(kernel.operands) if isinstance(kernel, ff.SumKernel) else [kernel]


def with_constant(model: GPModel) -> GPModel | None:
    """Add an unset constant to a fitted model.

    Parameters
    ----------
    model : GPModel
        A fitted model.

    Returns
    -------
    GPModel or None
        ``K + C`` with ``K``'s parameters; ``None`` when ``K`` already has a
        constant among its additive terms.
    """
    terms = additive_terms(model)
    if any(isinstance(k, ff.ConstKernel) for k in terms):
        return None
    out = model.copy()
    out.kernel = ff.SumKernel([*(k.copy() for k in terms), ff.ConstKernel()])
    out.nll = math.nan
    return out


def best_fit(
    starts: list[GPModel], s: run_2026.Series, exp: Experiment, shape: dict
) -> GPModel | None:
    """Fit every start and keep the lowest BIC within the search's bounds.

    Parameters
    ----------
    starts : list of GPModel
        Starting points, every parameter set.
    s : run_2026.Series
        Their series.
    exp : autostat.Experiment
        Optimiser settings.
    shape : dict
        The data summary that holds the bounds.

    Returns
    -------
    GPModel or None
        The best fit; ``None`` when every start failed.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = _evaluate(
            starts, s.x_train[:, None], s.y_train, exp, seed=exp.random_seed
        )
    valid = [m for m in fitted if math.isfinite(m.bic) and not m.out_of_bounds(shape)]
    return min(valid, key=lambda m: m.bic, default=None)


def scores(model: GPModel, s: run_2026.Series) -> dict:
    """Score a model's forecast of the held-out tail.

    Parameters
    ----------
    model : GPModel
        A fitted model.
    s : run_2026.Series
        Its series.

    Returns
    -------
    dict
        BIC, RMSE, share of the tail inside the 90 % band and the band's
        mean width.
    """
    mean, var = posterior(model, s.x_train, s.y_train, s.x_test, noise=True)
    half = Z90 * np.sqrt(var)
    return {
        "structure": model.kernel.structure(),
        "bic": model.bic,
        "rmse": float(np.sqrt(np.mean((mean - s.y_test) ** 2))),
        "coverage": float(np.mean(np.abs(mean - s.y_test) <= half)),
        "width": float(np.mean(2 * half)),
        "forecast": mean.tolist(),
    }


def one(s: run_2026.Series) -> dict:
    """Finish one series' search both ways.

    Parameters
    ----------
    s : run_2026.Series
        One benchmark series.

    Returns
    -------
    dict
        Scores of the kept model, of both arms and of the stage.
    """
    exp = Experiment.abcd_2014(max_depth=5, n_jobs=JOBS)
    searches = run_2026.RESULTS / "searches/abcd_2014-depth5"
    kept = SearchResult.load(searches / f"{s.name}.json").best
    shape = data_shape(s.x_train[:, None], s.y_train, exp)
    rng = np.random.default_rng(exp.random_seed)
    copies = _jitter([kept.copy() for _ in range(exp.n_rand)], exp.jitter_sd, rng)
    control = best_fit([kept.copy(), *copies], s, exp, shape) or kept
    offered = with_constant(kept)
    constant = None
    if offered is not None:
        constant = best_fit(_restarts([offered], exp, shape, rng), s, exp, shape)
    stage = constant if constant and constant.bic < control.bic else control
    return {
        "dataset": s.name,
        "points": len(s.y_train),
        "offered": offered is not None,
        "accepted": stage is constant,
        "kept": scores(kept, s),
        "control": scores(control, s),
        "constant": scores(constant, s) if constant else None,
        "stage": scores(stage, s),
    }


def main() -> None:
    """Run one suite and write its results."""
    suite = sys.argv[1] if len(sys.argv) > 1 else "2014"
    run_2026.SUITE = suite
    run_2026.RESULTS = ROOT / "benchmark" / run_2026.SUITES[suite][1]
    rows = []
    for s in run_2026.load_series():
        row = one(s)
        rows.append(row)
        forced = row["constant"]
        print(
            f"{s.name:34s} offered={row['offered']} accepted={row['accepted']} "
            f"BIC {row['control']['bic']:.1f}"
            + (f" -> {forced['bic']:.1f}" if forced else "")
            + f"  RMSE ratio {row['stage']['rmse'] / row['control']['rmse']:.3f}"
            + (
                f" (forced {forced['rmse'] / row['control']['rmse']:.3f})"
                if forced
                else ""
            ),
            flush=True,
        )
        (HERE / f"results-{suite}.json").write_text(json.dumps(rows, indent=2))
    logs = [math.log(r["stage"]["rmse"] / r["control"]["rmse"]) for r in rows]
    print(f"geometric mean, stage / control: {math.exp(np.mean(logs)):.3f}")


if __name__ == "__main__":
    main()
