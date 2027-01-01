"""Does the fit schedule decide which structure wins? Refits from kept searches.

What this script does
    Each candidate of a search is optimised on a random subset of 250 points,
    then for ten steps on all the data, the schedule the 2014 system used.
    On a long series the subset drawn can move a structure's BIC by tens of
    points. This script reads the depth-5 searches kept in
    ``benchmark/results/searches/abcd_2014-depth5`` (nothing is searched
    again). On each of the thirteen series it takes the distinct structures
    saved, best BIC first, then refits each on all the data from its own
    parameters, with up to 150 L-BFGS steps. It then compares:

    * the BIC of each structure before and after;
    * the winner and the BIC gap between the first two structures;
    * the RMSE of the winner's forecast of the held-out tail.

Usage
    ``python doc/research/refit/run.py`` writes ``results.json`` here; an
    hour or two on a laptop.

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
from joblib import Parallel, delayed

from autostat import SearchResult, posterior
from autostat.model import GPModel, fit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))

import run_2026  # noqa: E402

SEARCHES = ROOT / "benchmark/results/searches/abcd_2014-depth5"
#: Distinct structures refitted per series, best BIC first.
STRUCTURES = 20
ITERS = 150


def distinct(result: SearchResult) -> list[GPModel]:
    """The saved structures of a search, each once at its best BIC.

    Parameters
    ----------
    result : autostat.SearchResult
        A kept search: the top five models of each level.

    Returns
    -------
    list of GPModel
        Best BIC first, at most :data:`STRUCTURES`.
    """
    best: dict[str, GPModel] = {}
    for level in result.levels:
        for model in level:
            key = model.kernel.structure_key()
            if math.isfinite(model.bic) and (
                key not in best or model.bic < best[key].bic
            ):
                best[key] = model
    return sorted(best.values(), key=lambda m: m.bic)[:STRUCTURES]


def refit(model: GPModel, s: run_2026.Series) -> GPModel:
    """Refit a structure on all the training data, from its own parameters.

    Parameters
    ----------
    model : GPModel
        A saved model.
    s : run_2026.Series
        Its series.

    Returns
    -------
    GPModel
        The refit, or the saved model when the refit is worse: a refit that
        starts from a point cannot honestly end above it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = fit(model, s.x_train, s.y_train, iters=ITERS, subset=False)
    return out if math.isfinite(out.bic) and out.bic <= model.bic else model


def rmse(model: GPModel, s: run_2026.Series) -> float:
    """RMSE of a model's forecast of the held-out tail.

    Parameters
    ----------
    model : GPModel
        A fitted model.
    s : run_2026.Series
        Its series.

    Returns
    -------
    float
        Root mean squared error of the posterior mean.
    """
    mean, _ = posterior(model, s.x_train, s.y_train, s.x_test)
    return float(np.sqrt(np.mean((mean - s.y_test) ** 2)))


def one(s: run_2026.Series) -> dict:
    """Refit the saved structures of one series and compare the winners.

    Parameters
    ----------
    s : run_2026.Series
        One benchmark series.

    Returns
    -------
    dict
        BIC before and after per structure, both winners, their gaps and
        their forecast errors.
    """
    saved = distinct(SearchResult.load(SEARCHES / f"{s.name}.json"))
    refitted = Parallel(n_jobs=4)(delayed(refit)(m, s) for m in saved)
    before = [m.bic for m in saved]
    after = [m.bic for m in refitted]
    order = np.argsort(after)
    old, new = saved[0], refitted[int(order[0])]
    return {
        "dataset": s.name,
        "points": len(s.y_train),
        "structures": [m.kernel.structure() for m in saved],
        "bic_before": before,
        "bic_after": after,
        "largest_drop": float(max(b - a for b, a in zip(before, after, strict=True))),
        "winner_before": old.kernel.structure(),
        "winner_after": new.kernel.structure(),
        "winner_changed": int(order[0]) != 0,
        "gap_before": float(before[1] - before[0]) if len(before) > 1 else math.nan,
        "gap_after": float(after[order[1]] - after[order[0]])
        if len(after) > 1
        else math.nan,
        "rmse_before": rmse(old, s),
        "rmse_after": rmse(new, s),
    }


def main() -> None:
    """Refit every series and write ``results.json``."""
    rows = []
    for s in run_2026.load_series():
        row = one(s)
        rows.append(row)
        print(
            f"{s.name}: changed={row['winner_changed']} drop={row['largest_drop']:.1f} "
            f"gap {row['gap_before']:.1f}->{row['gap_after']:.1f} "
            f"rmse {row['rmse_before']:.4g}->{row['rmse_after']:.4g}",
            flush=True,
        )
        (HERE / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
