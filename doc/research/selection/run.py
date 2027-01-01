"""Choosing a structure by how it forecasts inside the training part. Measured.

What this script does
    BIC picks the structure that best explains the training part.
    ``doc/research/optimiser`` found that this does not rank extrapolations.
    This script picks among the same structures by how well each one
    forecasts the training part itself, never reading the held-out tail.
    For each of the thirteen series:

    * the ten best distinct structures of the depth-5 search are refitted on
      all the training data (``doc/research/refit``);
    * at three inner origins, one horizon apart at the end of the training
      part, each structure is refitted on the data before the origin from
      its own parameters, then forecasts the next horizon;
    * its inner error is the RMSE of those forecasts over the mean absolute
      one-step change, averaged over the origins. The lowest is chosen.

    The same inner forecasts also calibrate the band. The standardised
    errors ``(y - mean) / sd`` of the chosen structure, pooled over origins
    and steps, give an asymmetric 90 % band: the forecast shifted and
    scaled by their 5 % and 95 % quantiles in place of -1.645 and 1.645.
    Both the chosen structure and the band are scored on the held-out tail
    against the BIC winner with its Gaussian band.

Usage
    ``python doc/research/selection/run.py`` writes ``results.json`` here
    after each series; several hours on a laptop. ``--resume`` keeps the
    series already in that file and computes the others. It trusts them: after
    a change of search or settings, start over without it.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "doc/research/refit"))

import run as refit_study  # noqa: E402
import run_2026  # noqa: E402

CANDIDATES = 10
ORIGINS = 3
ITERS = 60
Z90 = 1.645


def inner(model: GPModel, s: run_2026.Series) -> tuple[float, np.ndarray]:
    """Forecast the end of the training part from three inner origins.

    Parameters
    ----------
    model : GPModel
        Fitted on all of the training part.
    s : run_2026.Series
        Its series.

    Returns
    -------
    error : float
        Mean over the origins of the scaled RMSE; infinite when a refit fails.
    z : numpy.ndarray
        Standardised errors of every inner forecast step, the finite ones.
    """
    h, n = s.horizon, len(s.y_train)
    scale = float(np.mean(np.abs(np.diff(s.y_train))))
    errors, zs = [], []
    for k in range(ORIGINS, 0, -1):
        cut = n - k * h
        if cut < 2 * h:
            continue
        x_in, y_in = s.x_train[:cut], s.y_train[:cut]
        x_out, y_out = s.x_train[cut : cut + h], s.y_train[cut : cut + h]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            local = fit(model, x_in, y_in, iters=ITERS, subset=False)
        if not math.isfinite(local.nll):
            return math.inf, np.array([])
        mean, var = posterior(local, x_in, y_in, x_out, noise=True)
        errors.append(float(np.sqrt(np.mean((y_out - mean) ** 2)) / scale))
        zs.append((y_out - mean) / np.sqrt(var))
    if not errors:
        return math.inf, np.array([])
    z = np.concatenate(zs)
    return float(np.mean(errors)), z[np.isfinite(z)]


def tail_scores(
    mean: np.ndarray, lo: np.ndarray, hi: np.ndarray, s: run_2026.Series
) -> dict:
    """RMSE, coverage and scaled interval score of a forecast of the tail.

    Parameters
    ----------
    mean, lo, hi : numpy.ndarray
        Point forecast and 90 % bounds.
    s : run_2026.Series
        Its series.

    Returns
    -------
    dict
        ``rmse``, ``coverage`` and ``interval_score`` (lower is better).
    """
    y = s.y_test
    miss = np.where(y < lo, lo - y, 0.0) + np.where(y > hi, y - hi, 0.0)
    scale = float(np.mean(np.abs(np.diff(s.y_train))))
    return {
        "rmse": float(np.sqrt(np.mean((y - mean) ** 2))),
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "interval_score": float(np.mean(hi - lo + 2 / 0.1 * miss) / scale),
    }


def one(s: run_2026.Series) -> dict:
    """Choose a structure by inner forecasts on one series and score it.

    Parameters
    ----------
    s : run_2026.Series
        One benchmark series.

    Returns
    -------
    dict
        The inner error of every candidate, both choices and their tail scores.

    Raises
    ------
    ValueError
        When every candidate fails on the inner origins.
    """
    saved = refit_study.distinct(
        SearchResult.load(refit_study.SEARCHES / f"{s.name}.json")
    )
    models = Parallel(n_jobs=4)(
        delayed(refit_study.refit)(m, s) for m in saved[:CANDIDATES]
    )
    inners = Parallel(n_jobs=4)(delayed(inner)(m, s) for m in models)
    by_bic = min(range(len(models)), key=lambda i: models[i].bic)
    chosen = min(range(len(models)), key=lambda i: inners[i][0])
    if not math.isfinite(inners[chosen][0]):
        raise ValueError(f"no structure of {s.name} has an inner error")
    row: dict = {
        "dataset": s.name,
        "structures": [m.kernel.structure() for m in models],
        "structure_bic": [m.bic for m in models],
        "inner_error": [e if math.isfinite(e) else None for e, _ in inners],
        "bic_winner": models[by_bic].kernel.structure(),
        "chosen": models[chosen].kernel.structure(),
        "changed": chosen != by_bic,
    }
    for label, i in (("bic", by_bic), ("inner", chosen)):
        mean, var = posterior(models[i], s.x_train, s.y_train, s.x_test, noise=True)
        sd = np.sqrt(var)
        row[label] = tail_scores(mean, mean - Z90 * sd, mean + Z90 * sd, s)
        z = inners[i][1]
        if z.size >= 5:
            q05, q95 = np.quantile(z, [0.05, 0.95])
            row[f"{label}_conformal"] = {
                **tail_scores(mean, mean + q05 * sd, mean + q95 * sd, s),
                "z_quantiles": [float(q05), float(q95)],
            }
    return row


def main() -> None:
    """Run every series and write ``results.json`` after each one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--resume", action="store_true", help="keep the series already computed"
    )
    resume = parser.parse_args().resume
    out = HERE / "results.json"
    rows = json.loads(out.read_text()) if resume and out.exists() else []
    done = {row["dataset"] for row in rows}
    for s in run_2026.load_series():
        if s.name in done:
            continue
        r = one(s)
        rows = [*rows, r]
        # Written whole, then renamed: a run killed here leaves a valid file.
        partial = out.with_suffix(".json.tmp")
        partial.write_text(json.dumps(rows, indent=2))
        partial.replace(out)
        print(
            s.name,
            "changed" if r["changed"] else "same",
            round(r["inner"]["rmse"] / r["bic"]["rmse"], 3),
            {
                k: round(r[k]["coverage"], 2)
                for k in ("bic", "bic_conformal", "inner", "inner_conformal")
                if k in r
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
