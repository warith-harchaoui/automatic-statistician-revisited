"""What goes wrong on the recent series? The kept structures, read one by one.

What this script does
    It reads the depth-5 searches kept in
    ``benchmark/results-recent/searches/abcd_2014-depth5`` (nothing is
    searched or fitted again). For each of the thirteen series it splits the
    kept model's forecast into its additive components and records:

    * the error of the forecast, divided by that of seasonal naive;
    * the share of the squared error that one constant offset explains;
    * the component that carries the level, the one with the largest absolute
      mean over the last twelve training months, then how far it moves
      between the last training month and the last held-out month;
    * whether the structure has a constant among its additive terms.

Usage
    ``python doc/research/level/diagnose.py`` writes ``diagnosis.json`` here,
    in a few seconds.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from autostat import SearchResult, posterior
from autostat import kernels as ff
from autostat.describe.decompose import components

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))

import run_2026  # noqa: E402

RESULTS = ROOT / "benchmark/results-recent"
SEARCHES = RESULTS / "searches/abcd_2014-depth5"


def rms(errors: np.ndarray) -> float:
    """Root mean square.

    Parameters
    ----------
    errors : numpy.ndarray
        Forecast errors.

    Returns
    -------
    float
        Their root mean square.
    """
    return float(np.sqrt(np.mean(errors**2)))


def diagnose(s: run_2026.Series, naive: np.ndarray) -> dict:
    """Split one series' forecast and say where its error comes from.

    Parameters
    ----------
    s : run_2026.Series
        One benchmark series.
    naive : numpy.ndarray
        The seasonal naive forecast of its tail.

    Returns
    -------
    dict
        The readings listed in the module docstring.
    """
    model = SearchResult.load(SEARCHES / f"{s.name}.json").best
    forecast, _ = posterior(model, s.x_train, s.y_train, s.x_test)
    errors = forecast - s.y_test
    grid = np.concatenate([s.x_train[-12:], s.x_test])
    parts = [
        (c, posterior(model, s.x_train, s.y_train, grid, component=c)[0])
        for c in components(model)
    ]
    carrier, path = max(parts, key=lambda part: abs(part[1][:12].mean()))
    return {
        "dataset": s.name,
        "structure": model.kernel.structure(),
        "relative_error": rms(errors) / rms(naive - s.y_test),
        "mean_error": float(errors.mean()),
        "offset_share": float(errors.mean() ** 2 / np.mean(errors**2)),
        "has_constant": any(isinstance(c, ff.ConstKernel) for c in components(model)),
        "level_carried_by": carrier.structure(),
        "level_at_train_end": float(path[11]),
        "level_at_last_month": float(path[-1]),
        "truth_last_month": float(s.y_test[-1]),
    }


def main() -> None:
    """Diagnose every recent series and write ``diagnosis.json``."""
    run_2026.SUITE = "recent"
    naive = pd.read_parquet(RESULTS / "seasonal_naive.parquet")
    rows = []
    for s in run_2026.load_series():
        mine = naive[naive["dataset"] == s.name].sort_values("step")
        row = diagnose(s, mine["prediction"].to_numpy())
        rows.append(row)
        moved = row["level_at_last_month"] / row["level_at_train_end"] - 1
        print(
            f"{s.name:26s} {row['relative_error']:6.2f} "
            f"offset {row['offset_share']:.2f} mean error {row['mean_error']:.4g} "
            f"constant={row['has_constant']} "
            f"{row['level_carried_by']} moves {100 * moved:+.1f} %",
            flush=True,
        )
    ratios = [math.log(row["relative_error"]) for row in rows]
    print(f"geometric mean {math.exp(np.mean(ratios)):.2f}")
    (HERE / "diagnosis.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
