"""Draw the figures of the repository report, in SVG (Markdown) and PDF (LaTeX).

What this script does
    It draws the airline passengers series alone, then the BIC of each
    level of two published 2014 searches: airline passengers, which
    converged; internet traffic, which stalled for two levels before
    finding a much better structure. It then draws the extrapolation
    benchmark (every method's median with its bootstrap interval; the
    published 2014 models against the port, series by series) and two
    studies: the changepoint detector as a proposer of dates; the
    periodogram starts. The figures go to ``doc/figures/``.

    The benchmark figures read ``benchmark/results/summary.parquet`` and
    ``scores.parquet``, which ``benchmark/score.py`` writes; the studies
    read ``doc/research/changepoints/results.json`` and
    ``doc/research/recovery/results*.json``.

Usage
    ``python doc/make_figures.py`` (``doc/build.sh`` runs it).

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from autostat import benchmarks
from autostat.describe import plot_bic, plot_data
from autostat.figures import forest, slope
from autostat.stopping import search_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
RULE = "the published 2014 search: ten levels, no stopping rule"

#: Benchmark method names as the report writes them.
METHODS = {
    "chronos2": "Chronos-2",
    "abcd_2014_port": "ABCD port, best model",
    "abcd_2014_port_mixture": "ABCD port, BIC mixture",
    "chronos_bolt_base": "Chronos-Bolt",
    "timestral_209m": "Timestral 209M",
    "kumo_lags": "KumoTabular",
    "epicl_lags": "EpICL",
    "timesfm_2p5": "TimesFM 2.5",
    "auto_arima": "AutoARIMA",
    "nhits": "N-HiTS",
    "TCI": "TCI (2014)",
    "auto_theta": "AutoTheta",
    "nbeats": "N-BEATS",
    "auto_ets": "AutoETS",
    "lightgbm_lags": "LightGBM",
    "seasonal_naive": "Seasonal naive",
    "ABCD-2014": "ABCD, published 2014",
    "SP": "Spectral mixture (2014)",
    "naive": "Naive",
    "CKS-2013": "CKS, published 2013",
    "Eureqa": "Eureqa (2014)",
    "CP": "Changepoint (2014)",
    "pysr": "PySR",
    "MKL": "MKL (2014)",
    "SE": "SE (2014)",
    "LN": "Linear (2014)",
    "gplearn": "gplearn",
}

#: Benchmark series names as the report writes them.
SERIES = {
    "01-airline": "Airline",
    "02-solar": "Solar",
    "03-mauna2003": "Mauna Loa",
    "beveridge-wheat-price-index-1500": "Wheat",
    "daily-minimum-temperatures-in-me": "Temperature",
    "internet-traffic-data-in-bits-fr-2": "Internet",
    "monthly-average-daily-calls-to-d": "Call centre",
    "monthly-critical-radio-frequenci": "Radio",
    "monthly-production-of-gas-in-aus": "Gas",
    "monthly-production-of-sulphuric-": "Sulphuric",
    "monthly-us-male-1619-years-unemp": "Unemployment",
    "number-of-daily-births-in-quebec": "Births",
    "real-daily-wages-in-pounds-engla": "Wages",
}


def _draw(
    figure: Callable[..., Path], name: str, *args: object, **options: object
) -> None:
    """Draw one figure to ``figures/<name>.svg`` and its PDF twin.

    Parameters
    ----------
    figure : callable
        A kind of :mod:`autostat.figures`.
    name : str
        The file stem.
    *args
        The figure's data, forwarded.
    **options
        The figure's options, forwarded.
    """
    for suffix in (".svg", ".pdf"):
        figure(OUT / f"{name}{suffix}", *args, **options)


def benchmark_figures() -> None:
    """Draw the ranking of every method and the 2014 models against the port."""
    results = ROOT / "benchmark" / "results"
    summary = pd.read_parquet(results / "summary.parquet")
    # A method missing from METHODS stops here instead of printing its code name.
    labels = [METHODS[m] for m in summary.method]
    port, published = "#0088FF", "#FF8D28"
    highlighted = {
        METHODS["abcd_2014_port"]: port,
        METHODS["abcd_2014_port_mixture"]: port,
        METHODS["ABCD-2014"]: published,
        METHODS["CKS-2013"]: published,
    }
    _draw(
        forest,
        "bench_ranking",
        labels,
        [round(v, 2) for v in summary.median_standardised_rmse],
        [round(v, 2) for v in summary.median_low],
        [round(v, 2) for v in summary.median_high],
        colours=[highlighted.get(label, "#C7C7CC") for label in labels],
        title=f"{len(labels)} methods on the thirteen series of 2014",
        subtitle="Median standardised RMSE and its 95 % bootstrap interval. Blue: the port; orange: the published 2013 and 2014 models",
        axis_title="Median standardised RMSE, log scale (lower is better)",
        row_label_header="Method",
        estimate_header="Median (95 %)",
        ticks=(1, 1.5, 2, 3, 4, 6),
    )

    scores = pd.read_parquet(results / "scores.parquet")
    rmse = scores.pivot(index="dataset", columns="method", values="rmse")
    standard = scores.pivot(
        index="dataset", columns="method", values="standardised_rmse"
    )
    rows, highlight = [], {}
    for dataset, name in SERIES.items():
        old, new = (
            standard.loc[dataset, "ABCD-2014"],
            standard.loc[dataset, "abcd_2014_port"],
        )
        rows += [
            {"item": name, "period": "Published 2014", "v": round(old, 2)},
            {"item": name, "period": "Port, 2026", "v": round(new, 2)},
        ]
        gap = rmse.loc[dataset, "abcd_2014_port"] - rmse.loc[dataset, "ABCD-2014"]
        if abs(new - old) >= 0.005:
            highlight[name] = "Green" if gap < 0 else "Red"
    better = sum(c == "Green" for c in highlight.values())
    worse = sum(c == "Red" for c in highlight.values())
    _draw(
        slope,
        "bench_slope",
        rows,
        title=f"The port beats the 2014 models on {better} series of 13",
        subtitle=f"Standardised RMSE per series, lower is better. Green: the port does better; red: worse ({worse}); grey: a tie",
        highlight=highlight,
        width=640,
        height=640,
    )


def study_figures() -> None:
    """Draw the detector study and the periodogram starts."""
    research = HERE / "research"
    arms = {
        "grammar": "Grammar alone",
        "spectral": "Periodogram starts",
        "breaks": "Detector dates",
    }
    runs = json.loads((research / "changepoints" / "results.json").read_text())
    rows = [
        {"item": f"Seed {r['seed']}", "period": arms[r["arm"]], "v": round(r["bic"], 1)}
        for r in runs
        if r["family"] == "jump"
    ]
    _draw(
        slope,
        "breaks_slope",
        rows,
        title="A detector's dates let the search keep the jump",
        subtitle="Final BIC of five series with a level jump, by what starts the search; lower is better",
        highlight={f"Seed {r['seed']}": "Blue" for r in runs},
        width=760,
        height=500,
    )

    recovery = research / "recovery"
    counts = {}
    for label, name in (
        ("Fixed centres (2014)", "results.json"),
        ("Periodogram starts", "results-spectral.json"),
    ):
        runs = json.loads((recovery / name).read_text())
        cyclic = [r for r in runs if r["truth_periodic"]]
        counts[label] = {
            "Cycles found": sum(r["found_periodic"] for r in cyclic),
            "Periods within 5 %": sum(r["period_recovered"] for r in cyclic),
            "Cycles invented": sum(
                r["found_periodic"] for r in runs if not r["truth_periodic"]
            ),
        }
    rows = [
        {"item": item, "period": label, "v": v}
        for label, found in counts.items()
        for item, v in found.items()
    ]
    _draw(
        slope,
        "recovery_slope",
        rows,
        title="Periodogram starts find the cycles the 2014 starts missed",
        subtitle="Forty series drawn from the grammar: ten with a cycle, thirty without",
        highlight={item: "Green" for item in counts[label]},
        width=640,
        height=440,
    )


def main() -> None:
    """Write every figure in both formats."""
    OUT.mkdir(exist_ok=True)
    x, y = benchmarks.load("01-airline")
    xs = np.asarray(x, float).reshape(len(np.ravel(y)), -1)
    for suffix in (".svg", ".pdf"):
        name = plot_data(xs, np.ravel(y), "airline passengers", OUT, "year", suffix)
        (OUT / name).rename(OUT / f"data_airline{suffix}")
    for series, label in (("01-airline", "airline"), ("06-internet", "internet")):
        xs, ys = benchmarks.load(series)
        path = search_path(benchmarks.published(series), xs, ys, RULE)
        for suffix in (".svg", ".pdf"):
            name = plot_bic(path, OUT, suffix)
            (OUT / name).rename(OUT / f"bic_{label}{suffix}")
    benchmark_figures()
    study_figures()


if __name__ == "__main__":
    main()
