"""How often do the model checks reject a right model? Measured on known draws.

What this script does
    Draws series from a known Gaussian process, checks each with the model
    that generated it, then counts how often each statistic's p-value falls
    below 5 %. A calibrated check rejects a true model 5 % of the time.
    Two models, each checked two ways:

    * **known**: the generating parameters, untouched;
    * **refitted**: the same structure fitted to the draw, as a report does.

    Besides each statistic alone, the share of series with at least one
    p-value below 5 % among all of a model's statistics is counted raw, then
    after Holm's correction over them.

Usage
    ``python doc/research/checking/run.py`` writes ``results.json`` here;
    about half an hour on a laptop.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

from autostat import kernels as ff
from autostat.checking import check_model
from autostat.model import GPModel, fit

HERE = Path(__file__).resolve().parent
#: Series drawn per model and per way of checking it.
REPLICATES = 40
#: Draws per statistic, half the reports' 1,000: enough for a 5 % threshold.
SAMPLES = 500
POINTS = 100
LEVEL = 0.05


def se_wn() -> ff.Kernel:
    """A smooth function plus noise.

    Returns
    -------
    Kernel
        ``SE + WN``, lengthscale 1, signal 1, noise 0.3.
    """
    return ff.SumKernel(
        [ff.SqExpKernel(lengthscale=0.0, sf=0.0), ff.NoiseKernel(sf=math.log(0.3))]
    )


def per_wn() -> ff.Kernel:
    """A cycle plus noise.

    Returns
    -------
    Kernel
        ``Per + WN``, period 2 over ten units of time, noise 0.3.
    """
    return ff.SumKernel(
        [
            ff.PeriodicKernel(lengthscale=0.0, period=math.log(2.0), sf=0.0),
            ff.NoiseKernel(sf=math.log(0.3)),
        ]
    )


MODELS: dict[str, Callable[[], ff.Kernel]] = {"SE + WN": se_wn, "Per + WN": per_wn}


def holm_any(pvalues: list[float]) -> bool:
    """Whether Holm's correction rejects at least one of these hypotheses.

    Parameters
    ----------
    pvalues : list of float
        One per statistic.

    Returns
    -------
    bool
        True when the smallest p-value times their number is below the level.
    """
    return min(pvalues) * len(pvalues) < LEVEL


def replicate(kernel: ff.Kernel, seed: int, refit: bool) -> list[dict[str, float]]:
    """Draw one series from ``kernel`` and check it with its own structure.

    Parameters
    ----------
    kernel : Kernel
        The generating model, parameters set.
    seed : int
        Seeds the draw and the checks.
    refit : bool
        Fit the structure to the draw first, as a report does.

    Returns
    -------
    list of dict
        Per component, statistic to p-value.
    """
    x = np.linspace(0, 10, POINTS)[:, None]
    rng = np.random.default_rng(seed)
    cov = kernel(x) + 1e-10 * np.eye(POINTS)
    y = np.linalg.cholesky(cov) @ rng.standard_normal(POINTS)
    model = GPModel(kernel.copy())
    if refit:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fit(model, x, y, iters=100, subset=False)
    checks = check_model(model, model.kernel.operands, x, y, seed=seed, samples=SAMPLES)
    return [c.as_dict() for c in checks]


def summarise(runs: list[list[dict[str, float]]]) -> dict[str, float]:
    """Rejection rates of one model checked one way.

    Parameters
    ----------
    runs : list
        :func:`replicate` output, one per series.

    Returns
    -------
    dict
        ``component/statistic`` to its rejection rate, plus ``any raw`` and
        ``any Holm``: the share of series with a rejection among all the
        statistics, without then with Holm's correction.
    """
    rates: dict[str, float] = {}
    for c, component in enumerate(runs[0]):
        for name in component:
            values = np.array([run[c][name] for run in runs])
            rates[f"{c}/{name}"] = float(np.mean(values < LEVEL))
    flat = [[p for component in run for p in component.values()] for run in runs]
    without_mmd = [
        [p for component in run for k, p in component.items() if k != "mmd"]
        for run in runs
    ]
    rates["any raw"] = float(np.mean([min(ps) < LEVEL for ps in flat]))
    rates["any Holm"] = float(np.mean([holm_any(ps) for ps in flat]))
    rates["any Holm, MMD left out"] = float(
        np.mean([holm_any(ps) for ps in without_mmd])
    )
    return rates


def resampled_null(pairs: int = REPLICATES, n: int = POINTS) -> dict[str, float]:
    """How often the MMD test rejects two samples of one distribution.

    Both samples are independent standard normal points in two dimensions,
    first as drawn, then each resampled with replacement on its own, as
    :func:`autostat.checking.check_component` resamples them.

    Parameters
    ----------
    pairs : int, optional
        Pairs of samples.
    n : int, optional
        Points per sample.

    Returns
    -------
    dict
        Rejection rate below 5 % for ``as drawn`` and for ``each resampled``.
    """
    from autostat.checking import mmd_test

    rng = np.random.default_rng(0)
    drawn, resampled = [], []
    for _ in range(pairs):
        a, b = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
        drawn.append(mmd_test(a, b, rng, SAMPLES) < LEVEL)
        pick_a, pick_b = rng.integers(0, n, n), rng.integers(0, n, n)
        resampled.append(mmd_test(a[pick_a], b[pick_b], rng, SAMPLES) < LEVEL)
    return {
        "as drawn": float(np.mean(drawn)),
        "each resampled": float(np.mean(resampled)),
    }


def main() -> None:
    """Run every model both ways and write ``results.json``."""
    results: dict[str, dict[str, float]] = {"MMD, one distribution": resampled_null()}
    print(
        "MMD, one distribution",
        json.dumps(results["MMD, one distribution"]),
        flush=True,
    )
    for name, make in MODELS.items():
        for refit in (False, True):
            runs = [replicate(make(), seed, refit) for seed in range(REPLICATES)]
            key = f"{name}, {'refitted' if refit else 'known'}"
            results[key] = summarise(runs)
            print(key, json.dumps(results[key]), flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
