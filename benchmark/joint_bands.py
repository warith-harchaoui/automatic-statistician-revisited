"""Bands that aim to hold a whole held-out tail.

What this module does
    A 90 % band aims to contain each held-out step nine times in ten. Over
    ten steps, a whole path leaves such a band far more often. This module
    widens a band by one factor per series, read off joint draws of the
    forecast, so that it aims at 90 % of whole paths. It also writes the
    section of ``RESULTS.md`` that counts the tails each method held and
    gives the width of its bands: a band wide enough holds any tail and
    says nothing.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Whole tails drawn to widen a band into a simultaneous one.
DRAWS = 500
LEVEL = 0.90
#: Smallest half-width, so that a band of no width divides nothing by zero.
TINY = 1e-12


def simultaneous_factor(
    draws: np.ndarray, centre: np.ndarray, half: np.ndarray, level: float = LEVEL
) -> float:
    """The smallest widening of a band that holds a share of whole paths.

    Parameters
    ----------
    draws : numpy.ndarray
        Joint draws of the tail, one path per row.
    centre, half : numpy.ndarray
        Middle and half-width of the band at each step.
    level : float, optional
        Share of the paths to hold whole.

    Returns
    -------
    float
        Factor to multiply ``half`` by.

    Raises
    ------
    ValueError
        When the draws do not have one value per step, or are not finite.
    """
    draws = np.asarray(draws, float)
    if draws.ndim != 2 or draws.shape[1] != len(centre):
        raise ValueError(f"joint draws have shape {draws.shape}")
    reach = np.max(np.abs(draws - centre) / np.maximum(half, TINY), axis=1)
    factor = float(np.quantile(reach, level))
    if not np.isfinite(factor):
        raise ValueError("the joint draws are not finite")
    return factor


def gaussian_paths(
    mean: np.ndarray, cov: np.ndarray, n: int = DRAWS, seed: int = 0
) -> np.ndarray:
    """Draw whole paths from a Gaussian forecast.

    Parameters
    ----------
    mean : numpy.ndarray
        Forecast at each step.
    cov : numpy.ndarray
        Joint covariance of the steps. Eigenvalues that rounding left below
        zero count as zero.
    n : int, optional
        Number of paths.
    seed : int, optional
        Seeds the draws.

    Returns
    -------
    numpy.ndarray
        One path per row.
    """
    values, vectors = np.linalg.eigh(cov)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    normal = np.random.default_rng(seed).standard_normal((n, len(mean)))
    return mean + normal @ root.T


def one_step_change(table: pd.DataFrame) -> pd.Series:
    """Mean absolute one-step change of each series' training part.

    Parameters
    ----------
    table : pandas.DataFrame
        Columns ``dataset, split, step, y``.

    Returns
    -------
    pandas.Series
        One scale per dataset, the unit of MASE and of the widths.
    """
    train = table[table["split"] == "train"].sort_values(["dataset", "step"])
    return train.groupby("dataset")["y"].apply(lambda y: y.diff().abs().mean())


def _readings(rows: pd.DataFrame) -> pd.DataFrame:
    """Reduce each series' band to the widening it needed and its width.

    Parameters
    ----------
    rows : pandas.DataFrame
        One method's rows with bounds: ``dataset, actual, lower, upper``.

    Returns
    -------
    pandas.DataFrame
        Per dataset, ``needed``, the largest distance to the centre in
        half-widths; ``width``, the mean width over the tail.
    """
    centre = (rows["lower"] + rows["upper"]) / 2
    half = (rows["upper"] - rows["lower"]) / 2
    # A band of no width gives 0/0 on an exact hit, which needs no widening.
    needed = ((rows["actual"] - centre).abs() / half).fillna(0.0)
    grouped = pd.DataFrame(
        {"dataset": rows["dataset"], "needed": needed, "width": 2 * half}
    ).groupby("dataset")
    return grouped.agg({"needed": "max", "width": "mean"})


def whole_tails(
    interval: pd.DataFrame, records: dict[str, dict], scale: pd.Series
) -> list[str]:
    """The RESULTS.md section on bands that hold a whole held-out tail.

    Parameters
    ----------
    interval : pandas.DataFrame
        Rows with bounds: ``method, dataset, actual, lower, upper``.
    records : dict
        Method to its JSON record: ``band``, the probability its bounds
        enclose at each step; ``posterior``, per series the widening of a
        simultaneous band, for a method that draws whole paths.
    scale : pandas.Series
        Per dataset, the unit of the widths (:func:`one_step_change`).

    Returns
    -------
    list of str
        Markdown lines, ending with a blank one.
    """
    rows = []
    for name, part in interval.groupby("method"):
        tail = _readings(part)
        width = tail["width"] / scale.reindex(tail.index)
        record = records.get(name, {})
        posterior = record.get("posterior", {})
        widened = pd.Series(
            [posterior.get(s, {}).get("simultaneous_factor") for s in tail.index],
            index=tail.index,
            dtype=float,
        )
        joint = " | "
        if not widened.isna().any():
            held = int((tail["needed"] <= widened).sum())
            joint = f"{held} of {len(tail)} | {(width * widened).median():.1f}"
        band = record.get("band", LEVEL)
        label = (
            name if abs(band - LEVEL) < 1e-9 else f"{name} ({band * 100:.0f} % band)"
        )
        inside = int((tail["needed"] <= 1).sum())
        rows.append((-inside, label, len(tail), width.median(), joint))
    return [
        "## Whole tails",
        "",
        "A 90 % band aims to contain each held-out step nine times in ten, which",
        "says little about a whole tail. The first count is the number of series",
        "whose every step is inside the band. A simultaneous band aims at 90 % of",
        "whole tails: the same band widened by one factor per series, read off",
        "joint draws of the forecast before the tail is seen. Only a method whose",
        "run recorded such draws has one.",
        "",
        "The width of a band is its mean over the tail divided by the mean",
        "absolute one-step change of the training part, the unit of MASE, then",
        "the median over the series. Of two bands that hold as many tails, the",
        "narrower one says more.",
        "",
        "| method | whole tails inside the band | width "
        "| inside the simultaneous band | width |",
        "|---|---|---|---|---|",
        *(
            f"| {label} | {-held} of {n} | {width:.1f} | {joint} |"
            for held, label, n, width, joint in sorted(rows)
        ),
        "",
    ]
