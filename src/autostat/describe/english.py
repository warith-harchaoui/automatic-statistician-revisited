"""English for quantities: durations, dates, input regions, periodic shapes.

What this module does
    It writes a duration in its most readable unit, a point of the input
    axis as a date when inputs are years, a region of the input axis with
    its preposition and the shape of a periodic kernel within one period.
    The sentences of :mod:`autostat.describe.translate` are built from
    these phrases.

Provenance
    The unit rules are those of ``translation.py`` (Python 2) in
    ``github.com/jamesrobertlloyd/gpss-research``.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

from .. import kernels as ff

POLY_NAMES = ["linear", "quadratic", "cubic", "quartic", "quintic"]


ORDINALS = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
]


MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


#: Seconds in the original's year, which ignored leap days.
SECONDS_PER_YEAR = 365.0 * 24 * 3600


def english_length(val: float, unit: str) -> str:
    """Write a duration in the most readable unit.

    Parameters
    ----------
    val : float
        Duration in input units.
    unit : str
        ``"year"`` for decimal years, anything else for unitless inputs.

    Returns
    -------
    str
        E.g. ``"8.1 months"``.
    """
    if unit != "year":
        return f"{val:g}"
    steps = (
        (0.75, 1, "years"),
        (2 / 12, 12, "months"),
        (2 / 52, 52, "weeks"),
        (2 / 365, 365, "days"),
        (2 / (24 * 365), 24 * 365, "hours"),
        (2 / (60 * 24 * 365), 60 * 24 * 365, "minutes"),
    )
    for limit, scale, name in steps:
        if val > limit:
            return f"{val * scale:0.1f} {name}"
    return f"{val * 3600 * 24 * 365:0.1f} seconds"


def english_point(val: float, unit: str, x: np.ndarray) -> str:
    """Write a point in time at a precision suited to the data's span.

    Parameters
    ----------
    val : float
        Position in input units.
    unit : str
        ``"year"`` or unitless.
    x : numpy.ndarray
        All inputs, to measure the span.

    Returns
    -------
    str
        A year, a month, a day or a time.
    """
    if unit != "year":
        return f"{val:g}"
    span = float(np.ptp(x))
    t = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=(val - 1970) * SECONDS_PER_YEAR)
    if span > 20:
        return f"{t.year:4d}"
    if span > 2:
        return f"{MONTHS[t.month - 1]} {t.year:4d}"
    if span > 2 / 12:
        return f"{t.day:02d} {MONTHS[t.month - 1]} {t.year:4d}"
    return f"{t:%H:%M:%S} {t.day:02d} {MONTHS[t.month - 1]} {t.year:4d}"


def _within_period(k: ff.PeriodicKernel, unit: str) -> str:
    """Describe the shape of a periodic kernel within one period.

    Parameters
    ----------
    k : PeriodicKernel
        Fitted periodic kernel.
    unit : str
        Input unit.

    Returns
    -------
    str
        One sentence.
    """
    if k.lengthscale > 2:
        return (
            "The shape of this function within each period is very smooth and "
            "resembles a sinusoid"
        )
    # The original's approximate conversion to a lengthscale in input units.
    per_lengthscale = 0.5 * math.exp(k.lengthscale + k.period) / math.pi
    return (
        "The shape of this function within each period has a typical lengthscale of "
        + english_length(per_lengthscale, unit)
    )


def _interval(interval: tuple[float, float], unit: str, x: np.ndarray) -> str:
    """Write a region of the input axis with its preposition.

    Parameters
    ----------
    interval : tuple of float
        Lower and upper bound; infinite ends are open.
    unit : str
        Input unit.
    x : numpy.ndarray
        Inputs.

    Returns
    -------
    str
        E.g. ``"from Feb 1974 onwards"``.
    """
    lo, hi = interval
    if lo == -math.inf and hi == math.inf:
        return "to the entire input domain"
    if lo == -math.inf:
        return f"until {english_point(hi, unit, x)}"
    if hi == math.inf:
        return f"from {english_point(lo, unit, x)} onwards"
    return f"from {english_point(lo, unit, x)} until {english_point(hi, unit, x)}"
