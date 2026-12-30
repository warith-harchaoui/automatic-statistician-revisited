"""Static report figures, written as SVG or PDF with no dependency beyond numpy.

What this package does
    It draws the five kinds of figure the reports and the technical report
    need: a Gaussian-process posterior (or the data alone), a loss curve with
    its best epoch, a lollipop chart, a forest plot on a log axis and a slope
    chart. Each kind writes ``.svg`` or ``.pdf`` after the suffix of the path
    it is given. The PDF is vector, set in the standard Helvetica and Courier
    fonts every PDF reader carries, so no converter is needed.

Why it exists
    The figures used to come from ``sprezzature-figures``, a package with no
    public release: the repository could not be installed anywhere else. The
    kinds used here were ported from it, static and light only, with no
    interactivity and no embedded fonts.

Origin
    Ported from sprezzature-figures (``make_gaussian-process.py``,
    ``make_loss-curve.py``, ``make_lollipop.py``, ``make_forest.py``,
    ``make_slope.py`` and their helpers), Copyright (c) 2025-2026, Warith
    Harchaoui, BSD 3-Clause licence, the licence of this repository.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from autostat.figures.forest import forest
from autostat.figures.gaussian_process import gaussian_process
from autostat.figures.lollipop import lollipop
from autostat.figures.loss_curve import loss_curve
from autostat.figures.slope import slope

__all__ = ["forest", "gaussian_process", "lollipop", "loss_curve", "slope"]
