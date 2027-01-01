"""From a fitted kernel to a written report: decompose, measure, describe, check.

What this package does
    It splits a fitted model into additive components, orders them by how
    much each reduces extrapolation error, measures what each explains,
    describes each in English and optionally checks each against its prior.
    It writes a Markdown report with figures.

Why it exists as a separate package
    In the original this work lived in four files in two languages: the
    decomposition and statistics of ``component_stats_and_plots.m`` and
    ``order_by_mae_reduction.m`` (MATLAB), the model checking of
    ``checking_stats.m`` (MATLAB, ported in :mod:`autostat.checking`) and
    the natural-language rules of ``translation.py`` (Python 2).

How it is cut
    :mod:`~autostat.describe.decompose` splits and measures;
    :mod:`~autostat.describe.english` phrases durations, dates and regions;
    :mod:`~autostat.describe.translate` holds the sentence rules;
    :mod:`~autostat.describe.markup` escapes text, formats p-values and
    tables; :mod:`~autostat.describe.plots` draws the figures;
    :mod:`~autostat.describe.compilers` turns a report into a PDF;
    :mod:`~autostat.describe.report` holds :class:`Report` with
    :func:`describe`. Every name is re-exported here, private helpers the
    tests use included, so ``from autostat.describe import md`` works as it
    did when this was one module.

What it consumes
    A fitted :class:`autostat.model.GPModel` and the data it was fitted to.

What it produces
    A :class:`Report`. On request it writes the report in the format asked:
    ``report.md`` with SVG figures, compiled to ``report.pdf`` by md2star; or
    ``report.tex`` with PDF figures, compiled by ``latexmk`` as the original's
    LaTeX document was. The figures are drawn by :mod:`autostat.figures`.

The sentences
    They are the original's. The authors wrote them as a rule system over the
    kernel's structure and fitted parameters; rewording them would make this
    a different tool. Two typos (``conitnue``, ``eigth``) are corrected.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from .compilers import (
    COMPILE_TIMEOUT_SECONDS,
    LOCK_WAIT_SECONDS,
    compile_latex,
    compile_markdown,
)
from .compilers import _machine_lock as _machine_lock
from .compilers import _run as _run
from .decompose import (
    ENV_THRESH,
    component_stats,
    components,
    order_by_mae,
)
from .decompose import _contiguous_folds as _contiguous_folds
from .decompose import _sum as _sum
from .english import (
    MONTHS,
    ORDINALS,
    POLY_NAMES,
    SECONDS_PER_YEAR,
    english_length,
    english_point,
)
from .english import _interval as _interval
from .english import _within_period as _within_period
from .markup import _TEX_SPECIAL as _TEX_SPECIAL
from .markup import _WEIGHED as _WEIGHED
from .markup import _flagged as _flagged
from .markup import _p as _p
from .markup import _table as _table
from .markup import (
    md,
    tex,
)
from .plots import _plot as _plot
from .plots import (
    plot_bic,
    plot_data,
)
from .report import (
    REPORT_AUTHOR,
    REPORT_FORMATS,
    Report,
    describe,
)
from .translate import (
    ROUGH_GAMMA,
    Description,
    region_of_influence,
    translate_component,
    translate_product,
)
from .translate import _Census as _Census
from .translate import _census as _census
from .translate import _describe_many_periodic as _describe_many_periodic
from .translate import _describe_one_periodic as _describe_one_periodic
from .translate import _describe_smooth as _describe_smooth
from .translate import _is_off as _is_off
from .translate import _parametric_window as _parametric_window
from .translate import _translate_product as _translate_product

__all__ = [
    "COMPILE_TIMEOUT_SECONDS",
    "ENV_THRESH",
    "LOCK_WAIT_SECONDS",
    "MONTHS",
    "ORDINALS",
    "POLY_NAMES",
    "REPORT_AUTHOR",
    "REPORT_FORMATS",
    "ROUGH_GAMMA",
    "SECONDS_PER_YEAR",
    "Description",
    "Report",
    "compile_latex",
    "compile_markdown",
    "component_stats",
    "components",
    "describe",
    "english_length",
    "english_point",
    "md",
    "order_by_mae",
    "plot_bic",
    "plot_data",
    "region_of_influence",
    "tex",
    "translate_component",
    "translate_product",
]
