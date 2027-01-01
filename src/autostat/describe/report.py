"""The report: a fitted model decomposed, described, checked and written.

What this module does
    :func:`describe` runs the whole pipeline on a fitted model. It
    decomposes it (:mod:`autostat.describe.decompose`), writes each
    component in English (:mod:`autostat.describe.translate`), checks each
    against its prior (:mod:`autostat.checking`) then returns a
    :class:`Report`. :meth:`Report.write` writes that report in Markdown or
    LaTeX with its figures, compiled to PDF on request.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import kernels as ff
from ..checking import ComponentCheck, check_model
from ..formula import Formula, formula
from ..model import GPModel
from ..stopping import SearchPath, findings
from .compilers import (
    compile_latex,
    compile_markdown,
)
from .decompose import (
    component_stats,
    components,
    order_by_mae,
)
from .markup import _WEIGHED, _flagged, _p, _table, md, tex
from .plots import _plot, plot_bic, plot_data
from .translate import (
    Description,
    translate_component,
)

REPORT_FORMATS = ("markdown", "latex")


#: Who signs a generated report. The project's author is Warith Harchaoui;
#: a report is the work of the method, the tool and those who guide them.
REPORT_AUTHOR = "Some Math empowered by some AI guided by some researchers"


@dataclass
class Report:
    """The decomposition, its statistics, its description and its checks.

    Parameters
    ----------
    name : str
        Dataset name.
    model : GPModel
        The simplified model described.
    parts : list of Kernel
        Its components.
    order : dict
        Output of :func:`order_by_mae`.
    stats : list of dict
        Output of :func:`component_stats`, in report order.
    texts : list of tuple
        Summary, description and extrapolation per component, in report order.
    checks : list of ComponentCheck, optional
        Model checks in report order, when computed.
    figures : list of str
        Figure file names relative to the report, from the last
        :meth:`write`.
    selected_by : str
        Opening words of the executive summary, before the structure.
    x, y : numpy.ndarray, optional
        The data, kept so that :meth:`write` can draw the figures.
    unit : str
        ``"year"`` or ``""``, as :func:`describe`.
    path : SearchPath, optional
        The search's winners level by level, for the stopping study.
    data_figure, bic_figure : str, optional
        The data alone and the BIC per level, from the last :meth:`write`.
    symbolic : bool
        Look for formulas for smooth components with PySR.
    written : Formula, optional
        The formula, kept once computed: symbolic regression is slow and
        both formats show the same one.
    """

    name: str
    model: GPModel
    parts: list[ff.Kernel]
    order: dict[str, Any]
    stats: list[dict[str, float]]
    texts: list[Description]
    checks: list[ComponentCheck] | None = None
    figures: list[str] = field(default_factory=list)
    selected_by: str = "The structure search selected"
    x: np.ndarray | None = field(default=None, repr=False)
    y: np.ndarray | None = field(default=None, repr=False)
    unit: str = "year"
    path: SearchPath | None = None
    data_figure: str | None = None
    bic_figure: str | None = None
    symbolic: bool = False
    written: Formula | None = field(default=None, repr=False)

    def write(
        self,
        out_dir: str | Path,
        report_format: str = "markdown",
        pdf: bool = True,
    ) -> Path:
        """Write the report, its figures and, on request, its PDF.

        Parameters
        ----------
        out_dir : str or pathlib.Path
            Destination directory, created if needed.
        report_format : {"markdown", "latex"}, optional
            ``"markdown"`` writes ``report.md`` with SVG figures and compiles
            it with md2star; ``"latex"`` writes ``report.tex`` with PDF
            figures and compiles it with ``latexmk``.
        pdf : bool, optional
            Compile ``report.pdf``. A missing compiler is a warning, not an
            error: the source is written either way.

        Returns
        -------
        pathlib.Path
            The report's source file.

        Raises
        ------
        ValueError
            On an unknown format, or when the data were not kept.
        """
        if report_format not in REPORT_FORMATS:
            raise ValueError(
                f"report_format must be one of {REPORT_FORMATS}, not {report_format!r}"
            )
        if self.x is None or self.y is None:
            raise ValueError("the report keeps no data to draw its figures from")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        latex = report_format == "latex"
        self.figures = _plot(
            self.model,
            self.parts,
            self.order["order"],
            self.x,
            self.y,
            out,
            self.unit,
            ".pdf" if latex else ".svg",
        )
        suffix = ".pdf" if latex else ".svg"
        self.data_figure = plot_data(self.x, self.y, self.name, out, self.unit, suffix)
        # A curve needs two levels at least; one point says nothing.
        self.bic_figure = (
            plot_bic(self.path, out, suffix)
            if self.path is not None and len(self.path.steps) > 1
            else None
        )
        source = out / ("report.tex" if latex else "report.md")
        source.write_text(self.latex() if latex else self.markdown())
        if pdf:
            (compile_latex if latex else compile_markdown)(source)
        return source

    def markdown(self) -> str:
        """Render the report as Markdown.

        Returns
        -------
        str
            The document.
        """
        n = len(self.parts)
        plural = "s" if n != 1 else ""
        lines = [
            "---",
            f'author: "{REPORT_AUTHOR}"',
            "---",
            "",
            f"# An automatic report for the dataset: {md(self.name)}",
            "",
            "*Produced by `autostat` (automatic-statistician-revisited), a Python 3 "
            "port of the Automatic Bayesian Covariance Discovery system of Lloyd et "
            "al. (AAAI 2014).*",
            "",
        ]
        if self.data_figure:
            lines += [f"![The data]({self.data_figure})", ""]
        lines += [
            "## Executive summary",
            "",
            f"{self.selected_by} `{self.model.kernel.structure()}` "
            f"(Bayesian information criterion {self.model.bic:.1f}; negative log "
            f"likelihood {self.model.nll:.1f} on {self.model.ndata} points). It "
            f"decomposes into {n} additive component{plural}, listed by how much "
            "each reduces extrapolation error:",
            "",
        ]
        lines += [f"{i + 1}. {t[0]}." for i, t in enumerate(self.texts)]
        lines += [
            "",
            "| # | R² cumulative (%) | Residual variance explained (%) | "
            "Cross-validated MAE | MAE reduction (%) |",
            "|---|---|---|---|---|",
            f"| data | | | {self.order['mav_data']:.3g} | |",
        ]
        for i, s in enumerate(self.stats):
            lines.append(
                f"| {i + 1} | {s['cum_var']:.1f} | {s['cum_resid_var']:.1f} | "
                f"{self.order['maes'][i]:.3g} | {self.order['mae_reductions'][i]:.1f} |"
            )
        lines += ["", "MAE: mean absolute error over ten contiguous held-out blocks."]
        lines += self._formula_lines(latex=False)
        lines += self._path_lines(latex=False)
        if self.figures:
            lines += ["", f"![Data and full posterior]({self.figures[0]})"]
        lines += ["", "## Detailed discussion of the components", ""]
        for i, (summary, desc, extrap) in enumerate(self.texts):
            s = self.stats[i]
            lines += [f"### Component {i + 1}: {summary}", ""]
            lines += [". ".join(desc) + ".", ""]
            lines += [
                f"This component explains {s['var_explained']:.1f}% of the data's "
                f"variance on its own; with the components above it, "
                f"{s['cum_var']:.1f}%. Adding it changes the cross-validated MAE by "
                f"{-self.order['mae_reductions'][i]:.1f}%.",
                "",
                "*Extrapolation.* " + ". ".join(extrap) + ".",
                "",
            ]
            if len(self.figures) > i + 1:
                lines += [f"![Component {i + 1}]({self.figures[i + 1]})", ""]
        lines += self._checking_lines()
        return "\n".join(lines)

    def latex(self) -> str:
        """Render the report as a LaTeX document.

        The sections, sentences and tables are those of :meth:`markdown`;
        the figures are the PDF files of the last :meth:`write`.

        Returns
        -------
        str
            The document.
        """
        n = len(self.parts)
        plural = "s" if n != 1 else ""
        lines = [
            r"\documentclass[11pt,a4paper]{article}",
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{lmodern}",
            r"\usepackage[margin=2.5cm]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{caption}",
            r"\usepackage{float}",
            r"\usepackage{amsmath}",
            r"\usepackage{breqn}",
            r"\usepackage[hidelinks]{hyperref}",
            "",
            rf"\title{{An automatic report for the dataset: {tex(self.name)}}}",
            rf"\author{{{REPORT_AUTHOR}}}",
            rf"\date{{{dt.date.today():%d %B %Y}}}",
            "",
            r"\begin{document}",
            r"\maketitle",
            "",
            r"\noindent\emph{Produced by \texttt{autostat}, a Python 3 port of the "
            r"Automatic Bayesian Covariance Discovery system of Lloyd et al. "
            r"(AAAI 2014).}",
            "",
            *(
                self._latex_figure(self.data_figure, "The data")
                if self.data_figure
                else []
            ),
            "",
            r"\section*{Executive summary}",
            "",
            f"{tex(self.selected_by)} "
            rf"\texttt{{{tex(self.model.kernel.structure())}}} "
            f"(Bayesian information criterion {self.model.bic:.1f}; negative log "
            f"likelihood {self.model.nll:.1f} on {self.model.ndata} points). It "
            f"decomposes into {n} additive component{plural}, listed by how much "
            "each reduces extrapolation error:",
            r"\begin{enumerate}",
        ]
        lines += [rf"  \item {tex(t[0])}." for t in self.texts]
        lines += [
            r"\end{enumerate}",
            "",
            r"\begin{center}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"\# & $R^2$ cumulative (\%) & Residual variance explained (\%) & "
            r"CV MAE & MAE reduction (\%) \\",
            r"\midrule",
            rf"data & & & {self.order['mav_data']:.3g} & \\",
        ]
        for i, s in enumerate(self.stats):
            lines.append(
                f"{i + 1} & {s['cum_var']:.1f} & {s['cum_resid_var']:.1f} & "
                f"{self.order['maes'][i]:.3g} & "
                rf"{self.order['mae_reductions'][i]:.1f} \\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{center}",
            "",
            "MAE: mean absolute error over ten contiguous held-out blocks; CV: "
            "cross-validated.",
        ]
        lines += self._formula_lines(latex=True)
        lines += self._path_lines(latex=True)
        if self.figures:
            lines += self._latex_figure(self.figures[0], "Data and full posterior")
        lines += ["", r"\section*{Detailed discussion of the components}", ""]
        for i, (summary, desc, extrap) in enumerate(self.texts):
            s = self.stats[i]
            lines += [
                rf"\subsection*{{Component {i + 1}: {tex(summary)}}}",
                "",
                tex(". ".join(desc)) + ".",
                "",
                f"This component explains {s['var_explained']:.1f}\\% of the data's "
                f"variance on its own; with the components above it, "
                f"{s['cum_var']:.1f}\\%. Adding it changes the cross-validated MAE "
                f"by {-self.order['mae_reductions'][i]:.1f}\\%.",
                "",
                r"\emph{Extrapolation.} " + tex(". ".join(extrap)) + ".",
            ]
            if len(self.figures) > i + 1:
                lines += self._latex_figure(self.figures[i + 1], f"Component {i + 1}")
        lines += self._latex_checking_lines()
        lines += ["", r"\end{document}", ""]
        return "\n".join(lines)

    @staticmethod
    def _latex_figure(path: str, caption: str) -> list[str]:
        """Render one full-width figure with its caption.

        Parameters
        ----------
        path : str
            Figure file, relative to the report.
        caption : str
            Caption text.

        Returns
        -------
        list of str
            LaTeX lines.
        """
        return [
            "",
            r"\begin{figure}[H]",
            r"\centering",
            rf"\includegraphics[width=\linewidth]{{{path}}}",
            rf"\caption*{{{tex(caption)}}}",
            r"\end{figure}",
        ]

    def _latex_checking_lines(self) -> list[str]:
        """Render the model-checking section in LaTeX.

        Returns
        -------
        list of str
            LaTeX lines.
        """
        lines = ["", r"\section*{Model checking}", ""]
        if not self.checks:
            return [
                *lines,
                r"Not computed for this report (\texttt{describe(..., check=False)}).",
            ]
        lines += [
            "Each statistic compares draws of a component's posterior with draws "
            "of its prior. A small p-value points at a property of the data that "
            "the component's prior does not reproduce. Bold marks one still below "
            "0.05 after Holm's correction over every statistic of the model.",
            "",
            "The MMD column is shown as the 2014 system computed it, never in "
            "bold: on series drawn from the model itself it falls below 0.05 on "
            r"88 to 100 \% of them (\texttt{doc/research/checking}).",
            "",
            r"\begin{center}",
            r"\begin{tabular}{lrrrrrrr}",
            r"\toprule",
            r"\# & QQ max & QQ min & ACF min & ACF min lag & Pgram max & "
            r"Pgram peak & MMD \\",
            r"\midrule",
        ]
        flagged = _flagged(self.checks)
        for i, c in enumerate(self.checks):
            values = " & ".join(
                [
                    *(
                        _p(getattr(c, name), latex=True, bold=(i, name) in flagged)
                        for name in _WEIGHED
                    ),
                    _p(c.mmd, latex=True),
                ]
            )
            lines.append(rf"{i + 1} & {values} \\")
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{center}",
            "",
            "QQ: quantile-quantile gaps. ACF: autocorrelation function. Pgram: "
            "periodogram. MMD: maximum mean discrepancy two-sample test.",
        ]
        return lines

    def formula(self) -> Formula:
        """Write the model the search kept as a formula with its fitted values.

        Returns
        -------
        Formula
            See :func:`autostat.formula.formula`.

        Raises
        ------
        ValueError
            When the report keeps no data.
        """
        if self.x is None or self.y is None:
            raise ValueError("the report keeps no data to read the formula from")
        if self.written is None:
            self.written = formula(
                self.model,
                self.parts,
                self.order["order"],
                self.x,
                self.y,
                self.unit,
                self.symbolic,
            )
        return self.written

    def _formula_lines(self, latex: bool) -> list[str]:
        """Render the formula section, in Markdown or in LaTeX.

        Parameters
        ----------
        latex : bool
            LaTeX rather than Markdown.

        Returns
        -------
        list of str
            Lines.
        """
        if self.x is None or self.y is None:
            return []
        f = self.formula()

        def show(equation: str) -> list[str]:
            """Display one equation.

            Parameters
            ----------
            equation : str
                LaTeX math.

            Returns
            -------
            list of str
                Lines.
            """
            if latex:
                return [r"\begin{dmath*}", equation, r"\end{dmath*}"]
            return ["", f"$${equation}$$"]

        unit = "years" if f.unit == "year" else "the input's unit"
        heading = r"\section*{The formula found}" if latex else "## The formula found"
        lines = [
            "",
            heading,
            "",
            "The structure search is a symbolic regression: it searches a grammar of "
            "expressions over kernels and keeps the one with the lowest Bayesian "
            "information criterion. This is the expression it kept, with every fitted "
            f"parameter in place; $t$ is in {unit}.",
        ]
        lines += show(f.model)
        lines += ["", "Each component is a Gaussian process with its own covariance:"]
        for law in f.laws:
            lines += show(law)
        if f.noise:
            lines += show(f.noise)
        if f.switches:
            lines += ["", "The changes of regime weigh the components with:"]
            for definition in f.switches:
                lines += show(definition)
        explicit = [e for e in f.explicit if e]
        if explicit:
            lines += [
                "",
                "These components have a closed form, read from their posterior mean:",
            ]
            for equation in explicit:
                lines += show(equation)
            if any(r"\approx" in equation for equation in explicit):
                lines += [
                    "",
                    "A periodic kernel is exactly a sum of cosines, so a periodic "
                    "component is a Fourier series in its period; it is written up to "
                    "the harmonic after which the rest weighs less than 0.1 % of the "
                    "component, hence the approximate sign.",
                ]
        if len(explicit) < len(f.laws):
            lines += [
                "",
                "The other components are smooth, quasi-periodic or noise without a "
                "short formula: a draw from "
                "such a process has no finite closed form; its covariance above is the "
                "formula.",
            ]
        rows = [
            (
                str(i + 1),
                self.texts[i][0],
                note or "none: the covariance is the formula",
            )
            for i, note in enumerate(f.notes)
        ]
        lines += ["", "Closed form of each component:", ""]
        lines += _table(["#", "component", "closed form"], rows, latex, wide=1)
        return lines

    def _path_lines(self, latex: bool) -> list[str]:
        """Render the search path and the stopping study.

        Parameters
        ----------
        latex : bool
            LaTeX rather than Markdown.

        Returns
        -------
        list of str
            Lines; none when the report has no search path.
        """
        if self.path is None:
            return []
        kept = self.path.kept
        heading = (
            r"\section*{Search path and stopping criterion}"
            if latex
            else "## Search path and stopping criterion"
        )
        lines = [
            "",
            heading,
            "",
            "The 2014 configuration searches a fixed number of levels and keeps the "
            "lowest BIC; it has no stopping rule. The table follows the winner of "
            "each level. A change of structure adds or removes terms; a level that "
            "keeps the structure only refits its parameters. BIC differences read "
            "on the scale of Kass and Raftery (1995): under 2 barely worth "
            "mentioning, 2 to 6 positive, 6 to 10 strong, over 10 very strong.",
        ]
        rows = []
        previous = None
        for step in self.path.steps:
            change = "" if previous is None else f"{step.bic - previous:+.1f}"
            mark = " (kept)" if step.level == kept.level else ""
            rows.append(
                (
                    f"{step.level}{mark}",
                    f"{step.bic:.1f}",
                    change,
                    step.structure,
                    str(step.components),
                    str(step.closed_forms),
                    str(step.parameters),
                )
            )
            previous = step.bic
        lines += [""]
        lines += _table(
            [
                "level",
                "BIC",
                "change",
                "structure",
                "components",
                "closed",
                "params",
            ],
            rows,
            latex,
            wide=3,
        )
        if self.bic_figure:
            if latex:
                lines += self._latex_figure(self.bic_figure, "BIC per search level")
            else:
                lines += ["", f"![BIC per search level]({self.bic_figure})"]
        elif len(self.path.steps) == 1:
            lines += ["", "One level was searched: there is no BIC curve to draw."]
        weights = self.path.plausibility()
        shown = [w for w in weights if w.weight >= 0.001]
        lines += [
            "",
            "Posterior weight of each structure met, exp(-BIC/2) normalised under "
            "a flat prior, after the Bayesian machine scientist (Guimerà et al., "
            "2020): where the search keeps one structure, the weights say how "
            "much the data prefer it to the others."
            + (
                f" The {len(weights) - len(shown)} structure(s) under 0.001 are "
                "left out."
                if len(shown) < len(weights)
                else ""
            ),
            "",
        ]
        lines += _table(
            ["structure", "lowest BIC", "weight"],
            [(w.structure, f"{w.bic:.1f}", f"{w.weight:.3f}") for w in shown],
            latex,
            wide=0,
        )
        sentences = findings(self.path, self.model.ndata)
        if latex:
            lines += ["", r"\begin{itemize}"]
            lines += [rf"\item {tex(sentence)}" for sentence in sentences]
            lines += [r"\end{itemize}"]
        else:
            lines += [""] + [f"- {sentence}" for sentence in sentences]
        return lines

    def _checking_lines(self) -> list[str]:
        """Render the model-checking section.

        Returns
        -------
        list of str
            Markdown lines.
        """
        lines = ["## Model checking", ""]
        if not self.checks:
            lines += [
                "Not computed for this report (`describe(..., check=False)`).",
                "",
            ]
            return lines
        lines += [
            "Each statistic compares draws of a component's posterior with draws "
            "of its prior. A small p-value points at a property of the data that "
            "the component's prior does not reproduce. Bold marks one still below "
            "0.05 after Holm's correction over every statistic of the model.",
            "",
            "The MMD column is shown as the 2014 system computed it, never in "
            "bold: on series drawn from the model itself it falls below 0.05 on "
            "88 to 100 % of them (`doc/research/checking`).",
            "",
            "| # | QQ max | QQ min | ACF min | ACF min lag | Periodogram max | "
            "Periodogram peak | MMD |",
            "|---|---|---|---|---|---|---|---|",
        ]
        flagged = _flagged(self.checks)
        for i, c in enumerate(self.checks):
            values = " | ".join(
                [
                    *(
                        _p(getattr(c, name), bold=(i, name) in flagged)
                        for name in _WEIGHED
                    ),
                    _p(c.mmd),
                ]
            )
            lines.append(f"| {i + 1} | {values} |")
        lines += [
            "",
            "QQ: quantile-quantile gaps. ACF: autocorrelation function. MMD: "
            "maximum mean discrepancy two-sample test.",
            "",
        ]
        return lines


def describe(
    model: GPModel,
    x: Any,
    y: Any,
    name: str = "data",
    unit: str = "year",
    out_dir: str | Path | None = None,
    check: bool = True,
    seed: int = 0,
    selected_by: str = "The structure search selected",
    report_format: str = "markdown",
    pdf: bool = True,
    path: SearchPath | None = None,
    symbolic: bool = False,
) -> Report:
    """Decompose, describe and check a fitted model; optionally write the report.

    Parameters
    ----------
    model : GPModel
        Fitted, e.g. ``search(...).best``.
    x, y : array_like
        The data it was fitted to.
    name : str, optional
        Dataset name for the title.
    unit : str, optional
        ``"year"`` (inputs in decimal years) or ``""`` (no unit).
    out_dir : str or pathlib.Path, optional
        When given, the report and its figures are written there.
    check : bool, optional
        Compute the model-checking p-values (slower).
    seed : int, optional
        Seeds the model-checking draws.
    selected_by : str, optional
        Opening words of the executive summary, before the structure.
    report_format : {"markdown", "latex"}, optional
        See :meth:`Report.write`.
    pdf : bool, optional
        Compile the report to ``report.pdf``; see :meth:`Report.write`.
    path : SearchPath, optional
        The search's winners level by level
        (:func:`autostat.stopping.search_path`), for the stopping study.
    symbolic : bool, optional
        Look for a formula for each smooth component with PySR (optional
        dependency, a few seconds to a minute per component).

    Returns
    -------
    Report
        Everything computed.
    """
    ys = np.asarray(y, float).ravel()
    xs = np.asarray(x, float).reshape(len(ys), -1)
    model = model.simplified()
    parts = components(model)
    order = order_by_mae(model, parts, xs, ys)
    measured = component_stats(model, parts, order["order"], xs, ys)
    texts = [
        translate_component(parts[j], xs[:, 0], s["monotonic"], s["gradient"], unit)
        for j, s in zip(order["order"], measured, strict=True)
    ]
    ordered = [parts[j] for j in order["order"]]
    checks = check_model(model, ordered, xs, ys, seed=seed) if check else None
    report = Report(
        name,
        model,
        parts,
        order,
        measured,
        texts,
        checks,
        selected_by=selected_by,
        x=xs,
        y=ys,
        unit=unit,
        path=path,
        symbolic=symbolic,
    )
    if out_dir is not None:
        report.write(out_dir, report_format, pdf)
    return report
