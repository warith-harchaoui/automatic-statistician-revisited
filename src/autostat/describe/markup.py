"""Text and numbers as a report shows them, in Markdown or in LaTeX.

What this module does
    It escapes plain text for a Markdown line or a LaTeX paragraph, formats
    p-values, decides which of them a report flags in bold (Holm's
    correction over every statistic of the model) and renders a table in
    either format.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import re

from ..checking import ComponentCheck

_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


#: The statistics a report weighs, in table order. MMD is shown, never
#: weighed: on series drawn from the model itself it rejects almost every
#: time (``doc/research/checking``).
_WEIGHED = ("qq_max", "qq_min", "acf_min", "acf_min_loc", "pxx_max", "pxx_max_loc")


def _flagged(checks: list[ComponentCheck], level: float = 0.05) -> set[tuple[int, str]]:
    """The p-values still small once every statistic of the model is counted.

    The original bolded any p-value below 0.05: with six statistics per
    component and several components, some fall below it by chance alone.
    Holm's step-down correction over all of them holds the chance of any
    false flag to ``level``.

    Parameters
    ----------
    checks : list of ComponentCheck
        One per component.
    level : float, optional
        Family-wise error rate.

    Returns
    -------
    set of (int, str)
        Component index and statistic name of each flagged p-value.
    """
    tests = sorted(
        (getattr(c, name), i, name) for i, c in enumerate(checks) for name in _WEIGHED
    )
    flagged: set[tuple[int, str]] = set()
    for rank, (value, i, name) in enumerate(tests):
        if not value * (len(tests) - rank) < level:
            break
        flagged.add((i, name))
    return flagged


def _p(value: float, latex: bool = False, bold: bool = False) -> str:
    """Format a p-value, bold when it is flagged.

    Parameters
    ----------
    value : float
        A p-value.
    latex : bool, optional
        Bold in LaTeX rather than in Markdown.
    bold : bool, optional
        Flagged by :func:`_flagged`.

    Returns
    -------
    str
        Markdown, or LaTeX when ``latex``.
    """
    text = f"{value:.3f}"
    if not bold:
        return text
    return rf"\textbf{{{text}}}" if latex else f"**{text}**"


def tex(text: str) -> str:
    """Escape the characters LaTeX reads as commands.

    Parameters
    ----------
    text : str
        Plain text.

    Returns
    -------
    str
        The same text, safe in a LaTeX paragraph.
    """
    return "".join(_TEX_SPECIAL.get(c, c) for c in text)


def md(text: str) -> str:
    """Escape text for one line of Markdown.

    Line breaks become spaces, so a name cannot open a new block; every
    character Markdown or HTML reads as markup is escaped.

    Parameters
    ----------
    text : str
        Plain text, e.g. a dataset name.

    Returns
    -------
    str
        The same text, shown literally in a Markdown paragraph or heading.
    """
    # Mid-line, only these open markup: a link or an image, emphasis, code,
    # a table cell, an HTML tag or entity.
    line = " ".join(text.split())
    return re.sub(r"([\\`*_\[\]<>!|&])", r"\\\1", line)


def _table(
    header: list[str], rows: list[tuple[str, ...]], latex: bool, wide: int
) -> list[str]:
    """Render a table in Markdown or LaTeX.

    Parameters
    ----------
    header : list of str
        Column titles.
    rows : list of tuple of str
        Cells, as plain text.
    latex : bool
        LaTeX rather than Markdown.
    wide : int
        Index of the column that wraps (LaTeX), the one holding long text.

    Returns
    -------
    list of str
        Lines.
    """
    if not latex:
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(row) + " |" for row in rows]
        return lines
    spec = "".join(
        r"p{0.36\linewidth}" if i == wide else "l" for i in range(len(header))
    )
    lines = [
        r"\begin{center}\footnotesize",
        rf"\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        " & ".join(tex(h) for h in header) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(tex(c) for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    return lines
