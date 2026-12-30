"""Text measurement and number formatting for the figures.

What this module does
    It measures a string set in Helvetica (regular or bold) or in a
    monospace face, wraps a sentence to a width and formats tick values.
    The widths are Adobe's metrics for the standard Helvetica fonts, in
    thousandths of the font size. Arial has the same widths, so the estimate
    holds for the SVG as rendered by a browser and for the PDF, which uses
    Helvetica itself.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

#: Printable ASCII, from the space (32) to the tilde (126).
_ASCII = "".join(chr(c) for c in range(32, 127))

#: Helvetica advance widths of :data:`_ASCII`, in thousandths of an em.
_REGULAR = (
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
)  # fmt: skip

#: Helvetica-Bold advance widths of :data:`_ASCII`, in thousandths of an em.
_BOLD = (
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611,
    975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556,
    333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611,
    611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
)  # fmt: skip

WIDTHS = {
    False: dict(zip(_ASCII, _REGULAR, strict=True)),
    True: dict(zip(_ASCII, _BOLD, strict=True)),
}
#: Width of a character outside printable ASCII (accented letters, dashes).
DEFAULT_WIDTH = 556
#: Width of every character of a monospace face, in thousandths of an em.
MONO_WIDTH = 600


def text_width(text: str, size: float, bold: bool = False, mono: bool = False) -> float:
    """Width of a string, in pixels.

    Parameters
    ----------
    text : str
        The string.
    size : float
        Font size in pixels.
    bold : bool, optional
        Helvetica-Bold rather than Helvetica.
    mono : bool, optional
        A monospace face; ``bold`` is then ignored.

    Returns
    -------
    float
        The advance width of the whole string.
    """
    if mono:
        return len(text) * MONO_WIDTH * size / 1000.0
    table = WIDTHS[bold]
    return sum(table.get(c, DEFAULT_WIDTH) for c in text) * size / 1000.0


def shorten(text: str, max_width: float, size: float, bold: bool = False) -> str:
    """Cut a label to ``max_width``, an ellipsis marking the cut.

    Parameters
    ----------
    text : str
        The label.
    max_width : float
        Widest the label may be, in pixels.
    size : float
        Font size in pixels.
    bold : bool, optional
        Measured in Helvetica-Bold.

    Returns
    -------
    str
        The label itself when it fits, else its longest fitting start
        followed by an ellipsis.
    """
    if text_width(text, size, bold) <= max_width:
        return text
    ellipsis = chr(0x2026)
    kept = text
    while kept and text_width(kept.rstrip() + ellipsis, size, bold) > max_width:
        kept = kept[:-1]
    return kept.rstrip() + ellipsis


def wrap(text: str, max_width: float, size: float, bold: bool = False) -> list[str]:
    """Break a sentence into lines no wider than ``max_width``.

    Parameters
    ----------
    text : str
        The sentence; an empty one gives no line.
    max_width : float
        Widest line, in pixels.
    size : float
        Font size in pixels.
    bold : bool, optional
        Measured in Helvetica-Bold.

    Returns
    -------
    list of str
        The lines. A single word wider than ``max_width`` keeps a line alone.
    """
    lines: list[str] = []
    for word in text.split():
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and text_width(candidate, size, bold) <= max_width:
            lines[-1] = candidate
        else:
            lines.append(word)
    return lines


def decimals_for(step: float) -> int:
    """How many decimals a tick label needs at this step.

    Parameters
    ----------
    step : float
        Distance between two ticks.

    Returns
    -------
    int
        The fewest decimals that write the step exactly, at most six.
    """
    for places in range(7):
        if abs(round(step, places) - step) <= 1e-9 * max(1.0, abs(step)):
            return places
    return 6


def tick_label(value: float, step: float) -> str:
    """A tick value with as many decimals as its step needs.

    Parameters
    ----------
    value : float
        The tick.
    step : float
        Distance between two ticks.

    Returns
    -------
    str
        The label; a value that rounds to zero reads ``0``, never ``-0``.
    """
    text = f"{value:.{decimals_for(step)}f}"
    return "0" if text.strip("-0.") == "" else text
