"""Colours and axis scales shared by every figure.

What this module holds
    The house colours (Apple's system colours, light mode). Two helpers
    lighten a colour or darken it until it reads on white. A last pair picks
    round tick values for an axis.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import math

INK = "#1D1D1F"
SECONDARY = "#6E6E73"
BG = "#FFFFFF"
GRIDLINE = "#E5E5EA"

#: The hues a caller names, as in sprezzature-figures' corporate palette.
PALETTE = {
    "Red": "#FF383C",
    "Orange": "#FF8D28",
    "Yellow": "#FFCC00",
    "Green": "#34C759",
    "Turquoise": "#00C3D0",
    "Blue": "#0088FF",
    "Purple": "#CB30E0",
    "Pink": "#FF2D55",
    "Brown": "#AC7F5E",
    "Black": "#000000",
    "Gray": "#8E8E93",
}
BLUE = PALETTE["Blue"]


def _rgb(colour: str) -> tuple[int, int, int]:
    """Split a ``#RRGGBB`` colour into its three channels.

    Parameters
    ----------
    colour : str
        A six-digit hexadecimal colour.

    Returns
    -------
    tuple of int
        Red, green and blue, from 0 to 255.
    """
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def tint(colour: str, amount: float) -> str:
    """Mix a colour with white.

    Parameters
    ----------
    colour : str
        A ``#RRGGBB`` colour.
    amount : float
        0 keeps the colour, 1 gives white.

    Returns
    -------
    str
        The mixed colour.
    """
    return "#" + "".join(f"{round(c + (255 - c) * amount):02X}" for c in _rgb(colour))


def luminance(colour: str) -> float:
    """Relative luminance of a colour, as WCAG defines it.

    Parameters
    ----------
    colour : str
        A ``#RRGGBB`` colour.

    Returns
    -------
    float
        From 0 (black) to 1 (white).
    """

    def linear(channel: int) -> float:
        """Undo the sRGB gamma of one channel.

        Parameters
        ----------
        channel : int
            From 0 to 255.

        Returns
        -------
        float
            Linear intensity from 0 to 1.
        """
        c = channel / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in _rgb(colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def readable(colour: str, need: float = 4.5) -> str:
    """Darken a colour until its contrast with white reaches ``need``.

    Parameters
    ----------
    colour : str
        A ``#RRGGBB`` colour.
    need : float, optional
        The contrast ratio wanted: 4.5 for text, 3 for a line or a dot.

    Returns
    -------
    str
        The colour itself when it already reads, else its darkest-needed shade.
    """
    rgb = _rgb(colour)
    for step in range(21):
        k = 1.0 - step * 0.05
        shade = "#" + "".join(f"{round(c * k):02X}" for c in rgb)
        if 1.05 / (luminance(shade) + 0.05) >= need:
            return shade
    return INK


def nice_step(span: float, target: int = 5) -> float:
    """A step of 1, 2 or 5 times a power of ten giving about ``target`` ticks.

    Parameters
    ----------
    span : float
        Length of the axis, in data units.
    target : int, optional
        Number of intervals wanted.

    Returns
    -------
    float
        The step; 1 for an empty span.
    """
    if not span > 0:
        return 1.0
    raw = span / target
    power = 10.0 ** math.floor(math.log10(raw))
    fraction = raw / power
    nice = (
        1.0
        if fraction < 1.5
        else 2.0
        if fraction < 3
        else 5.0
        if fraction < 7
        else 10.0
    )
    return nice * power


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick values covering ``[lo, hi]``, the first at or below ``lo``.

    Parameters
    ----------
    lo, hi : float
        The data range; an empty range is widened by one unit each side.
    target : int, optional
        Number of intervals wanted.

    Returns
    -------
    list of float
        At least two ticks, from ``floor(lo)`` to ``ceil(hi)`` on the step.
    """
    if hi <= lo:
        lo, hi = lo - 1.0, hi + 1.0
    step = nice_step(hi - lo, target)
    first = math.floor(lo / step + 1e-9) * step
    last = math.ceil(hi / step - 1e-9) * step
    count = round((last - first) / step)
    return [first + k * step for k in range(count + 1)]
