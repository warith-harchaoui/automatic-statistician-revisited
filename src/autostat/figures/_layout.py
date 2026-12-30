"""The title block every figure opens with.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from autostat.figures._canvas import Canvas, Text
from autostat.figures._style import INK, SECONDARY
from autostat.figures._text import text_width, wrap

#: The smallest size a title shrinks to before it takes a third line.
MIN_TITLE_SIZE = 16.0


def heading(
    canvas: Canvas,
    title: str,
    subtitle: str,
    *,
    x: float,
    baseline: float,
    title_size: float = 22.0,
    subtitle_size: float = 14.0,
    max_width: float | None = None,
) -> float:
    """Draw a bold title and a grey subtitle, each wrapped to the page.

    The title shrinks one pixel at a time, down to
    :data:`MIN_TITLE_SIZE`, while it needs more than two lines.

    Parameters
    ----------
    canvas : Canvas
        The figure, drawn on.
    title, subtitle : str
        The text; an empty one draws nothing.
    x : float
        Left edge of both.
    baseline : float
        Baseline of the title's first line.
    title_size, subtitle_size : float, optional
        Font sizes in pixels.
    max_width : float, optional
        Widest line; defaults to the page width less ``x`` on each side.

    Returns
    -------
    float
        Baseline of the last line drawn (``baseline`` less one title line
        when nothing is drawn).
    """
    room = canvas.width - 2 * x if max_width is None else max_width
    size = title_size
    lines = wrap(title, room, size, bold=True)
    while len(lines) > 2 and size > MIN_TITLE_SIZE:
        size -= 1.0
        lines = wrap(title, room, size, bold=True)
    if lines and text_width(lines[0], size, bold=True) > room:
        size = max(MIN_TITLE_SIZE, size * room / text_width(lines[0], size, True))
    y = baseline - size * 1.2
    for line in lines:
        y += size * 1.2
        canvas.add(Text(x, y, line, size=size, fill=INK, bold=True))
    if not lines:
        y = baseline - subtitle_size
    gap = subtitle_size * 1.45
    for k, line in enumerate(wrap(subtitle, room, subtitle_size)):
        y += gap * 1.15 if k == 0 else gap
        canvas.add(Text(x, y, line, size=subtitle_size, fill=SECONDARY))
    return y
