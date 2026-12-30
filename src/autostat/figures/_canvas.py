"""A list of drawing marks, written out as SVG or as PDF.

What this module does
    A :class:`Canvas` collects marks (rectangles, lines, paths, circles,
    text) in painting order. :meth:`Canvas.svg` writes them as a static SVG
    document; :func:`autostat.figures._pdf.pdf_bytes` writes the same marks
    as a one-page vector PDF. :func:`save` picks the format from the suffix.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

from autostat.figures._style import BG, INK
from autostat.figures._text import text_width

#: Font stacks with no web font: the reader's own Helvetica or Arial.
SANS = "Helvetica, Arial, 'Liberation Sans', sans-serif"
MONO = "Menlo, Consolas, 'DejaVu Sans Mono', 'Courier New', monospace"


@dataclass(frozen=True)
class Rect:
    """A filled rectangle, optionally outlined.

    Parameters
    ----------
    x, y, w, h : float
        Top-left corner and size.
    fill : str
        Fill colour.
    opacity : float
        Fill opacity.
    stroke : str or None
        Outline colour, None for none.
    stroke_width : float
        Outline width.
    """

    x: float
    y: float
    w: float
    h: float
    fill: str
    opacity: float = 1.0
    stroke: str | None = None
    stroke_width: float = 1.0


@dataclass(frozen=True)
class Poly:
    """A polyline, or a polygon when ``fill`` is set.

    Parameters
    ----------
    points : tuple of tuple of float
        Vertices in drawing order.
    stroke : str or None
        Line colour, None for none.
    width : float
        Line width.
    fill : str or None
        Fill colour of the closed shape, None for an open line.
    opacity : float
        Opacity of the fill, or of the line when there is no fill.
    dash : tuple of float or None
        Dash and gap lengths.
    """

    points: tuple[tuple[float, float], ...]
    stroke: str | None = INK
    width: float = 1.0
    fill: str | None = None
    opacity: float = 1.0
    dash: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Circle:
    """A filled disc, optionally outlined.

    Parameters
    ----------
    cx, cy, r : float
        Centre and radius.
    fill : str
        Fill colour.
    stroke : str or None
        Outline colour, None for none.
    stroke_width : float
        Outline width.
    opacity : float
        Opacity of the whole disc.
    """

    cx: float
    cy: float
    r: float
    fill: str
    stroke: str | None = None
    stroke_width: float = 1.0
    opacity: float = 1.0


@dataclass(frozen=True)
class Text:
    """One line of text.

    Parameters
    ----------
    x, y : float
        Anchor point, on the baseline.
    text : str
        The string.
    size : float
        Font size in pixels.
    fill : str
        Colour.
    anchor : str
        ``"start"``, ``"middle"`` or ``"end"``.
    bold : bool
        Helvetica-Bold.
    mono : bool
        A monospace face.
    vertical : bool
        Turned a quarter anticlockwise, reading upward.
    halo : bool
        Outlined in the background colour, to stay legible over lines.
    """

    x: float
    y: float
    text: str
    size: float = 12.0
    fill: str = INK
    anchor: str = "start"
    bold: bool = False
    mono: bool = False
    vertical: bool = False
    halo: bool = False

    @property
    def width(self) -> float:
        """Advance width of the string, in pixels.

        Returns
        -------
        float
            The width :func:`autostat.figures._text.text_width` measures.
        """
        return text_width(self.text, self.size, self.bold, self.mono)

    @property
    def left(self) -> float:
        """Left edge of the string, its anchor taken into account.

        Returns
        -------
        float
            The x where the first glyph starts.
        """
        shift = {"start": 0.0, "middle": 0.5, "end": 1.0}[self.anchor]
        return self.x - shift * self.width


Mark = Rect | Poly | Circle | Text


@dataclass
class Canvas:
    """A blank page of fixed size, with marks painted in the order added.

    Parameters
    ----------
    width, height : float
        Page size in pixels.
    title : str
        Accessible name of the figure.
    description : str
        Accessible description, what the figure shows in words.
    marks : list of Mark
        Marks added so far.
    """

    width: float
    height: float
    title: str = ""
    description: str = ""
    marks: list[Mark] = field(default_factory=list)

    def add(self, *marks: Mark) -> None:
        """Paint marks over those already on the page.

        Parameters
        ----------
        *marks : Mark
            Marks, in painting order.
        """
        self.marks.extend(marks)

    def svg(self) -> str:
        """Write the page as a standalone static SVG document.

        Returns
        -------
        str
            The document, the background painted first.
        """
        w, h = f"{self.width:g}", f"{self.height:g}"
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="fig-title fig-desc" '
            f'font-family="{SANS}">',
            f'<title id="fig-title">{escape(self.title)}</title>',
            f'<desc id="fig-desc">{escape(self.description)}</desc>',
            f'<rect width="{w}" height="{h}" fill="{BG}"/>',
        ]
        return "\n".join([*head, *(_svg_mark(m) for m in self.marks), "</svg>\n"])


def _svg_mark(mark: Mark) -> str:
    """One mark as an SVG element.

    Parameters
    ----------
    mark : Mark
        The mark.

    Returns
    -------
    str
        The element.
    """
    if isinstance(mark, Rect):
        outline = (
            f' stroke="{mark.stroke}" stroke-width="{mark.stroke_width:g}"'
            if mark.stroke
            else ""
        )
        return (
            f'<rect x="{mark.x:.1f}" y="{mark.y:.1f}" width="{mark.w:.1f}" '
            f'height="{mark.h:.1f}" fill="{mark.fill}"'
            f"{_opacity('fill-opacity', mark.opacity)}{outline}/>"
        )
    if isinstance(mark, Poly):
        return _svg_path(mark)
    if isinstance(mark, Circle):
        outline = (
            f' stroke="{mark.stroke}" stroke-width="{mark.stroke_width:g}"'
            if mark.stroke
            else ""
        )
        return (
            f'<circle cx="{mark.cx:.1f}" cy="{mark.cy:.1f}" r="{mark.r:g}" '
            f'fill="{mark.fill}"{outline}{_opacity("opacity", mark.opacity)}/>'
        )
    return _svg_text(mark)


def _opacity(name: str, value: float) -> str:
    """An opacity attribute, left out when opaque.

    Parameters
    ----------
    name : str
        Attribute name.
    value : float
        Opacity from 0 to 1.

    Returns
    -------
    str
        The attribute with its leading space, or an empty string.
    """
    return "" if value >= 1.0 else f' {name}="{value:g}"'


def _svg_path(mark: Poly) -> str:
    """A polyline or polygon as an SVG ``path``.

    Parameters
    ----------
    mark : Poly
        The path.

    Returns
    -------
    str
        The element.
    """
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in mark.points)
    if mark.fill:
        d += " Z"
        paint = f'fill="{mark.fill}"{_opacity("fill-opacity", mark.opacity)}'
    else:
        paint = 'fill="none"'
    if mark.stroke:
        paint += (
            f' stroke="{mark.stroke}" stroke-width="{mark.width:g}" '
            'stroke-linejoin="round" stroke-linecap="round"'
        )
        if not mark.fill:
            paint += _opacity("stroke-opacity", mark.opacity)
    if mark.dash:
        paint += f' stroke-dasharray="{" ".join(f"{d:g}" for d in mark.dash)}"'
    return f'<path d="{d}" {paint}/>'


def _svg_text(mark: Text) -> str:
    """A line of text as an SVG ``text``.

    Parameters
    ----------
    mark : Text
        The text.

    Returns
    -------
    str
        The element.
    """
    attrs = [
        f'x="{mark.x:.1f}"',
        f'y="{mark.y:.1f}"',
        f'font-size="{mark.size:g}"',
        f'fill="{mark.fill}"',
    ]
    if mark.anchor != "start":
        attrs.append(f'text-anchor="{mark.anchor}"')
    if mark.bold:
        attrs.append('font-weight="700"')
    if mark.mono:
        attrs.append(f'font-family="{MONO}"')
    if mark.vertical:
        attrs.append(f'transform="rotate(-90 {mark.x:.1f} {mark.y:.1f})"')
    if mark.halo:
        attrs.append(
            f'stroke="{BG}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
        )
    return f"<text {' '.join(attrs)}>{escape(mark.text)}</text>"


def save(canvas: Canvas, out: Path | str) -> Path:
    """Write a canvas to ``out``, as PDF when its suffix is ``.pdf``, else SVG.

    Parameters
    ----------
    canvas : Canvas
        The figure.
    out : pathlib.Path or str
        Destination file; its directory must exist.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    from autostat.figures._pdf import pdf_bytes

    dest = Path(out)
    if dest.suffix.lower() == ".pdf":
        dest.write_bytes(pdf_bytes(canvas))
    else:
        dest.write_text(canvas.svg(), encoding="utf-8")
    return dest
