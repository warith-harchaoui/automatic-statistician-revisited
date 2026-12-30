"""Write a canvas as a one-page vector PDF, with no library.

What this module does
    It turns the marks of a :class:`autostat.figures._canvas.Canvas` into
    PDF drawing operators. Text is set in the standard Helvetica,
    Helvetica-Bold and Courier fonts, which every PDF reader provides, so no
    font is embedded. One pixel is 0.75 point, the 96 pixels per inch of a
    browser, so a 900-pixel figure prints 9.4 inches wide before LaTeX
    scales it.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from autostat.figures._canvas import BG, Canvas, Circle, Mark, Poly, Rect, Text
from autostat.figures._style import _rgb

#: Points per pixel.
SCALE = 0.75
#: Control-point distance of a cubic Bezier quarter circle, per unit radius.
KAPPA = 0.5522847498
#: PDF names of the three fonts: regular, bold, monospace.
FONTS = {"F1": "Helvetica", "F2": "Helvetica-Bold", "F3": "Courier"}


def _colour(colour: str, op: str) -> str:
    """A colour-setting operator.

    Parameters
    ----------
    colour : str
        A ``#RRGGBB`` colour.
    op : str
        ``"rg"`` for the fill, ``"RG"`` for the stroke.

    Returns
    -------
    str
        The operator with its three components.
    """
    r, g, b = (c / 255.0 for c in _rgb(colour))
    return f"{r:.3f} {g:.3f} {b:.3f} {op}"


def _string(text: str) -> str:
    """A PDF literal string in WinAnsi encoding.

    Parameters
    ----------
    text : str
        The text; a character outside Windows-1252 becomes ``?``.

    Returns
    -------
    str
        The string between parentheses, special bytes escaped.
    """
    out = []
    for byte in text.encode("cp1252", errors="replace"):
        if byte in b"()\\":
            out.append("\\" + chr(byte))
        elif 32 <= byte < 127:
            out.append(chr(byte))
        else:
            out.append(f"\\{byte:03o}")
    return "(" + "".join(out) + ")"


def _circle(mark: Circle) -> str:
    """A disc as four Bezier curves.

    Parameters
    ----------
    mark : Circle
        The disc.

    Returns
    -------
    str
        The path-construction operators, closed.
    """
    x, y, r = mark.cx, mark.cy, mark.r
    k = KAPPA * r
    return (
        f"{x + r:.2f} {y:.2f} m "
        f"{x + r:.2f} {y + k:.2f} {x + k:.2f} {y + r:.2f} {x:.2f} {y + r:.2f} c "
        f"{x - k:.2f} {y + r:.2f} {x - r:.2f} {y + k:.2f} {x - r:.2f} {y:.2f} c "
        f"{x - r:.2f} {y - k:.2f} {x - k:.2f} {y - r:.2f} {x:.2f} {y - r:.2f} c "
        f"{x + k:.2f} {y - r:.2f} {x + r:.2f} {y - k:.2f} {x + r:.2f} {y:.2f} c h"
    )


def _text(mark: Text) -> str:
    """A line of text, its anchor resolved with the font's own widths.

    Parameters
    ----------
    mark : Text
        The text.

    Returns
    -------
    str
        A text object. The page is drawn with y pointing down, so the text
        matrix flips the glyphs back upright.

    """
    font = "F3" if mark.mono else "F2" if mark.bold else "F1"
    shift = {"start": 0.0, "middle": 0.5, "end": 1.0}[mark.anchor] * mark.width
    if mark.vertical:
        matrix = f"0 -1 -1 0 {mark.x:.2f} {mark.y + shift:.2f}"
    else:
        matrix = f"1 0 0 -1 {mark.x - shift:.2f} {mark.y:.2f}"
    body = f"/{font} {mark.size:g} Tf {matrix} Tm {_string(mark.text)} Tj"
    parts = []
    if mark.halo:
        parts.append(f"q {_colour(BG, 'RG')} 4 w 1 j BT 1 Tr {body} ET Q")
    parts.append(f"{_colour(mark.fill, 'rg')} BT 0 Tr {body} ET")
    return " ".join(parts)


def _ops(mark: Mark, states: dict[tuple[float, float], str]) -> str:
    """The operators of one mark, in its own graphics state.

    Parameters
    ----------
    mark : Mark
        The mark.
    states : dict
        Opacity pairs (fill, stroke) to graphics-state names, filled as
        new pairs appear.

    Returns
    -------
    str
        The operators between ``q`` and ``Q``.
    """

    def alpha(fill: float, stroke: float) -> str:
        """Select a graphics state of these opacities.

        Parameters
        ----------
        fill, stroke : float
            Opacities from 0 to 1.

        Returns
        -------
        str
            The ``gs`` operator, or nothing when both are opaque.
        """
        if fill >= 1.0 and stroke >= 1.0:
            return ""
        name = states.setdefault((fill, stroke), f"GS{len(states)}")
        return f"/{name} gs "

    if isinstance(mark, Rect):
        ops = alpha(mark.opacity, 1.0) + _colour(mark.fill, "rg")
        shape = f"{mark.x:.2f} {mark.y:.2f} {mark.w:.2f} {mark.h:.2f} re"
        if mark.stroke:
            ops += f" {_colour(mark.stroke, 'RG')} {mark.stroke_width:g} w {shape} B"
        else:
            ops += f" {shape} f"
    elif isinstance(mark, Poly):
        pts = mark.points
        shape = f"{pts[0][0]:.2f} {pts[0][1]:.2f} m " + " ".join(
            f"{x:.2f} {y:.2f} l" for x, y in pts[1:]
        )
        dash = f"[{' '.join(f'{d:g}' for d in mark.dash)}] 0 d " if mark.dash else ""
        stroke = (
            f"{_colour(mark.stroke, 'RG')} {mark.width:g} w 1 j 1 J {dash}"
            if mark.stroke
            else ""
        )
        if mark.fill:
            ops = alpha(mark.opacity, 1.0) + _colour(mark.fill, "rg")
            ops += f" {stroke}{shape} h {'B' if mark.stroke else 'f'}"
        else:
            ops = alpha(1.0, mark.opacity) + f"{stroke}{shape} S"
    elif isinstance(mark, Circle):
        ops = alpha(mark.opacity, mark.opacity) + _colour(mark.fill, "rg")
        if mark.stroke:
            ops += f" {_colour(mark.stroke, 'RG')} {mark.stroke_width:g} w {_circle(mark)} B"
        else:
            ops += f" {_circle(mark)} f"
    else:
        ops = _text(mark)
    return f"q {ops} Q"


def pdf_bytes(canvas: Canvas) -> bytes:
    """Write a canvas as a complete one-page PDF file.

    Parameters
    ----------
    canvas : Canvas
        The figure.

    Returns
    -------
    bytes
        The file, with its cross-reference table.
    """
    w, h = canvas.width * SCALE, canvas.height * SCALE
    states: dict[tuple[float, float], str] = {}
    body = [
        f"q {SCALE} 0 0 {-SCALE} 0 {h:.2f} cm",
        f"{_colour(BG, 'rg')} 0 0 {canvas.width:.2f} {canvas.height:.2f} re f",
        *(_ops(m, states) for m in canvas.marks),
        "Q",
    ]
    content = "\n".join(body).encode("latin-1")
    fonts = " ".join(f"/{k} {5 + i} 0 R" for i, k in enumerate(FONTS))
    gs = " ".join(
        f"/{name} << /Type /ExtGState /ca {f:g} /CA {s:g} >>"
        for (f, s), name in states.items()
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.2f} {h:.2f}] "
            f"/Resources << /Font << {fonts} >> /ExtGState << {gs} >> >> "
            "/Contents 4 0 R >>"
        ).encode(),
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
        *(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} "
            "/Encoding /WinAnsiEncoding >>".encode()
            for name in FONTS.values()
        ),
        b"<< /Title " + _string(canvas.title).encode("latin-1") + b" >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {len(objects)} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)
