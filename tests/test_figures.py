"""The report figures: well-formed SVG and PDF, one mark per datum, text on the page.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from autostat.figures import forest, gaussian_process, lollipop, loss_curve, slope
from autostat.figures._text import text_width, tick_label

NS = "{http://www.w3.org/2000/svg}"
LONG = "A structure whose name runs on and on " * 6


def parse(path: Path) -> ET.Element:
    """Parse a written SVG file.

    Parameters
    ----------
    path : pathlib.Path
        The file.

    Returns
    -------
    xml.etree.ElementTree.Element
        The root ``svg`` element.
    """
    root = ET.parse(path).getroot()
    assert root.tag == f"{NS}svg"
    return root


def count(root: ET.Element, tag: str) -> int:
    """Count the elements of one tag.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The document.
    tag : str
        Tag name without namespace.

    Returns
    -------
    int
        How many there are.
    """
    return len(root.findall(f".//{NS}{tag}"))


def texts_on_page(root: ET.Element) -> list[str]:
    """List the horizontal texts that run past an edge of the page.

    Parameters
    ----------
    root : xml.etree.ElementTree.Element
        The document.

    Returns
    -------
    list of str
        The text of each element whose estimated extent leaves the page.
    """
    width = float(root.get("width", "0"))
    outside = []
    for el in root.iter(f"{NS}text"):
        if el.get("transform"):
            continue
        size = float(el.get("font-size", "12"))
        w = text_width(
            el.text or "",
            size,
            bold=el.get("font-weight") == "700",
            mono="monospace" in (el.get("font-family") or ""),
        )
        shift = {"start": 0.0, "middle": 0.5, "end": 1.0}[
            el.get("text-anchor", "start")
        ]
        left = float(el.get("x", "0")) - shift * w
        if left < -0.5 or left + w > width + 0.5:
            outside.append(el.text or "")
    return outside


def check_pdf(path: Path) -> None:
    """Check a PDF's header, its trailer and every cross-reference offset.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    """
    data = path.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    start = int(re.search(rb"startxref\n(\d+)", data).group(1))
    assert data[start:].startswith(b"xref")
    offsets = re.findall(rb"(\d{10}) 00000 n", data[start:])
    for number, offset in enumerate(offsets, start=1):
        assert data[int(offset) :].startswith(f"{number} 0 obj".encode())


@pytest.fixture
def series() -> tuple[np.ndarray, np.ndarray]:
    """Twelve noisy points of a rising line.

    Returns
    -------
    tuple of numpy.ndarray
        Inputs and values.
    """
    x = 2000 + np.arange(12.0)
    return x, 3 * (x - 2000) + np.sin(x)


@pytest.mark.parametrize("suffix", [".svg", ".pdf"])
def test_a_posterior_draws_band_mean_and_one_dot_per_point(tmp_path, series, suffix):
    """Twelve points: twelve dots, a band, a mean; the PDF twin is well formed.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    series : tuple of numpy.ndarray
        Fixture: the data.
    suffix : str
        The format written.
    """
    x, y = series
    grid = np.linspace(1998, 2014, 50)
    out = gaussian_process(
        tmp_path / f"gp{suffix}",
        x,
        y,
        grid=grid,
        mean=np.interp(grid, x, y),
        sd=np.full(50, 0.5),
        title="Fit",
    )
    if suffix == ".pdf":
        check_pdf(out)
        return
    root = parse(out)
    assert count(root, "circle") == len(x)
    fills = [p.get("fill") for p in root.iter(f"{NS}path")]
    assert fills.count("none") >= 1 and len([f for f in fills if f != "none"]) == 1
    assert [t.text for t in root.iter(f"{NS}text")].count("extrapolation") == 2
    assert texts_on_page(root) == []


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (np.array([1.0]), np.array([5.0])),
        (np.arange(5.0), np.full(5, 7.0)),
        (np.arange(5.0), -np.arange(5.0) - 100),
    ],
    ids=["single point", "constant", "negative"],
)
def test_the_data_alone_survive_degenerate_series(tmp_path, x, y):
    """One point, a constant, negative values: one dot each, ticks on the page.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    x, y : numpy.ndarray
        The data.
    """
    root = parse(gaussian_process(tmp_path / "d.svg", x, y, title="Data"))
    assert count(root, "circle") == len(x)
    assert texts_on_page(root) == []


def test_a_grid_without_its_moments_is_refused(tmp_path, series):
    """A grid alone is not a posterior.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    series : tuple of numpy.ndarray
        Fixture: the data.
    """
    with pytest.raises(ValueError, match="grid"):
        gaussian_process(tmp_path / "g.svg", *series, grid=series[0])


@pytest.mark.parametrize(
    "values",
    [[5.0, 3.0, 1.0, 1.0, 1.0], [2.0], [-1.0, -3.0, -2.0], [4.0, 4.0, 4.0]],
    ids=["falls then flat", "single point", "negative", "constant"],
)
def test_a_loss_curve_marks_one_best_step(tmp_path, values):
    """One dot at the earliest lowest value, whatever the series.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    values : list of float
        The series.
    """
    out = loss_curve(
        tmp_path / "l.svg", list(range(1, len(values) + 1)), values, name="BIC"
    )
    root = parse(out)
    assert count(root, "circle") == 1
    assert texts_on_page(root) == []
    check_pdf(loss_curve(tmp_path / "l.pdf", list(range(1, len(values) + 1)), values))


def test_the_best_step_is_the_earliest_of_a_tie(tmp_path):
    """Steps 3 to 5 tie at the lowest value; the dot stands on step 3.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    root = parse(loss_curve(tmp_path / "l.svg", [1, 2, 3, 4, 5], [5, 3, 1, 1, 1]))
    dot = root.find(f".//{NS}circle")
    xs = sorted(
        float(t.get("x"))
        for t in root.iter(f"{NS}text")
        if t.text in {"1", "2", "3", "4", "5"} and t.get("text-anchor") == "middle"
    )
    assert float(dot.get("cx")) == pytest.approx(xs[2], abs=0.1)


@pytest.mark.parametrize(
    ("labels", "values"),
    [
        (["a", "b", "c"], [3.0, 1.0, 2.0]),
        (["only"], [0.0]),
        (["up", "down"], [2.0, -5.0]),
        ([LONG, "short"], [1.0, 2.0]),
    ],
    ids=["three rows", "single zero", "negative", "long label"],
)
def test_a_lollipop_draws_one_dot_per_row(tmp_path, labels, values):
    """One dot per row, every label on the page.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    labels : list of str
        Row labels.
    values : list of float
        Row values.
    """
    root = parse(lollipop(tmp_path / "p.svg", labels, values, title="Scores"))
    assert count(root, "circle") == len(labels)
    assert texts_on_page(root) == []
    check_pdf(lollipop(tmp_path / "p.pdf", labels, values))


@pytest.mark.parametrize(
    "labels",
    [["one"], ["a", "b", "c"], [LONG, "b"]],
    ids=["single row", "three rows", "long label"],
)
def test_a_forest_draws_one_square_per_row_and_no_pooled_row(tmp_path, labels):
    """A square per row on top of the background, its colour as asked.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    labels : list of str
        Row labels.
    """
    n = len(labels)
    colours = ["#123456"] + ["#C7C7CC"] * (n - 1)
    out = forest(
        tmp_path / "f.svg",
        labels,
        [1.5] * n,
        [1.2] * n,
        [2.0] * n,
        colours=colours,
        ticks=(1, 1.5, 2),
    )
    root = parse(out)
    squares = root.findall(f"{NS}rect")[1:]
    assert len(squares) == n
    assert squares[0].get("fill") == "#123456"
    assert all(t.text != "Pooled (inverse-variance)" for t in root.iter(f"{NS}text"))
    assert {"1", "1.5", "2"} <= {t.text for t in root.iter(f"{NS}text")}
    assert texts_on_page(root) == []


def test_a_forest_refuses_a_value_its_log_axis_cannot_place(tmp_path):
    """Zero has no logarithm.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    with pytest.raises(ValueError, match="positive"):
        forest(tmp_path / "f.svg", ["a"], [0.0], [0.0], [1.0])


@pytest.mark.parametrize("periods", [2, 3])
def test_a_slope_draws_a_dot_per_item_and_period(tmp_path, periods):
    """Four items over two or three periods, negative values among them.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    periods : int
        Number of periods.
    """
    rows = [
        {"item": item, "period": f"P{k}", "v": float(i - 2) * (k + 1)}
        for i, item in enumerate(["a", "b", "c", LONG])
        for k in range(periods)
    ]
    out = slope(tmp_path / "s.svg", rows, highlight={"a": "Green"}, width=640)
    root = parse(out)
    assert count(root, "circle") == 4 * periods
    assert texts_on_page(root) == []
    check_pdf(slope(tmp_path / "s.pdf", rows))


def test_a_single_item_slope_is_drawn(tmp_path):
    """One item, one value repeated: a flat line between two dots.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    rows = [{"item": "x", "period": p, "v": 1.0} for p in ("before", "after")]
    assert count(parse(slope(tmp_path / "s.svg", rows)), "circle") == 2


def test_text_is_escaped_in_both_formats(tmp_path):
    """Markup and PDF delimiters in a label survive as text.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    label = "a < b & (c) \\ d"
    root = parse(lollipop(tmp_path / "e.svg", [label], [1.0]))
    assert label in [t.text for t in root.iter(f"{NS}text")]
    check_pdf(lollipop(tmp_path / "e.pdf", [label], [1.0]))
    assert rb"(a < b & \(c\) \\ d)" in (tmp_path / "e.pdf").read_bytes()


@pytest.mark.parametrize(
    ("value", "step", "text"),
    [
        (0.25, 0.25, "0.25"),
        (1950.0, 2.0, "1950"),
        (-1e-12, 0.5, "0"),
        (3.0, 0.1, "3.0"),
    ],
)
def test_tick_labels_carry_the_decimals_of_their_step(value, step, text):
    """As many decimals as the step needs; never ``-0``.

    Parameters
    ----------
    value, step : float
        The tick and the axis step.
    text : str
        The label expected.
    """
    assert tick_label(value, step) == text
