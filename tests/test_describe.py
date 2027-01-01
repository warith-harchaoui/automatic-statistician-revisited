"""The report reads like the original's and its arithmetic holds.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import importlib

import pytest

from autostat import describe
from autostat.describe import english_length, md, tex

AIRLINE = [
    "A linearly increasing function",
    "An approximately periodic function with a period of 1.0 years and with linearly increasing amplitude",
    "A smooth function",
    "Uncorrelated noise with linearly increasing standard deviation",
]


@pytest.fixture(scope="module")
def airline_report(airline, airline_final):
    """Describe the published airline model without model checking.

    Returns
    -------
    Report
        The description.

    Parameters
    ----------
    airline : tuple of numpy.ndarray
        Fixture: the airline inputs and passenger counts.
    airline_final : GPModel
        Fixture: the final published airline model.
    """
    x, y = airline
    return describe(airline_final, x, y, name="airline", check=False)


def test_the_airline_summaries_match_the_original_word_for_word(airline_report):
    """The four component summaries are the 2014 system's.

    Parameters
    ----------
    airline_report : Report
        Fixture: the description of the published airline model.
    """
    assert [t[0] for t in airline_report.texts] == AIRLINE


def test_the_components_explain_all_the_variance_together(airline_report):
    """Cumulative R squared reaches 100 per cent with the last component.

    Parameters
    ----------
    airline_report : Report
        Fixture: the description of the published airline model.
    """
    assert airline_report.stats[-1]["cum_var"] == pytest.approx(100.0, abs=0.1)


def test_the_markdown_report_contains_no_em_dash(airline_report):
    """The rendered report follows the repository's prose rules.

    Parameters
    ----------
    airline_report : Report
        Fixture: the description of the published airline model.
    """
    assert chr(0x2014) not in airline_report.markdown()


@pytest.mark.parametrize(
    ("years", "text"),
    [
        (2.0, "2.0 years"),
        (0.5, "6.0 months"),
        (1 / 52, "7.0 days"),
        (1 / 365 / 24 * 3, "3.0 hours"),
    ],
)
def test_durations_are_written_in_the_most_readable_unit(years, text):
    """english_length picks the unit the original picked.

    Parameters
    ----------
    years : float
        Length in years.
    text : str
        The expected English rendering.
    """
    assert english_length(years, "year") == text


def test_an_unknown_report_format_is_refused(airline_report, tmp_path):
    """Report.write names the formats it accepts.

    Parameters
    ----------
    airline_report : Report
        Fixture: the description of the published airline model.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    with pytest.raises(ValueError, match="markdown"):
        airline_report.write(tmp_path, "html", pdf=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("report_format", "source", "figure"),
    [("markdown", "report.md", "fit.svg"), ("latex", "report.tex", "fit.pdf")],
)
def test_each_format_writes_its_source_and_figures(
    airline_report, tmp_path, report_format, source, figure
):
    """Markdown comes with SVG figures, LaTeX with PDF figures it includes.

    Parameters
    ----------
    airline_report : Report
        Fixture: the description of the published airline model.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    report_format : str
        The format asked for.
    source : str
        The source file it must write.
    figure : str
        The full-posterior figure it must write.
    """
    written = airline_report.write(tmp_path, report_format, pdf=False)
    assert written == tmp_path / source
    assert (tmp_path / figure).exists()
    assert figure in written.read_text()


def test_latex_escapes_what_latex_reads_as_commands():
    """A dataset name with LaTeX's special characters reaches the page as text."""
    assert tex("50% of A&B_c #1 {x} ~ ^ $") == (
        r"50\% of A\&B\_c \#1 \{x\} \textasciitilde{} \textasciicircum{} \$"
    )


def test_markdown_shows_a_dataset_name_as_text():
    """A name cannot open a block, an image, a link or an HTML tag in the report."""
    assert md("01-airline") == "01-airline"
    assert md("x\n\n![](/etc/hostname) <img src=a> a_b") == (
        r"x \!\[\](/etc/hostname) \<img src=a\> a\_b"
    )


@pytest.mark.parametrize("latex", [False, True])
def test_the_search_path_section_weighs_the_structures(latex):
    """The path section tabulates each structure's posterior weight.

    Parameters
    ----------
    latex : bool
        LaTeX rather than Markdown.
    """
    from types import SimpleNamespace

    from autostat import benchmarks
    from autostat.describe import Report
    from autostat.stopping import search_path

    x, y = benchmarks.load("07-call-centre")
    path = search_path(benchmarks.published("07-call-centre"), x, y, "published")
    report = SimpleNamespace(
        path=path, bic_figure=None, model=SimpleNamespace(ndata=len(y))
    )
    text = "\n".join(Report._path_lines(report, latex))
    assert "Posterior weight of each structure met" in text
    assert "0.713" in text and "0.281" in text


def test_a_one_level_search_draws_no_bic_curve(airline, airline_final, tmp_path):
    """One point is no curve: the report says so instead of drawing it.

    Parameters
    ----------
    airline : tuple
        Fixture: the airline data.
    airline_final : GPModel
        Fixture: the published model.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    from autostat.stopping import search_path

    x, y = airline
    path = search_path([airline_final], x, y, "one level")
    report = describe(airline_final, x, y, check=False, path=path)
    source = report.write(tmp_path, "markdown", pdf=False).read_text()
    assert report.bic_figure is None
    assert not (tmp_path / "bic.svg").exists()
    assert "no BIC curve to draw" in source


def test_reports_are_signed_by_the_method_not_the_project_author(airline_report):
    """A generated report names its own author, in both formats.

    Parameters
    ----------
    airline_report : Report
        Fixture: the published airline model, described.
    """
    from autostat.describe import REPORT_AUTHOR

    assert REPORT_AUTHOR == "Some Math empowered by some AI guided by some researchers"
    assert airline_report.markdown().startswith(f'---\nauthor: "{REPORT_AUTHOR}"\n---')
    assert rf"\author{{{REPORT_AUTHOR}}}" in airline_report.latex()


def test_a_product_of_very_long_lengthscales_is_described():
    """Two huge SE lengthscales combine on the log scale, not into log(0)."""
    import math

    from autostat import kernels as ff
    from autostat.describe import _census

    huge = _census(
        [
            ff.SqExpKernel(0, lengthscale=400.0, sf=0.0),
            ff.SqExpKernel(0, lengthscale=500.0, sf=0.0),
        ]
    )
    unit = _census(
        [
            ff.SqExpKernel(0, lengthscale=0.0, sf=0.0),
            ff.SqExpKernel(0, lengthscale=0.0, sf=0.0),
        ]
    )
    assert math.log(huge.lengthscale) == pytest.approx(
        400.0 - 0.5 * math.log(1 + math.exp(-200))
    )
    assert unit.lengthscale == pytest.approx(1 / math.sqrt(2))


#: The module that reads the compile timeout and the lock wait at call time:
#: patching them on the package would leave the compilers unchanged.
writer = importlib.import_module("autostat.describe.compilers")


def test_a_failing_compiler_raises_with_the_end_of_its_output(tmp_path):
    """``_run`` turns a non-zero status into a RuntimeError quoting the output.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory, the compiler's working directory.
    """
    import sys

    code = "import sys; print('page 1'); sys.exit('Undefined control sequence')"
    with pytest.raises(RuntimeError, match=r"(?s)page 1.*Undefined control sequence"):
        writer._run([sys.executable, "-c", code], tmp_path)
    writer._run([sys.executable, "-c", "pass"], tmp_path)


def test_a_hung_compiler_is_stopped(tmp_path, monkeypatch):
    """A compiler past its time limit raises, so the machine lock is released.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Shortens the limit.
    """
    import sys

    monkeypatch.setattr(writer, "COMPILE_TIMEOUT_SECONDS", 1.0)
    with pytest.raises(RuntimeError, match="ran past"):
        writer._run([sys.executable, "-c", "import time; time.sleep(20)"], tmp_path)


def test_the_machine_lock_is_exclusive_then_gives_way(monkeypatch, caplog):
    """Held, the lock refuses a second holder; stuck, it warns and lets the block run.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Shortens the wait.
    caplog : pytest.LogCaptureFixture
        Captures the warning.
    """
    import tempfile
    import uuid
    from pathlib import Path

    import os_helper as osh

    name = f"test-{uuid.uuid4().hex}"
    path = Path(tempfile.gettempdir()) / f"autostat-{name}.lock"
    monkeypatch.setattr(writer, "LOCK_WAIT_SECONDS", 0.0)
    try:
        with writer._machine_lock(name):
            with osh.file_lock(str(path)) as held:
                assert not held
            ran = False
            with writer._machine_lock(name):
                ran = True
        assert ran
        assert "running without the lock" in caplog.text
    finally:
        path.unlink(missing_ok=True)


def test_a_p_value_is_flagged_only_when_it_survives_every_comparison():
    """Holm over every statistic of the model: 0.001 survives, 0.03 does not.

    Twelve statistics on two components give a p-value of 0.03 one chance in
    three of appearing under a right model; the original bolded it anyway.
    MMD is never weighed.
    """
    from autostat.checking import ComponentCheck
    from autostat.describe import _flagged

    first = ComponentCheck(0.001, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0)
    second = ComponentCheck(0.5, 0.03, 0.5, 0.5, 0.5, 0.5, 0.0)
    assert _flagged([first, second]) == {(0, "qq_max")}
