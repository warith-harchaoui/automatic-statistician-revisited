"""The extrapolation benchmark reproduces the 2014 paper's table.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
# The benchmark's scripts import one another by name.
sys.path.insert(0, str(ROOT / "benchmark"))
_spec = importlib.util.spec_from_file_location("score", ROOT / "benchmark" / "score.py")
score = importlib.util.module_from_spec(_spec)
# Registered before execution: dataclasses and pickling look modules up by name.
sys.modules["score"] = score
_spec.loader.exec_module(score)

import joint_bands  # noqa: E402


def test_the_paper_table_is_reproduced_from_the_published_predictions():
    """Standardised RMSE recomputed from the 2014 predictions equals the paper's."""
    assert score.paper_check() < 1e-6


@pytest.mark.parametrize("name", sorted(score.test_values()["dataset"].unique()))
def test_the_published_actuals_are_the_held_out_values(name):
    """The 2014 predictions and the held-out values in series.parquet agree.

    Parameters
    ----------
    name : str
        Series name, one per held-out dataset.
    """
    published = score.published()
    actual = published[(published.dataset == name) & (published.method == "SE")][
        "actual"
    ]
    expected = score.test_values().query("dataset == @name")["actual"]
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())


def test_the_benchmark_has_thirteen_series():
    """The 2014 paper scored thirteen series."""
    assert score.test_values()["dataset"].nunique() == 13


def test_nine_published_methods_cover_every_series():
    """Every 2014 method has a forecast for every series."""
    counts = score.published().groupby("method")["dataset"].nunique()
    assert (len(counts), set(counts)) == (9, {13})


def test_rmse_of_a_perfect_forecast_is_zero():
    """The RMSE helper returns zero when prediction equals actual."""
    frame = pd.DataFrame(
        {
            "dataset": ["a"] * 3,
            "method": ["m"] * 3,
            "step": [0, 1, 2],
            "actual": [1.0, 2.0, 3.0],
            "prediction": [1.0, 2.0, 3.0],
        }
    )
    assert score.rmse_table(frame).loc["a", "m"] == 0.0


def test_a_method_far_ahead_is_separated_and_twins_are_tied():
    """Resolution separates a clear gap and ties two identical methods.

    On thirteen series, one method twice as good everywhere is the only
    one that leads; a copy of another method is tied with it, never with
    the leader.
    """
    rng = np.random.default_rng(1)
    base = 2.0 + rng.random(13)
    table = pd.DataFrame({"good": np.ones(13), "a": base, "b": base})
    resolved = score.resolution(table, n_boot=500)
    assert resolved.loc["good", "p_best"] == 1.0
    assert resolved["tied"].tolist() == [True, False, False]
    assert resolved.loc["a", "p_best"] == resolved.loc["b", "p_best"] == 0.0
    assert resolved["p_best"].sum() == pytest.approx(1.0)


def test_close_methods_on_few_series_cannot_be_ranked():
    """Two methods trading wins on the series are tied, each leading at times."""
    table = pd.DataFrame({"x": [1.0, 1.2] * 6 + [1.0], "y": [1.2, 1.0] * 6 + [1.1]})
    resolved = score.resolution(table, n_boot=500)
    assert resolved["tied"].all()
    assert 0 < resolved.loc["y", "p_best"] < 1
    assert (resolved["low"] <= resolved["high"]).all()


def _script(name: str, path: Path):
    """Import a benchmark script as a module.

    Parameters
    ----------
    name : str
        Module name to register.
    path : pathlib.Path
        The script.

    Returns
    -------
    module
        The executed script.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_rebuild_hashes_its_inputs_in_sha256(tmp_path):
    """``make_parquet.sha256`` is SHA-256: its digests are published in JSON.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    import hashlib

    make_parquet = _script("make_parquet", ROOT / "benchmark" / "make_parquet.py")
    path = tmp_path / "input.bin"
    path.write_bytes(bytes(range(256)) * 5000)
    assert make_parquet.sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def source():
    """Serve one file on a free local port; the test sets the status.

    Yields
    ------
    tuple
        The file's URL, then a dict holding the ``status``, the ``body`` and
        the ``agent`` of the last request.
    """
    import http.server
    import threading

    state: dict = {"status": 200, "body": b"date,value\n2026-01-01,1.5\n"}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            """Serve the file with the status the test set."""
            state["agent"] = self.headers["User-Agent"]
            self.send_response(state["status"])
            self.send_header("Content-Length", str(len(state["body"])))
            self.end_headers()
            self.wfile.write(state["body"])

        def log_message(self, *args):
            """Keep the test output quiet.

            Parameters
            ----------
            *args : object
                The format and its values, unused.
            """

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/series.csv", state
    finally:
        server.shutdown()
        server.server_close()


def test_a_download_records_its_sha256_and_sends_the_agent(source, monkeypatch):
    """Provenance keeps the SHA-256 of the bytes served; the User-Agent is honest.

    Parameters
    ----------
    source : tuple
        A local file server.
    monkeypatch : pytest.MonkeyPatch
        Removes the pause between requests.
    """
    import hashlib

    make_data = _script("make_data", ROOT / "benchmark" / "recent" / "make_data.py")
    monkeypatch.setattr(make_data.time, "sleep", lambda _: None)
    url, state = source
    record: list[dict] = []
    assert make_data.fetch(url, record) == state["body"].decode()
    assert record[0]["sha256"] == hashlib.sha256(state["body"]).hexdigest()
    assert record[0]["url"] == url
    assert state["agent"] == make_data.AGENT


def test_a_refused_download_stops_the_build(source, monkeypatch):
    """An HTTP error is a refusal: nothing more is asked of any server.

    Parameters
    ----------
    source : tuple
        A local file server.
    monkeypatch : pytest.MonkeyPatch
        Removes the pause between requests.
    """
    make_data = _script("make_data", ROOT / "benchmark" / "recent" / "make_data.py")
    monkeypatch.setattr(make_data.time, "sleep", lambda _: None)
    url, state = source
    state["status"] = 503
    record: list[dict] = []
    with pytest.raises(make_data.Refused, match="503"):
        make_data.fetch(url, record)
    assert record == []


def _steps(dataset: str, method: str, predictions: list[float]) -> pd.DataFrame:
    """A forecast frame scored against actual values ``1, 2, ...``.

    Parameters
    ----------
    dataset, method : str
        Keys of every row.
    predictions : list of float
        One prediction per step.

    Returns
    -------
    pandas.DataFrame
        Columns ``dataset, method, step, actual, prediction``.
    """
    n = len(predictions)
    return pd.DataFrame(
        {
            "dataset": [dataset] * n,
            "method": [method] * n,
            "step": range(n),
            "actual": np.arange(1.0, n + 1),
            "prediction": predictions,
        }
    )


def test_a_nan_step_makes_the_series_unscored_not_perfect():
    """A forecast that gives up halfway does not score on its finite steps.

    Pandas skips NaN in a mean, so ``[1, 2, nan, nan]`` against ``1..4``
    used to score an RMSE of 0, the best possible, then divide every other
    method by it.
    """
    table = score.rmse_table(_steps("a", "m", [1.0, 2.0, np.nan, np.nan]))
    assert np.isnan(table.loc["a", "m"])


def test_a_partial_or_non_finite_forecast_is_dropped_with_its_reason():
    """Every series needs every held-out step, each one finite."""
    actual = pd.DataFrame(
        {
            "dataset": ["a"] * 3 + ["b"] * 3 + ["c"] * 2,
            "step": [0, 1, 2, 0, 1, 2, 0, 1],
            "actual": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0],
        }
    )
    frame = pd.DataFrame(
        {
            "dataset": ["a"] * 3 + ["b"] * 2,
            "step": [0, 1, 2, 0, 1],
            "prediction": [1.0, 2.0, 3.0, 1.0, np.inf],
        }
    )
    kept, problems = score.complete_forecasts(frame, actual)
    assert sorted(kept["dataset"].unique()) == ["a"]
    assert set(problems) == {"b", "c"}
    assert "1 of 3 steps" in problems["b"]
    assert "not run" in problems["c"]


def _run_2026():
    """Import ``benchmark/run_2026.py`` without running it.

    Returns
    -------
    module
        The script.
    """
    return _script("run_2026", ROOT / "benchmark" / "run_2026.py")


def _series(bench, name: str):
    """A three-point series with a two-point horizon.

    Parameters
    ----------
    bench : module
        ``run_2026``.
    name : str
        Its name.

    Returns
    -------
    Series
        The series.
    """
    x = np.arange(3.0)
    return bench.Series(name, x, x, x[:2] + 3, x[:2], season=1)


def test_a_short_forecast_keeps_no_rows_and_is_a_failure(tmp_path, monkeypatch):
    """A method returning fewer points than the horizon leaves no partial rows.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Stands in for the results folder.
    monkeypatch : pytest.MonkeyPatch
        Points the script at it.
    """
    bench = _run_2026()
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    method = bench.Method("test", lambda s: (np.ones(1), None, None))
    bench.run_method("short", method, [_series(bench, "a")])
    assert pd.read_parquet(tmp_path / "short.parquet").empty
    record = json.loads((tmp_path / "short.json").read_text())
    assert "1 of 2" in record["failures"]["a"]


def test_a_run_on_some_series_keeps_the_others(tmp_path, monkeypatch):
    """``--series b`` replaces b's rows and keeps a's, with a's failures.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Stands in for the results folder.
    monkeypatch : pytest.MonkeyPatch
        Points the script at it.
    """
    bench = _run_2026()
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    good = bench.Method("test", lambda s: (np.zeros(2), None, None))
    bench.run_method("m", good, [_series(bench, "a"), _series(bench, "b")])
    bench.run_method("m", good, [_series(bench, "b")])
    table = pd.read_parquet(tmp_path / "m.parquet")
    assert sorted(table["dataset"].unique()) == ["a", "b"]
    assert len(table) == 4


def test_a_run_on_some_series_keeps_what_the_others_recorded(tmp_path, monkeypatch):
    """The JSON keeps a's record when ``--series b`` runs, even if b fails.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Stands in for the results folder.
    monkeypatch : pytest.MonkeyPatch
        Points the script at it.
    """
    bench = _run_2026()
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    good = bench.Method("test", lambda s: (np.zeros(2), None, None, {"from": s.name}))
    short = bench.Method("test", lambda s: (np.zeros(1), None, None, {"from": s.name}))
    bench.run_method("m", good, [_series(bench, "a"), _series(bench, "b")])
    bench.run_method("m", short, [_series(bench, "b")])
    record = json.loads((tmp_path / "m.json").read_text())
    assert record["tuning"] == {"a": {"from": "a"}}


def test_a_kept_search_is_reused_only_for_the_same_inputs(tmp_path, monkeypatch):
    """Changed data trigger a new search; the same data read the kept one.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Stands in for the results folder.
    monkeypatch : pytest.MonkeyPatch
        Points the script at it and counts the searches.
    """
    import autostat

    bench = _run_2026()
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    calls, original = [], autostat.search

    def counted(x, y, exp):
        """Count searches, returning a tiny real one.

        Parameters
        ----------
        x, y : numpy.ndarray
            The data.
        exp : autostat.Experiment
            The settings.

        Returns
        -------
        autostat.SearchResult
            The search.
        """
        calls.append(len(y))
        return original(x, y, exp)

    monkeypatch.setattr(autostat, "search", counted)
    x = np.linspace(0, 1, 12)
    one = bench.Series("s", x, np.sin(6 * x), x[:2] + 1, x[:2], season=1)
    two = bench.Series("s", x, np.cos(6 * x), x[:2] + 1, x[:2], season=1)
    bench._search("abcd_2014", 1, 1, one)
    bench._search("abcd_2014", 1, 1, one)
    bench._search("abcd_2014", 1, 1, two)
    assert calls == [12, 12]


def test_holm_matches_its_step_down_definition():
    """Sorted p-values times m, m - 1, ... then made monotone, capped at 1."""
    raw = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert score.holm(raw).round(6).to_dict() == {
        "a": 0.04,
        "b": 0.09,
        "c": 0.09,
        "d": 0.5,
    }


def test_the_relative_reading_separates_only_what_the_series_support():
    """A method twice as good on every series is separated; a near twin is not."""
    rng = np.random.default_rng(0)
    base = 1.0 + rng.random(13)
    rmse = pd.DataFrame(
        {
            "seasonal_naive": base,
            "good": base / 2,
            "twin": base / 2 * (1 + 0.01 * rng.standard_normal(13)),
            "bad": base * 2,
        }
    )
    reading = score.relative_reading(rmse)
    assert reading.loc["seasonal_naive", "relative"] == pytest.approx(1.0)
    assert reading.loc["bad", "relative"] == pytest.approx(2.0)
    assert reading.loc["bad", "separated"]
    assert not reading.loc[["good", "twin"], "separated"].any()


def test_a_band_that_misses_one_step_does_not_hold_the_tail():
    """A tail counts only when every step is inside, widened or not."""
    interval = pd.DataFrame(
        {
            "method": "m",
            "dataset": ["a", "a", "b", "b"],
            "actual": [0.0, 1.5, 0.0, 4.0],
            "lower": -1.0,
            "upper": 1.0,
        }
    )
    # Widened twice, the band of each series is [-2, 2]: it holds a, not b.
    posterior = {s: {"simultaneous_factor": 2.0} for s in "ab"}
    records = {"m": {"band": 0.9, "posterior": posterior}}
    lines = joint_bands.whole_tails(interval, records, pd.Series({"a": 1.0, "b": 0.5}))
    # Each band is 2 wide: 2 one-step changes on a, 4 on b, 3 at the median.
    assert "| m | 0 of 2 | 3.0 | 1 of 2 | 6.0 |" in lines


def test_a_method_without_joint_draws_has_no_simultaneous_count():
    """The last column stays empty and the nominal level of a band is named."""
    interval = pd.DataFrame(
        {
            "method": "m",
            "dataset": ["a"],
            "actual": [0.0],
            "lower": [-1.0],
            "upper": [1.0],
        }
    )
    lines = joint_bands.whole_tails(
        interval, {"m": {"band": 0.8}}, pd.Series({"a": 1.0})
    )
    assert "| m (80 % band) | 1 of 1 | 2.0 |  |  |" in lines


def test_a_band_of_zero_width_holds_only_an_exact_tail():
    """No step is skipped when the band has no width."""
    interval = pd.DataFrame(
        {
            "method": "m",
            "dataset": ["a", "a", "b", "b"],
            "actual": [1.0, 1.0, 1.0, 2.0],
            "lower": 1.0,
            "upper": 1.0,
        }
    )
    lines = joint_bands.whole_tails(
        interval, {"m": {}}, pd.Series({"a": 1.0, "b": 1.0})
    )
    assert "| m | 1 of 2 | 0.0 |  |  |" in lines


def test_the_simultaneous_factor_holds_nine_draws_in_ten():
    """Independent steps need a wider band than one step; a shared move does not."""
    rng = np.random.default_rng(0)
    steps = rng.standard_normal((20_000, 10))
    half = np.full(10, 1.645)
    alone = joint_bands.simultaneous_factor(steps[:, :1], np.zeros(1), half[:1])
    independent = joint_bands.simultaneous_factor(steps, np.zeros(10), half)
    shared = joint_bands.simultaneous_factor(
        np.repeat(steps[:, :1], 10, axis=1), np.zeros(10), half
    )
    assert alone == pytest.approx(1.0, abs=0.02)
    assert shared == pytest.approx(1.0, abs=0.02)
    # 0.9 ** (1 / 10) two-sided is 2.56 standard deviations.
    assert independent == pytest.approx(2.56 / 1.645, abs=0.02)


def test_draws_that_are_not_finite_are_refused():
    """A factor read on broken draws would pass for a band."""
    with pytest.raises(ValueError, match="finite"):
        joint_bands.simultaneous_factor(
            np.full((5, 2), np.nan), np.zeros(2), np.ones(2)
        )


def test_the_port_records_the_widening_of_its_band(tmp_path, monkeypatch):
    """The structure search draws whole tails from its joint covariance.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Stands in for the results folder.
    monkeypatch : pytest.MonkeyPatch
        Points the script at it.
    """
    bench = _run_2026()
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    x = np.linspace(0, 1, 12)
    s = bench.Series("s", x, np.sin(6 * x), x[:4] + 1.1, x[:4], season=1)
    method = bench.registry(1, 1)["abcd_2014_port"]
    bench.run_method("abcd_2014_port", method, [s])
    record = json.loads((tmp_path / "abcd_2014_port.json").read_text())
    assert record["posterior"]["s"]["simultaneous_factor"] >= 0.95
