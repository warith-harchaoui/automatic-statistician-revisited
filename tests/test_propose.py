"""Tests of the structure reader and of the proposals a language model makes.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autostat import Experiment, benchmarks, search
from autostat.context import Context
from autostat.propose import Proposer, parse, prompt
from autostat.search import data_shape


@pytest.mark.parametrize("name", benchmarks.names())
def test_every_published_structure_reads_back_to_itself(name):
    """The reader inverts ``structure_key`` on all the 2014 level winners.

    Parameters
    ----------
    name : str
        One of the thirteen series.
    """
    for model in benchmarks.published(name):
        key = model.kernel.simplified().structure_key()
        assert parse(key).structure_key() == key


@pytest.mark.parametrize("text", ["SE +", "Foo + SE", "CP(SE)", "SE SE", "(SE", ""])
def test_a_malformed_structure_is_refused(text):
    """Text that is not a structure raises rather than guessing.

    Parameters
    ----------
    text : str
        Malformed input.
    """
    with pytest.raises(ValueError):
        parse(text)


def test_the_usual_ways_of_writing_a_product_agree():
    """``x``, ``*`` and the multiplication sign read the same."""
    keys = {
        parse(t).structure_key()
        for t in ("SE x Per", "SE * Per", "SE " + chr(0xD7) + " Per")
    }
    assert keys == {"Per x SE"}


def test_the_prompt_carries_the_context_and_the_best_so_far():
    """The model is told the expected cycle, the event and the current best."""
    x = np.linspace(2000, 2010, 50)
    shape = data_shape(x[:, None], np.sin(x), Experiment())
    context = Context.from_dict(
        {
            "cycles": [{"name": "yearly", "period": "1y"}],
            "events": [{"name": "reform", "at": 2005.0}],
        }
    )
    text = prompt(shape, benchmarks.published("01-airline")[:1], context, 3)
    assert "'yearly' of 1 years" in text
    assert "'reform' happened at 2005.00" in text
    assert "BIC" in text and "Propose 3" in text
    assert "CP(a, b, t)" in text and "Per(p)" in text


def test_the_prompt_offers_numbers_only_for_what_the_context_gives():
    """No context, no dated switch or numbered period: guessed dates mislead."""
    x = np.linspace(2000, 2010, 50)
    shape = data_shape(x[:, None], np.sin(x), Experiment())
    blind = prompt(shape, [], None, 3)
    cycles = prompt(
        shape, [], Context.from_dict({"cycles": [{"name": "y", "period": "1y"}]}), 3
    )
    assert ("CP(a, b, t)" in blind, "Per(p)" in blind) == (False, False)
    assert ("CP(a, b, t)" in cycles, "Per(p)" in cycles) == (False, True)


def test_a_chatty_answer_still_gives_its_structures():
    """Numbering, bullets and prose lines are tolerated; bad lines recorded."""
    answer = (
        "Here are some:\n1. Per x SE + WN\n- Lin + SE\n* `CP(SE, SE)`\n2. Per + Per"
    )
    proposer = Proposer(ask=lambda _: answer, count=5)
    kernels = proposer([], {"x_min": [0.0], "x_max": [1.0]}, 0)
    assert [k.structure_key() for k in kernels] == [
        "Per x SE + WN",
        "Lin + SE",
        "CP(SE, SE)",
        "Per + Per",
    ]
    assert proposer.history[0]["rejected"] == ["Here are some:"]
    assert proposer.history[0]["answer"] == answer


def test_a_failing_model_gives_no_proposal_and_no_crash():
    """A language model that errors leaves the search to the grammar."""

    def broken(_: str) -> str:
        """Fail as an unreachable server would.

        Parameters
        ----------
        _ : str
            The prompt, ignored.

        Raises
        ------
        ConnectionError
            Always.
        """
        raise ConnectionError("no server")

    proposer = Proposer(ask=broken)
    assert proposer([], {"x_min": [0.0], "x_max": [1.0]}, 0) == []
    assert "no server" in proposer.history[0]["error"]


def test_a_proposed_structure_is_fitted_beside_the_grammar():
    """A structure the grammar cannot reach in one level is still scored."""
    # Ten years: the search wants five cycles in the span before it keeps
    # a period, so a yearly cycle on four years is out of bounds.
    x = np.linspace(2000, 2010, 80)
    y = np.sin(2 * np.pi * x) + 0.1 * np.random.default_rng(0).standard_normal(80)
    proposer = Proposer(ask=lambda _: "Per x SE + Lin + WN")
    exp = Experiment.abcd_2014(max_depth=1, n_jobs=1, n_rand=3, iters=20)
    result = search(x, y, exp, propose=proposer)
    keys = {m.kernel.simplified().structure_key() for m in result.levels[0]}
    assert "Lin + Per x SE + WN" in keys


def test_a_period_written_by_the_model_becomes_a_starting_value():
    """``Per(0.25)`` starts the cycle at a quarter; malformed periods fail."""
    import math

    kernel = parse("SE + Per(0.25)")
    periods = [k.period for k in kernel.operands if hasattr(k, "period")]
    assert periods == [pytest.approx(math.log(0.25))]
    for bad in ("Per(0)", "Per(", "Per(a)", "SE(1)"):
        with pytest.raises(ValueError):
            parse(bad)


def test_a_proposal_with_a_period_is_kept_beside_the_same_structure():
    """A cycle with a starting period is fitted even if the grammar offers ``Per``."""
    x = np.linspace(2000, 2010, 80)
    y = np.sin(2 * np.pi * x / 0.7) + 0.1 * np.random.default_rng(0).standard_normal(80)
    proposer = Proposer(ask=lambda _: "Per(0.7) + WN")
    # The other parameters still start at random: give them a few starts.
    exp = Experiment.abcd_2014(max_depth=1, n_jobs=1, n_rand=3, iters=50)
    result = search(x, y, exp, propose=proposer)
    periods = [
        math.exp(k.period)
        for m in result.levels[0]
        for k in [m.kernel, *getattr(m.kernel, "operands", [])]
        if getattr(k, "period", None) is not None
    ]
    assert any(abs(p - 0.7) < 0.02 for p in periods)


def test_a_dated_switch_written_by_the_model_becomes_a_starting_value():
    """``CP(a, b, t)`` starts the switch at t, ``CW(a, b, s, e)`` the window."""
    change = parse("CP(SE, SE, 2014.5) + WN")
    window = parse("CW(SE, Lin, 2010, 2012)")
    switch = next(k for k in change.operands if getattr(k, "id", None) == "CP")
    assert switch.location == 2014.5
    assert (window.location, window.width) == (2011.0, pytest.approx(math.log(2)))
    assert parse("CP(SE, SE)").location is None
    assert parse("CP(SE, SE, t=2014.5)").location == 2014.5
    named = parse("CW(SE, Lin, s=2010, e=2012)")
    assert (named.location, named.width) == (window.location, window.width)
    for bad in (
        "CP(SE, SE, 1, 2)",
        "CW(SE, SE, 2012)",
        "CW(SE, SE, 2012, 2010)",
        "CP(SE, SE, t=)",
        "SE = Per",
    ):
        with pytest.raises(ValueError):
            parse(bad)


def test_a_proposal_with_a_date_finds_the_jump():
    """A level jump proposed at its date is fitted there."""
    x = np.linspace(2000, 2010, 80)
    noise = 0.1 * np.random.default_rng(0).standard_normal(80)
    y = np.where(x > 2006.3, 2.0, 0.0) + noise
    proposer = Proposer(ask=lambda _: "CP(C, C, 2006.3) + WN")
    exp = Experiment.abcd_2014(max_depth=1, n_jobs=1, n_rand=3, iters=50)
    result = search(x, y, exp, propose=proposer)
    locations = [
        k.location
        for m in result.levels[0]
        for k in [m.kernel, *getattr(m.kernel, "operands", [])]
        if getattr(k, "id", None) == "CP"
    ]
    assert any(abs(t - 2006.3) < 0.1 for t in locations)


@pytest.fixture
def fake_ollama():
    """Serve ``/api/generate`` on a free local port, like an Ollama server.

    Yields
    ------
    tuple
        The base URL, then a dict: the test sets its ``status``; its
        ``body`` records the last request.
    """
    import http.server
    import json
    import threading

    state: dict = {"status": 200, "body": None}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            """Record the request; answer with the status the test set."""
            length = int(self.headers["Content-Length"])
            state["body"] = json.loads(self.rfile.read(length))
            answer = json.dumps({"response": "SE + PER"}).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            """Keep the test output quiet.

            Parameters
            ----------
            *args : object
                The format and its values, unused.
            """

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()


def test_the_ollama_client_sends_one_prompt_and_reads_the_answer(fake_ollama):
    """The request carries model, prompt and temperature; the answer is its text.

    Parameters
    ----------
    fake_ollama : tuple
        A local stand-in for the Ollama server.
    """
    from autostat.propose import ollama

    host, state = fake_ollama
    assert ollama("m", host=host, temperature=0.3, timeout=10)("hi") == "SE + PER"
    assert state["body"] == {
        "model": "m",
        "prompt": "hi",
        "stream": False,
        "options": {"temperature": 0.3},
    }


def test_an_ollama_error_status_raises_an_os_error(fake_ollama):
    """A 5xx answer is a failure the proposer logs, never a proposal.

    Parameters
    ----------
    fake_ollama : tuple
        A local stand-in for the Ollama server.
    """
    from autostat.propose import ollama

    host, state = fake_ollama
    state["status"] = 500
    with pytest.raises(OSError):
        ollama("m", host=host, timeout=10)("hi")


def test_a_proposer_leaves_the_search_duration_intact():
    """The search records its own wall-clock time, not the machine's uptime.

    A loop variable once reused the name of the start time, so a search with
    a proposer saved ``perf_counter() - True`` as its duration.
    """
    import time

    x = np.linspace(2000, 2010, 40)
    y = np.sin(2 * np.pi * x) + 0.1 * np.random.default_rng(0).standard_normal(40)
    proposer = Proposer(ask=lambda _: "Per(1.0) + WN")
    exp = Experiment.abcd_2014(max_depth=1, n_jobs=1, n_rand=2, iters=10)
    tic = time.perf_counter()
    result = search(x, y, exp, propose=proposer)
    assert 0 < result.seconds <= time.perf_counter() - tic


def test_a_bug_in_the_prompt_is_raised_not_blamed_on_the_model():
    """Only the call to the model is forgiven; a malformed summary raises."""
    proposer = Proposer(ask=lambda _: "SE")
    with pytest.raises(KeyError):
        proposer([], {}, 0)
