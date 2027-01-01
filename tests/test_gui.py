"""The GUI host: its page, its strings and the checks on what a form sends.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import re
import sys

import pytest
from fastapi.testclient import TestClient

from autostat.cli import command
from autostat.gui import create_gui_app, page, run_options, strings

#: The address the GUI serves; a client must name it, as a browser does.
LOCAL = "http://127.0.0.1:8765"

#: A stand-in Tailwind CLI: writes one rule per class it finds in the content.
STAND_IN_CLI = """\
import glob, json, re, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
source = open(args["--config"]).read()
config = json.loads(source[len("module.exports = "):].rstrip().rstrip(";"))
names = set()
for pattern in config["content"]:
    for path in glob.glob(pattern):
        text = open(path).read()
        for value in re.findall(r'class(?:Name)?\\s*=\\s*"([^"]*)"', text):
            names.update(value.split())
        for value in re.findall(r'"([a-z0-9 :-]+)"', text):
            names.update(value.split())
open(args["--output"], "w").write("/*stand-in*/" + "".join("." + n + "{}" for n in sorted(names)))
"""


@pytest.fixture(autouse=True)
def offline_tailwind(tmp_path, monkeypatch):
    """Compile with a stand-in Tailwind CLI from a temporary cache, offline.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Sets sprezzature-cli-gui's cache and offline switches.
    """
    from sprezzature_cli_gui.tailwind import cli_name

    folder = tmp_path / "tailwind"
    folder.mkdir()
    stand_in = folder / f"0.0.1-{cli_name()}"
    stand_in.write_text(f"#!{sys.executable}\n{STAND_IN_CLI}")
    stand_in.chmod(0o755)
    monkeypatch.setenv("SPREZZATURE_CLI_GUI_CACHE", str(tmp_path))
    monkeypatch.setenv("SPREZZATURE_CLI_GUI_OFFLINE", "1")


@pytest.fixture
def client():
    """A client of the local GUI host.

    Returns
    -------
    fastapi.testclient.TestClient
        The client.
    """
    return TestClient(create_gui_app(), base_url=LOCAL)


def test_the_page_covers_every_option_of_the_command():
    """Each Click option has its field, bar the two a form has no use for."""
    from sprezzature_cli_gui import audit, walk

    html = page()
    assert '<script type="module" src="/run.js"></script>' in html
    missing = {f.subject for f in audit(walk(command, prog="autostat"), html)}
    assert missing <= {"--version", "--json"}


def test_the_page_loads_nothing_from_another_host(client):
    """No CDN: Tailwind is embedded, every script is served by the host itself.

    Parameters
    ----------
    client : fastapi.testclient.TestClient
        Fixture: the GUI host.
    """
    html = client.get("/form").text
    assert re.findall(r'(?:src|href)="(?:https?:)?//', html) == []
    assert "only the utilities this page uses" in html


def test_the_run_panel_classes_are_compiled_into_the_page():
    """Classes run.js adds at run time are in the page's stylesheet."""
    style = page().split("<style>", 1)[1].split("</style>", 1)[0]
    assert ".rounded-full{}" in style and ".list-decimal{}" in style


def test_every_language_has_every_key():
    """English and French translate the same keys, with the same placeholders."""
    from autostat.gui import locales

    table = locales()
    assert table.supported_locales == ["en", "fr"]
    assert table.problems() == []
    for section in table.sections():
        assert all(
            set(by_lang) == {"en", "fr"} for by_lang in table.section(section).values()
        )


def test_an_unknown_language_falls_back_to_english():
    """A browser in German reads the English strings."""
    assert strings("de")["gui.run.button"] == "Run on this machine"


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"path": "x.csv", "shell": "rm -rf /"}, "unknown field"),
        ({"path": "x.csv", "max_depth": "ten"}, "max_depth"),
        ({"path": "x.csv", "report_format": "html"}, "report_format"),
        ({}, "path"),
    ],
)
def test_fields_are_checked_against_the_command(fields, reason):
    """The form gets exactly what the command line accepts, nothing else.

    Parameters
    ----------
    fields : dict
        What a form might send.
    reason : str
        A word the refusal must contain.
    """
    with pytest.raises(ValueError, match=reason):
        run_options(fields)


def test_defaults_come_from_the_command():
    """A field left empty takes the command line's default."""
    options = run_options({"path": "x.csv", "no_check": True})
    assert (options["max_depth"], options["report_format"], options["check"]) == (
        10,
        "markdown",
        False,
    )


def test_a_failed_run_answers_with_the_envelope(client, tmp_path):
    """A missing file is a 422 with a reason, not a crash.

    Parameters
    ----------
    client : fastapi.testclient.TestClient
        Fixture: the GUI host.
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    response = client.post("/run", json={"path": str(tmp_path / "absent.csv")})
    assert (response.status_code, response.json()["error"]["code"]) == (
        422,
        "invalid_input",
    )


def test_files_outside_a_run_are_not_served(client):
    """The host serves only the files of reports it wrote.

    Parameters
    ----------
    client : fastapi.testclient.TestClient
        Fixture: the GUI host.
    """
    assert client.get("/runs/unknown/../../etc/passwd").status_code == 404


def test_the_page_is_built_once_per_host(monkeypatch):
    """Building the page compiles its stylesheet, so a second visit must not.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Counts the builds.
    """
    import autostat.gui as gui

    built = []
    monkeypatch.setattr(gui, "page", lambda: built.append(1) or "page")
    host = TestClient(gui.create_gui_app(), base_url=LOCAL)
    assert [host.get("/form").text, host.get("/form").text] == ["page", "page"]
    assert len(built) == 1


def test_a_page_reached_under_another_host_name_is_refused():
    """DNS rebinding: a foreign name pointed at 127.0.0.1 gets nothing."""
    host = TestClient(create_gui_app(), base_url="http://attacker.example:8765")
    assert host.get("/i18n.json").status_code == 403


@pytest.mark.parametrize("route", ["/run", "/api/runs", "/api/datasets"])
def test_a_post_from_another_site_is_refused(client, route):
    """A page on another site cannot start a run or load a file here.

    Parameters
    ----------
    client : fastapi.testclient.TestClient
        The fixture.
    route : str
        A route that acts.
    """
    attack = {"Origin": "https://attacker.example", "Content-Type": "text/plain"}
    response = client.post(route, content=b'{"path": "x.csv"}', headers=attack)
    assert response.status_code == 403


def test_a_post_from_the_page_itself_goes_through(client):
    """The page's own origin, any loopback spelling, reaches the route.

    Parameters
    ----------
    client : fastapi.testclient.TestClient
        The fixture.
    """
    for origin in (LOCAL, "http://localhost:8765"):
        response = client.post("/run", json={}, headers={"Origin": origin})
        assert response.status_code == 422


def test_a_failed_run_answers_with_an_error_envelope(client, monkeypatch):
    """A run that fails returns 500 with its message, not a bare crash.

    Parameters
    ----------
    client : fastapi.testclient.TestClient
        The fixture.
    monkeypatch : pytest.MonkeyPatch
        Makes the analysis fail.
    """
    import autostat.gui as gui

    def fail(**kwargs):
        """Fail like a search with no candidate that fits.

        Parameters
        ----------
        **kwargs : object
            Ignored.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("no candidate structure could be fitted")

    monkeypatch.setattr(gui, "analyse_file", fail)
    response = client.post("/run", json={"path": "x.csv"})
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "failed",
        "message": "no candidate structure could be fitted",
    }


@pytest.mark.parametrize(
    "fields",
    [
        {"path": "x.csv", "max_depth": [1]},
        {"path": ["a"]},
        {"path": "x.csv", "max_points": 10**9},
        {"path": "x.csv", "seed": -5},
        {"path": "x.csv", "n_jobs": 0},
    ],
)
def test_the_form_refuses_what_the_command_line_refuses(fields):
    """A list, an out-of-range number or zero workers is a ValueError (a 422).

    Parameters
    ----------
    fields : dict
        One malformed form.
    """
    with pytest.raises(ValueError):
        run_options(fields)
