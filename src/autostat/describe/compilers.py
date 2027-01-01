"""Compile a written report to PDF, one conversion at a time per machine.

What this module does
    It compiles ``report.md`` with md2star's ``md2pdf`` or ``report.tex``
    with ``latexmk``. A missing compiler is a warning. A compiler that
    fails or hangs past :data:`COMPILE_TIMEOUT_SECONDS` raises with the end
    of its output. Markdown conversions hold a machine-wide lock because
    LibreOffice, which md2pdf drives, does not convert two documents at
    once well.

What to patch in a test
    :data:`COMPILE_TIMEOUT_SECONDS` and :data:`LOCK_WAIT_SECONDS` are read
    from this module at call time: patch them here, not on the package.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import contextlib
import logging
import subprocess
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path

import os_helper as osh

LOGGER = logging.getLogger(__name__)


#: Seconds a compiler may run before it counts as failed. A report takes
#: tens of seconds; a LibreOffice that hangs would otherwise hold the
#: machine-wide lock below forever.
COMPILE_TIMEOUT_SECONDS = 600.0


#: Seconds a conversion waits for another process's lock: longer than two
#: attempts of the slowest conversion, so a live holder is always waited for.
LOCK_WAIT_SECONDS = 3 * COMPILE_TIMEOUT_SECONDS


def compile_markdown(source: Path) -> Path | None:
    """Compile a Markdown report to PDF with md2star's ``md2pdf``.

    Parameters
    ----------
    source : pathlib.Path
        The ``report.md`` to compile; its figures sit beside it.

    Returns
    -------
    pathlib.Path or None
        The PDF, or None when md2star is not installed (a warning says so).
    """
    exe = osh.which("md2pdf")
    if exe is None:
        warnings.warn(
            "md2pdf not found (pip install md2star): the Markdown report is "
            "left uncompiled",
            stacklevel=2,
        )
        return None
    target = source.with_suffix(".pdf")
    command = [exe, source.name, "-o", target.name]
    # md2pdf drives LibreOffice, which does not convert two documents at once
    # well: concurrent reports (parallel examples, an API serving several
    # requests) timed out. One conversion at a time across processes, plus
    # one retry for a conversion that still times out.
    with _machine_lock("md2pdf"):
        try:
            _run(command, source.parent)
        except RuntimeError as first:
            LOGGER.warning("md2pdf failed once, retrying: %s", first)
            _run(command, source.parent)
    return target


@contextlib.contextmanager
def _machine_lock(name: str) -> Iterator[None]:
    """Hold a lock shared by every process on this machine.

    Parameters
    ----------
    name : str
        What is being serialised; names the lock file in the temporary
        directory.

    Yields
    ------
    None
        While the lock is held, on POSIX and Windows alike. A holder still
        busy after :data:`LOCK_WAIT_SECONDS` is presumed stuck: a warning says
        so and the block runs without the lock.
    """
    path = Path(tempfile.gettempdir()) / f"autostat-{name}.lock"
    with osh.file_lock(str(path), wait_s=LOCK_WAIT_SECONDS) as held:
        if not held:
            LOGGER.warning(
                "%s still locked after %.0f s: running without the lock",
                path,
                LOCK_WAIT_SECONDS,
            )
        yield


def compile_latex(source: Path) -> Path | None:
    """Compile a LaTeX report to PDF with ``latexmk``, then remove its by-products.

    Parameters
    ----------
    source : pathlib.Path
        The ``report.tex`` to compile; its figures sit beside it.

    Returns
    -------
    pathlib.Path or None
        The PDF, or None when ``latexmk`` is not installed (a warning says so).
    """
    exe = osh.which("latexmk")
    if exe is None:
        warnings.warn(
            "latexmk not found (install a TeX distribution): the LaTeX report "
            "is left uncompiled",
            stacklevel=2,
        )
        return None
    _run(
        [exe, "-pdf", "-interaction=nonstopmode", "-halt-on-error", source.name],
        source.parent,
    )
    _run([exe, "-c", source.name], source.parent)
    return source.with_suffix(".pdf")


def _run(command: list[str], cwd: Path) -> None:
    """Run a compiler and raise with the end of its output when it fails.

    Parameters
    ----------
    command : list of str
        Program and arguments.
    cwd : pathlib.Path
        Working directory.

    Raises
    ------
    RuntimeError
        When the command exits with a non-zero status or runs longer than
        :data:`COMPILE_TIMEOUT_SECONDS`.
    """
    try:
        done = osh.system(
            command,
            cwd=cwd,
            check_exitcode=False,
            timeout=COMPILE_TIMEOUT_SECONDS,
            log=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"{command[0]} ran past {COMPILE_TIMEOUT_SECONDS:.0f} s in {cwd}"
        ) from error
    if done["code"] != 0:
        tail = "\n".join((done["out"] + done["err"]).splitlines()[-20:])
        raise RuntimeError(f"{command[0]} failed in {cwd}:\n{tail}")
