"""The refusal message of ``kelp info`` for the tests that compare it with the
messages of ``load_config`` and ``kelp run``, and the refusal of ``kelp run`` itself."""
from __future__ import annotations

import contextlib
import io
import re
from types import SimpleNamespace
from unittest import mock


def info_error(cfg) -> str:
    """The message ``kelp info cfg`` refuses ``cfg`` with: the command exits with
    status 1 and prints one ``error: <message>`` line to stderr (no traceback), after the
    warnings of the run, if any."""
    from kelp.cli.main import main
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        rc = main(["info", str(cfg)])
    text = err.getvalue()
    assert rc == 1, (rc, text)
    assert "Traceback" not in text, text
    while text.startswith("warning: "):
        text = text.partition("\n")[2]
    assert text.startswith("error: ") and text.endswith("\n"), text
    return text[len("error: "):-1]


@contextlib.contextmanager
def refusal(kind=ValueError, match=None):
    """``pytest.raises`` for ``kelp run`` in this process, which turns a refusal into one line
    ``error: ...`` and exit status 1: ``value`` of the result is the error behind that line.

    The body may assert exit status 0 (the helpers that run a configuration do).  An error that is
    no refusal (a file that is not there) comes out of the command and is taken from there."""
    from kelp.cli import main as cli
    said, text = SimpleNamespace(value=None), cli._message

    def keep(exc):
        said.value = exc
        return text(exc)

    with mock.patch.object(cli, "_message", keep):
        try:
            yield said
        except AssertionError:
            if said.value is None:
                raise
        except kind as exc:
            assert not cli._refused_by_kelp(exc), f"kelp run did not catch {exc!r}"
            said.value = exc
    assert isinstance(said.value, kind), f"kelp run was not refused with {kind}: {said.value!r}"
    assert match is None or re.search(match, str(said.value)), (match, str(said.value))
