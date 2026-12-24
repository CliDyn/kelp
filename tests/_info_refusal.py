"""The refusal message of ``kelp info`` for the tests that compare it with the
messages of ``load_config`` and ``kelp run``."""
from __future__ import annotations

import contextlib
import io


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
