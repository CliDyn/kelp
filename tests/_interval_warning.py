"""The warnings of a run whose records are far apart, those of ``kelp info`` as well."""
from __future__ import annotations

import contextlib
import io
import warnings

GIST = ("interval between records", "records of the ice velocity are up to")


def interval_warnings(cfg) -> list:
    """The texts on record intervals of the run of ``cfg``, which goes to its end; ``kelp info``
    prints each of them."""
    from kelp.cli.main import main
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert main(["info", str(cfg)]) == 0
    info = out.getvalue() + "\n".join(str(w.message) for w in caught)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(load_config(str(cfg)))
    texts = [t for t in (str(w.message) for w in caught) if any(g in t for g in GIST)]
    assert len(set(texts)) == len(texts), texts
    for text in texts:
        assert text in info, (text, info)
    return texts


def long_interval(module: str, key: str, limit: int) -> str:
    """The end of the warning of a module with a key for its limit."""
    return (f"longer than the {limit} s of modules.{module}.{key}; the run interpolates linearly "
            f"in time between the records and misses all that is shorter (a larger {key} silences "
            "this warning)")
