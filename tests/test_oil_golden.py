"""Oil without the law of the boiling fractions is what it was before that law was added.

The references (``tests/data/golden_oil``) were written by ``tests/_gen_golden_oil.py`` with the
source before the law.  In the environment that wrote them every array is compared bit for bit,
elsewhere floating-point values to 1e-9 (``tests/_bitwise.py``); the canonical configuration, the
names of the attributes and the declared properties are compared exactly everywhere.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests._bitwise import assert_bitwise, golden_env_matches
from tests._gen_golden_oil import KERNELS, RUNS, kernel_tables, run_case

FOLDER = Path(__file__).resolve().parent / "data" / "golden_oil"
BITWISE = golden_env_matches(FOLDER)


def _same(got, want, name):
    if BITWISE or want.dtype.kind not in "fc":
        assert_bitwise(got, want, name)
    else:
        assert (got.dtype, got.shape) == (want.dtype, want.shape), name
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=name)


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "compiled"])
def test_kernels_are_unchanged(compiled):
    """The four kernels of the other laws, on 250 random particles each.

    Mutants: the evaporated fraction from the state after the masses -> red; the wind of the
    step not handed to MEDSLIK -> red."""
    with np.load(FOLDER / "kernels.npz") as want:
        got = kernel_tables(compiled)
        assert set(got) == set(want.files) == set(KERNELS)
        for name in KERNELS:
            _same(got[name], want[name], name)


@pytest.mark.parametrize("name", RUNS)
def test_runs_are_unchanged(name, tmp_path, monkeypatch):
    """Three runs: every variable, the oil attributes in their order, the canonical configuration
    and the properties.

    Mutants: ``slick_diam_m`` or ``write_fractions`` in the canonical configuration of another law
    -> red; an ``oil_c1`` declared with every record -> red."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "drivers"))
    got = run_case(name, tmp_path)
    with np.load(FOLDER / "runs.npz") as f:
        want = {key.split("__", 1)[1]: f[key] for key in f.files if key.startswith(name + "__")}
    assert set(got) == set(want)
    texts = ("attributes", "config", "properties")
    assert str(got["properties"]) == str(want["properties"])
    assert str(got["config"]) == str(want["config"])
    ours, theirs = (json.loads(str(x["attributes"])) for x in (got, want))
    assert list(ours) == list(theirs)
    for key, value in theirs.items():
        if BITWISE or isinstance(value, str):
            assert ours[key] == value, key
        else:
            np.testing.assert_allclose(ours[key], value, rtol=1e-9, err_msg=key)
    for key in set(want) - set(texts):
        _same(got[key], want[key], key)
