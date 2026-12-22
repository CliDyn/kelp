"""Configured runs with ``modules.regulated_sinking`` against expected numbers.

Cells in the still water of the one-column case of ``tests/_fouling_runs.py``, released at the
surface: only their own sinking speed, which follows a sinking index, moves them; the index follows
the dissolved inorganic nitrogen (DIN) of every step's start.  The expected values are those of
``tests/_biofouling_cases.py``; they come from the published equations, replayed without this
package.

* Both laws without DIN for 48 hours; DIN that runs out between two records, with steps of half a
  record; a record without DIN.
* A cut run equals the uncut run; a backward run is refused; the text of ``kelp info``.

Each test names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests import _biofouling_cases as cases
from tests import _fouling_runs as fr

COUNTERS = ("rs_invalid_din_steps", "rs_layer_cross_steps")
SUMMARY = ("regulated_sinking: {} particle-steps with an invalid DIN sample so far (index held), "
           "{} with a layer crossing so far")
#: 5 mmol m-3 up to record 23 and none from record 24 on
RUNS_OUT = [5.0] * 24 + [0.0] * 26


@pytest.fixture(scope="module", autouse=True)
def generated(tmp_path_factory):
    """The drivers of every run of this file go into one folder of the test session."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _check(t: dict, rows: dict) -> None:
    """The store at the end of every step of a table ``{step: (rs_s, rs_w, z)}``."""
    assert (t["status"] == 1).all()
    fr.check_rows(t, {g: ("ALIVE", z, s, w) for g, (s, w, z) in rows.items()}, ("rs_s", "rs_w"))


@pytest.mark.parametrize("law, rows, own", [
    ("relax", cases.RS1, {"k_n": 1.95}),
    ("logistic", cases.RS1L, {"n_dep": 0.5, "tau_r": 24.0, "s_floor": 1.0 / 101.0})],
    ids=["relax", "logistic"])
def test_no_nitrogen(law, rows, own, tmp_path):
    """No DIN for 48 hours: the index rises towards 1 with either law, and the cells sink about
    1.2 m (relax) or 7 cm (logistic).  The attributes name the law and its own settings only.

    Mutants: the relaxation time of the relax law doubled -> red; the logistic law without its
    smallest index -> red (it never leaves 0)."""
    t = fr.run(fr.rs_run(tmp_path / "run", {"law": law}))
    _check(t, rows)
    assert fr.counters(t, COUNTERS) == (0, 0)
    head = "regulated_sinking_"
    attrs = {k[len(head):]: v for k, v in t["attrs"].items() if k.startswith(head)}
    assert attrs["law"] == law
    assert {k: v for k, v in attrs.items()
            if k in ("k_n", "n_dep", "tau_r", "s_floor")} == own


def test_nitrogen_runs_out(tmp_path):
    """Steps of half an hour, DIN 5 at record 23 and none at record 24: step 47 starts between the
    two and reads 2.5; step 48 is the first without DIN.

    Mutant: DIN taken half an hour late, at the end of the step -> red."""
    t = fr.run(fr.rs_run(tmp_path / "run", din=RUNS_OUT, dt=1800.0, n_steps=96))
    _check(t, cases.RS2)


def test_record_without_nitrogen(tmp_path):
    """No DIN value at record 10: the index and the speed are held over that step, which is counted
    and named in the run log; the cells go on sinking.

    Mutant: the missing sample read as no DIN -> red."""
    t = fr.run(fr.rs_run(tmp_path / "run", din=fr.series(0.0, 26, {10: np.nan}), n_steps=24))
    _check(t, cases.RS3)
    assert t["rs_s"][0, 10] == t["rs_s"][0, 9] and t["z"][0, 10] > t["z"][0, 9]
    assert fr.counters(t, COUNTERS) == (cases.RS3_INVALID_DIN_STEPS, 0)
    assert t["log"].splitlines().count(SUMMARY.format(cases.RS3_INVALID_DIN_STEPS, 0)) == 1


def test_restart(tmp_path):
    """The run whose DIN runs out, cut every 5 steps (19 legs): the uncut store and restart bit for
    bit.

    Mutant: the index at the start of a leg set back to its first value -> red."""
    kw = dict(din=RUNS_OUT, dt=1800.0, n_steps=96, output="out.zarr")
    whole = fr.uncut(fr.rs_run(tmp_path / "whole", **kw))
    cut = fr.rs_run(tmp_path / "cut", **kw)
    assert fr.legs(cut, 5) == [75] * 18 + [0]
    fr.assert_same_outputs(cut.parent, whole, "cut every 5 steps")
    _check(fr.read(cut.parent / "out.zarr"), cases.RS2)


def test_backward_refused(tmp_path):
    """``time_dir: -1`` is refused by the module before anything is written, with one text in
    ``kelp run`` and ``kelp info``, also with the bed outcome that a backward run could have.

    Mutant: the module allows backward runs -> red."""
    cfg = fr.rs_run(tmp_path / "run", {"bed_outcome": "clamp_alive"}, n_steps=2,
                    mode={"time_dir": -1.0}, time_={"start_time_idx": 3})
    assert "regulated_sinking" in fr.refused_backward(cfg)


INFO_BLOCK = [
    "      properties:    rs_invalid_din_steps int32 initial 0, rs_layer_cross_steps int32 initial "
    "0, rs_s float64 initial 0.0, rs_w float64 initial 0.0",
    "      output:        rs_s, rs_w",
    "      per trajectory: rs_invalid_din_steps, rs_layer_cross_steps",
    "      writes:        boundary.bottom, extras.rs_invalid_din_steps, "
    "extras.rs_layer_cross_steps, extras.rs_s, extras.rs_w, velocity.vertical",
    "      reads:         none",
    "      backward:      refuse",
    "      capability:    allowed (row default)",
    "      outcomes:      surface clamp_alive, bottom to_settled"]
INFO_COLUMN = "  Column step:       N_sub 1, dt_sub 3600 s, 1 vertical velocity term"
INFO_NOTE = ("  modules.regulated_sinking: law relax, w 0 .. 1.1 m/d, tau 25 h, k_n 1.95, s0 0; "
             "din DIN (factor 1.0); guard w_max 1.27315e-05 m/s, layer_fraction 0.5")


def test_info(tmp_path):
    """The block of ``kelp info``, the column step and the line on the law, the DIN and the guard;
    the run log prints the same line once.

    Mutant: the factor of the DIN left out of the line -> red."""
    cfg = fr.rs_run(tmp_path / "run", n_steps=1)
    lines, block = fr.info_block(cfg, "regulated_sinking")
    assert block == INFO_BLOCK
    assert lines.count(INFO_COLUMN) == 1 and lines.count(INFO_NOTE) == 1
    assert fr.run(cfg)["log"].splitlines().count(INFO_NOTE) == 1
