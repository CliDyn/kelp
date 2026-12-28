"""Runs of ``biofouling`` and ``regulated_sinking`` on the one-column case (not collected).

The case of the numbers in ``tests/_biofouling_cases.py``: still water over a flat bed
(``tests/_column_mesh.py``) with interfaces at 0, 5, 15, 30, 60 and 100 m, hourly records of
scalars that are the same at every depth and node, Euler steps, no diffusion, output every step.
:func:`bf_run` and :func:`rs_run` write a run with the settings of the two base runs and the
named changes; :func:`run` and :func:`cli` execute it; :func:`check_rows` compares the store with
the table of a case.
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus
from tests._info_refusal import refusal
from tests import _column_mesh as cm

REPO = Path(__file__).resolve().parents[1]
HOUR = 3600.0
LEVELS = (0.0, 5.0, 15.0, 30.0, 60.0, 100.0)
ENDS = {"surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}
#: the base run of ``biofouling``
BF = {"r_pl": 1e-3, "rho_pl": 920.0, "a0": 4.5e11, "algae_vars": ["DiaC"], "npp_vars": ["NPP"],
      "npp_units": "mmol_m3_d", **ENDS}
BF_SCALARS = {"temp": (25.0, "degC"), "salt": (35.0, "psu"), "DiaC": (1.0, "mmol m-3"),
              "NPP": (0.8, None)}
#: the base run of ``regulated_sinking``
RS = {"law": "relax", **ENDS}
#: the tolerances of ``bf_a``, ``bf_w``, ``rs_s``, ``rs_w`` and of ``z``
PROPERTY_TOL = {"rtol": 1e-12, "atol": 0.0}
Z_TOL = {"rtol": 1e-10, "atol": 1e-12}
BF_COUNTERS = ("bf_invalid_ts_steps", "bf_invalid_bgc_steps", "bf_layer_cross_steps")


def series(value, n_time: int, changes=()) -> list:
    """``n_time`` records of ``value``, or the sequence itself, with changes ``{record: value}``."""
    out = [float(v) for v in value] if np.ndim(value) else [float(value)] * n_time
    for record, other in dict(changes).items():
        out[record] = float(other)
    return out


def edit(cfg: Path, change) -> Path:
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    change(doc)
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def _column(workdir, modules, scalars, *, seeds, dt, n_steps, levels, n_time, streams, data, **kw):
    n_time = int(np.ceil(n_steps * dt / HOUR)) + 2 if n_time is None else n_time
    files = cm.column_files(
        workdir, levels, n_time=n_time,
        scalars={name: (series(value, n_time), units) for name, (value, units) in scalars.items()})
    cfg = cm.column_config(workdir, *files, seeds, dt=dt, n_steps=n_steps, modules=modules, **kw)
    extra = dict(data or {})
    if streams is not None:
        extra["aux_streams"] = {"bgc": {"reader": "fesom2", "path": str(files[1]),
                                        "time_averaging": "instant", "variables": streams}}
    return edit(cfg, lambda doc: doc["data"].update(extra)) if extra else cfg


def bf_run(workdir, changes=None, *, drop=(), scalars=None, nan_at=None, seeds=None, dt=HOUR,
           n_steps=14, levels=LEVELS, n_time=None, streams=None, data=None, beside=None,
           **kw) -> Path:
    """The YAML of the base run of ``biofouling`` with ``changes`` of its section (``drop``:
    without these keys) and of the ``scalars`` of the file (None: not written).  ``nan_at`` is
    ``(variable, record)`` without data; ``streams`` maps the roles of a stream
    ``bgc`` that reads the same file; ``beside`` holds further module
    sections; other keywords go to ``column_config``."""
    section = {k: v for k, v in {**BF, **(changes or {})}.items() if k not in drop}
    scalars = {k: v for k, v in {**BF_SCALARS, **(scalars or {})}.items() if v is not None}
    if nan_at is not None:
        name, record = nan_at
        n_time = n_time or int(np.ceil(n_steps * dt / HOUR)) + 2
        scalars[name] = (series(scalars[name][0], n_time, {record: np.nan}), scalars[name][1])
    return _column(workdir, {"biofouling": copy.deepcopy(section), **(beside or {})}, scalars,
                   seeds=cm.seed_rows([0.0]) if seeds is None else seeds, dt=dt, n_steps=n_steps,
                   levels=levels, n_time=n_time, streams=streams, data=data, **kw)


def rs_run(workdir, changes=None, *, din=0.0, seeds=None, dt=HOUR, n_steps=48, n_time=None,
           **kw) -> Path:
    """The YAML of the base run of ``regulated_sinking`` with ``changes`` of its section; ``din``
    is one value or one per record."""
    return _column(workdir, {"regulated_sinking": {**RS, **(changes or {})}},
                   {"DIN": (din, "mmol m-3")},
                   seeds=cm.seed_rows([0.0]) if seeds is None else seeds, dt=dt, n_steps=n_steps,
                   levels=LEVELS, n_time=len(din) if np.ndim(din) else n_time, streams=None,
                   data=None, **kw)


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------

def quietly(call) -> str:
    """The text ``call`` prints, its warnings silenced."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call()
    return out.getvalue()


def read(path) -> dict:
    """The arrays of a trajectory store (record ``g``: the end of step ``g``) and its attributes."""
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        return {**{k: np.asarray(v.values) for k, v in ds.variables.items()},
                "attrs": dict(ds.attrs)}


def execute(cfg: Path) -> tuple:
    """Run ``cfg`` through ``run_tracking``: ``(output path, run log, texts of the warnings)``."""
    from kelp.tracking import run_tracking
    config, log = load_config(str(cfg)), io.StringIO()
    with contextlib.redirect_stdout(log), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(config)
    return config.data.output_path, log.getvalue(), [str(w.message) for w in caught]


def run(cfg: Path) -> dict:
    """:func:`read` of the store of :func:`execute`, with its ``log`` and ``warnings``."""
    path, log, caught = execute(cfg)
    return {**read(path), "log": log, "warnings": caught}


def uncut(cfg: Path) -> dict:
    """The uncut run in resume mode: the paths ``traj`` and ``restart``."""
    from tests import _column_runs as cr
    out = {}
    quietly(lambda: out.update(cr.run(cfg)))
    return out


def assert_same_outputs(folder: Path, whole: dict, label: str) -> None:
    """The stores ``out.zarr`` and ``out_restart.nc`` of ``folder`` equal those of
    :func:`uncut` bit for bit, attributes included; the run records are left out, since they hold
    the paths and times of the input files of each folder."""
    from tests import _resume_helpers as rh
    rh.assert_stores_bitwise(folder / "out.zarr", whole["traj"],
                             skip_attrs=("kelp_run_record",), label=label)
    rh.assert_stores_bitwise(folder / "out_restart.nc", whole["restart"],
                             skip_attrs=("restart_run_record",), label=f"{label}: restart")


def cli(*args) -> tuple:
    """``(exit code, printed text)`` of the command ``kelp <args>``."""
    from kelp.cli.main import main
    codes = []
    text = quietly(lambda: codes.append(main([str(a) for a in args])))
    return codes[0], text


def legs(cfg: Path, every: int) -> list:
    """Run ``cfg`` to its end with ``kelp run --resume --stop-every``: the exit codes."""
    codes = []
    while not codes or codes[-1] == 75:
        codes.append(cli("run", cfg, "--resume", "--stop-every", every)[0])
        assert len(codes) < 30, codes
    assert codes[-1] == 0, codes
    return codes


def shards(cfg: Path, folder: Path, n: int) -> list:
    """The configurations of ``n`` particle shards of ``cfg`` (``utils/split_seeds.py``)."""
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import split_seeds
    folder.mkdir()
    quietly(lambda: split_seeds.main([str(cfg.parent / "seeds.dat"), "--shards", str(n),
                                      "--outdir", str(folder)]))
    out = []
    for k, seeds in enumerate(sorted(folder.glob("seeds_shard*.dat"))):
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        (folder / f"shard_{k}").mkdir()
        doc["data"].update(inicloud=str(seeds), output_path=str(folder / f"shard_{k}" / "out.zarr"))
        path = folder / f"shard_{k}" / "config.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        out.append(path)
    assert len(out) == n
    return out


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def from_stream(**settings) -> dict:
    """``changes`` and ``drop`` of :func:`bf_run` for fields of the stream ``bgc``."""
    return {"changes": {"bgc_stream": "bgc", **settings}, "drop": ("algae_vars", "npp_vars")}


def info_block(cfg: Path, module: str) -> tuple:
    """``(lines of kelp info, lines of the module's block below its heading)``."""
    code, text = cli("info", cfg)
    assert code == 0, text
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith(f"    {module} "))
    end = next(i for i in range(at + 1, len(lines)) if not lines[i].startswith("      "))
    return lines, lines[at + 1:end]


def refused_backward(cfg: Path) -> str:
    """The refusal of ``cfg`` by ``kelp run`` before any output, and by ``kelp info`` with the
    same text."""
    from tests._info_refusal import info_error
    before = sorted(f.name for f in cfg.parent.iterdir())
    shown = info_error(cfg)
    with refusal(ValueError) as exc:
        cli("run", cfg)
    assert shown.endswith(str(exc.value)), (shown, str(exc.value))
    assert sorted(f.name for f in cfg.parent.iterdir()) == before
    return str(exc.value)


def status(t: dict, step: int, particle: int = 0) -> str:
    return ParticleStatus(int(t["status"][particle, step])).name


def assert_close(got, want, tol: dict, what: str) -> None:
    """``got`` equals ``want`` to the tolerance ``tol``; the message has both in full."""
    got = float(got)
    assert np.isclose(got, want, **tol), f"{what}: {got!r}, expected {want!r}"


def check_rows(t: dict, rows: dict, names=("bf_a", "bf_w"), particle: int = 0) -> None:
    """The store at the end of every step of a biofouling table
    ``{step: (status, z, bf_a, bf_w)}``: the status exactly, the numbers to the tolerances."""
    for step, (name, z, *values) in rows.items():
        for prop, value in zip(names, values):
            assert_close(t[prop][particle, step], value, PROPERTY_TOL, f"step {step}: {prop}")
        assert_close(t["z"][particle, step], z, Z_TOL, f"step {step}: z")
        assert status(t, step, particle) == name, f"step {step}"


def first_step(mask) -> int:
    """The first step where ``mask`` holds."""
    assert np.any(mask)
    return int(np.argmax(mask))


def counters(t: dict, names=BF_COUNTERS, particle: int = 0) -> tuple:
    return tuple(int(t[name][particle]) for name in names)
