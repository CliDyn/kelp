"""``PreflightContext.field_has_depth(stream, role)``: whether a field a module requests has a
vertical dimension and is sampled at the particle's depth.

For a scalar of the run's own output the dimensions of the variable decide, by the rule of the
mesh type's reader; for an auxiliary stream the resolved layout, and a role read with
``level: top`` has none.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.api import FieldRequirement
from kelp.engine import registry
from tests import _column_mesh as cm
from tests import _primary_probe as pp
from tests.test_primary_passive import _edit, _run

HOUR = 3600.0
#: what the depth probe asks, and what it got
ASKED: list = []


def copy_two(a, a_ok, b, b_ok):
    return (a + b, a_ok * b_ok)


def copy_four(a, a_ok, b, b_ok, c, c_ok, d, d_ok):
    return (a + b + c + d, a_ok * b_ok * c_ok * d_ok)


COPIES = {1: pp.copy_sample, 2: copy_two, 4: copy_four}


class DepthProbe(pp.PrimaryProbe):
    """Requests ``fields`` (``[stream, role, source_var or None, level or None]``) and asks
    ``field_has_depth`` of every ``ask`` (``[stream, role]``) in its preflight."""
    name = "depth_probe"
    module_id = 60
    prefix = "dp"

    @classmethod
    def parse_config(cls, raw):
        return cls(dict(raw))

    def canonical_config(self):
        return {"fields": [list(f) for f in self.settings["fields"]]}

    def required_fields(self):
        return tuple(FieldRequirement(s, r, "passive_step", source_var=v, level=lv)
                     for s, r, v, lv in self.settings["fields"])

    def preflight(self, context):
        from kelp.api import Preflight
        for stream, role in self.settings["ask"]:
            ASKED.append((stream, role, context.field_has_depth(stream, role),
                          context.field_units(stream, role)))
        return Preflight()

    def kernels(self):
        from kelp.api import KernelSpec
        roles = [f[1] for f in self.settings["fields"]]
        inputs = tuple(f"{p}.{r}" for r in roles for p in ("field", "field_ok"))
        return (KernelSpec("update_state", COPIES[len(roles)], inputs, ("dp_value", "dp_ok")),)


@pytest.fixture(autouse=True)
def _probe(monkeypatch):
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(DepthProbe)
    ASKED.clear()


# ---------------------------------------------------------------------------
# scalars of the run's own output
# ---------------------------------------------------------------------------

def _ds(**dims):
    size = {"time": 2, "nodes_3d": 6, "nodes_2d": 4, "ncells": 4}
    return xr.Dataset({n: (d, np.zeros([size.get(x, 3) for x in d])) for n, d in dims.items()})


@pytest.mark.parametrize("mesh,ds,want", [
    ("fesom2", _ds(a=("time", "nz1", "nod2"), b=("time", "nod2"), c=("time", "nz", "nod2")),
     {"a": True, "b": False, "c": True}),
    ("healpix", _ds(a=("time", "level", "value"), b=("time", "value"),
                    c=("time", "level_w", "value")), {"a": True, "b": False, "c": True}),
    ("fesom14", _ds(a=("time", "depth", "ncells"), b=("time", "nodes_3d"), c=("time", "ncells")),
     {"a": True, "b": False, "c": False}),
    ("fesom14", _ds(a=("time", "nodes_3d"), b=("time", "nodes_2d")), {"a": True, "b": False}),
    ("fesomc", _ds(a=("time", "sigmam1", "node"), b=("time", "node")), {"a": True, "b": False}),
], ids=["fesom2", "healpix", "fesom14_levelwise", "fesom14_raw", "fesomc"])
def test_primary_depths(mesh, ds, want):
    """The rule of each reader.  ``(time, nodes_3d)`` is a 3-D field in the raw FESOM 1.4 form
    and a 2-D one inside a level-wise dataset.  Mutants: one list of names for every mesh type
    -> red (``level_w``, ``nodes_3d``); the level-wise form not told apart -> red."""
    from kelp.engine.preflight import primary_depths
    resolved = SimpleNamespace(primary_scalars=tuple(want))
    assert primary_depths(resolved, ds, mesh) == want


def _case(tmp_path, fields, ask, *, stream=None):
    """A 3-D column run (interfaces at 0, 10, 25, 50 m) with ``temp`` on the layers and ``chl``
    at the surface of its own output."""
    mesh, data = cm.column_files(tmp_path, [0.0, 10.0, 25.0, 50.0], n_time=6)
    with xr.open_dataset(data, decode_times=False) as ds:
        ds = ds.load()
    ds["temp"] = (ds["unod"].dims, np.full(ds["unod"].shape, 7.0), {"units": "degC"})
    ds["chl"] = (("time", "nod2"), np.ones(ds["ssh"].shape))
    data.unlink()
    ds.to_netcdf(data)
    cfg = cm.column_config(tmp_path, mesh, data, cm.seed_rows([5.0, 20.0]), dt=HOUR, n_steps=2,
                           modules={"depth_probe": {"fields": fields, "ask": ask}})
    if stream is not None:
        path, streams = tmp_path / "stream.nc", {}
        time = ds["time"]
        dims3, dims2 = ds["unod"].dims, ds["ssh"].dims
        shape = {dims3: ds["unod"].shape, dims2: ds["ssh"].shape}
        xr.Dataset({n: (dims3 if d3 else dims2, np.ones(shape[dims3 if d3 else dims2]),
                        {"units": u}) for n, (d3, u) in stream["vars"].items()},
                   coords={"time": time}).to_netcdf(path)
        streams["bgc"] = {"reader": "fesom2", "path": str(path), "time_averaging": "instant",
                          "variables": stream["roles"]}
        cfg = _edit(cfg, data={"aux_streams": streams})
    return cfg


def _go(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _run(cfg)


def _answers():
    return {(s, r): d for s, r, d, _u in ASKED}


def test_field_has_depth_primary(tmp_path):
    """A configured run and ``kelp info``: the layer field has a depth, the surface field none.
    Mutant: the depths not handed to the context in ``kelp info`` -> red."""
    from tests.test_primary_passive import _info
    cfg = _case(tmp_path, [["primary", "t", "temp", None], ["primary", "c", "chl", None]],
                [["primary", "t"], ["primary", "c"]])
    want = {("primary", "t"): True, ("primary", "c"): False}
    _go(cfg)
    assert _answers() == want
    ASKED.clear()
    _info(cfg)
    assert _answers() == want


def test_field_not_requested(tmp_path):
    """A role the module does not request is refused by name, on either kind of stream."""
    for k, (stream, role) in enumerate((("primary", "salt"), ("bgc", "t"))):
        cfg = _case(tmp_path / str(k), [["primary", "t", "temp", None]], [[stream, role]])
        with pytest.raises(ValueError) as exc:
            _go(cfg)
        assert str(exc.value) == (
            f"modules.depth_probe: field_has_depth('{stream}', '{role}'): the module requests no "
            "such field; valid: a role of its field requirements")


def test_unbound():
    """A context outside a module's preflight has no module to look the field up for."""
    from kelp.api.preflight import _unbound_field_has_depth
    with pytest.raises(ValueError, match="^field_has_depth: no module bound$"):
        _unbound_field_has_depth("primary", "temp")


# ---------------------------------------------------------------------------
# auxiliary streams
# ---------------------------------------------------------------------------

BGC = {"vars": {"DiaC": (True, "mmol m-3"), "PhyC": (True, "mmol m-3"),
                "ice": (False, "1")},
       "roles": {"algae": "DiaC", "both": ["DiaC", "PhyC"], "flat": "ice", "top": "PhyC"}}


def test_stream_depths(tmp_path):
    """A 3-D variable and a list of two have a depth, a 2-D one has none, and neither has a
    3-D variable read with ``level: top``.  Mutant: the level not looked at -> red."""
    roles = ("algae", "both", "flat", "top")
    cfg = _case(tmp_path, [["bgc", r, None, "top" if r == "top" else None] for r in roles],
                [["bgc", r] for r in roles], stream=BGC)
    _go(cfg)
    assert _answers() == {("bgc", "algae"): True, ("bgc", "both"): True, ("bgc", "flat"): False,
                          ("bgc", "top"): False}


def test_stream_list_of_two_layouts_refused(tmp_path):
    """The members of a list role share one vertical layout, so one answer holds for all."""
    cfg = _case(tmp_path, [["bgc", "mix", None, None]], [["bgc", "mix"]],
                stream={**BGC, "roles": {"mix": ["DiaC", "ice"]}})
    with pytest.raises(ValueError, match="the variables of role mix lie on different vertical "
                                         "layouts"):
        _go(cfg)


def test_latlon_stream_has_no_depth(tmp_path):
    """A latitude-longitude stream is read at its surface only."""
    cfg = _case(tmp_path, [["wind", "u10", None, None]], [["wind", "u10"]])
    with xr.open_dataset(tmp_path / "data.nc", decode_times=False) as ds:
        time = ds["time"].load()
    xr.Dataset({"u10": (("time", "lat", "lon"), np.ones((time.size, 5, 5)),
                        {"units": "m s-1"})},
               coords={"time": time,
                       "lat": ("lat", np.arange(3.0, 8.0), {"units": "degrees_north"}),
                       "lon": ("lon", np.arange(3.0, 8.0), {"units": "degrees_east"})}
               ).to_netcdf(tmp_path / "wind.nc")
    _go(_edit(cfg, data={"aux_streams": {"wind": {
        "reader": "cf_latlon", "path": str(tmp_path / "wind.nc"), "time_averaging": "instant",
        "variables": {"u10": "u10"}}}}))
    assert _answers() == {("wind", "u10"): False}


def test_list_units_refused(tmp_path):
    """The members of a list role in two units are refused though the requirement names no
    units class; with a ``units:`` entry the role is read, and ``field_units`` gives the
    entry."""
    names = {"NPPd3D": (True, "mmol m-3 d-1"), "NPPn3D": (True, "mol m-3 s-1")}
    fields, ask = [["bgc", "npp", None, None]], [["bgc", "npp"]]
    cfg = _case(tmp_path / "a", fields, ask, stream={"vars": names,
                                                     "roles": {"npp": list(names)}})
    with pytest.raises(ValueError) as exc:
        _go(cfg)
    assert str(exc.value) == (
        "data.aux_streams.bgc: the variables of role npp carry different units — NPPd3D "
        "(mmol m-3 d-1) and NPPn3D (mol m-3 s-1); give the role one units: entry or split it")
    cfg = _case(tmp_path / "b", fields, ask, stream={"vars": names, "roles": {
        "npp": {"name": list(names), "units": "mmol m-3 d-1"}}})
    with pytest.warns(UserWarning, match="NPPn3D"):
        _run(cfg)
    assert ASKED == [("bgc", "npp", True, "mmol m-3 d-1")]
