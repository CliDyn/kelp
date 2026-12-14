"""In-run statistics: the derived density follows ``data.ts_convention``.

Under ``eos80`` (the default) ``statistics.derived`` sigma2 takes potential
temperature and practical salinity (``sigma2_teos10``); under ``teos10`` it
takes Conservative Temperature and Absolute Salinity as given
(``sigma2_teos10_ct_sa``, the same polynomial).  Tests cover the rows of a
crossing run under each convention, theta in kelvin, the byte identity of an
explicit ``eos80`` with no key, the run's summary line and the ``kelp info``
line naming the convention, no such line without ``statistics.derived``, and
the refusal of an unknown convention by the statistics set.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import AppConfig, DataConfig, MeshConfig, TimeConfig
from kelp.statistics import open_statistics
from kelp.statistics.config import info_lines, parse_statistics
from kelp.statistics.eos import sigma2_teos10_ct_sa
from tests import _stats_synth as synth
from tests.test_statistics_derived import (KELVIN, _case, _crossing_run, _crossings, _numerics,
                                           _rows, _run, _section, _state)

LINES = {
    "eos80": ("derived: sigma2 = TEOS-10 sigma2 (75-term polynomial, 2000 dbar, Reference "
              "Salinity) of thetao [degC] and so, kg m-3; inputs: potential temperature and "
              "practical salinity (data.ts_convention: eos80)"),
    "teos10": ("derived: sigma2 = TEOS-10 sigma2 (75-term polynomial, 2000 dbar) of thetao "
               "[degC] and so, kg m-3; inputs: Conservative Temperature and Absolute Salinity "
               "(data.ts_convention: teos10)"),
}


def _hand_row(dump, frac, offset=0.0):
    """The row property of the crossing formed by hand from the dumped
    samples of step 3: CT/SA sigma2 at both ends, interpolated at ``frac``."""
    from kelp.statistics.field_events import _event_property

    def hand(q, where):
        (rec,) = [r for r in dump if r["quantity"] == q and r["where"] == where]
        assert rec["g"] == 3 and rec["index"].tolist() == [0]
        return rec["value"]

    s0 = sigma2_teos10_ct_sa(hand("thetao", "start") - offset, hand("so", "start"))
    s1 = sigma2_teos10_ct_sa(hand("thetao", "end") - offset, hand("so", "end"))
    assert s0[0] != s1[0]
    return _event_property(s0, s1, frac)


def test_teos10_rows_take_ct_and_sa_as_given(tmp_path):
    """Mutant: the dispatch ignores the convention -> the row is the eos80
    one, not the CT/SA sigma2 of the samples."""
    dump = []
    _, res10 = _crossing_run(tmp_path, _case(theta_units="degC"), name="t.zarr", dump=dump,
                             data=DataConfig(ts_convention="teos10"))
    rows = _rows(res10, "sec")
    assert rows["g"].tolist() == [3]
    want = _hand_row(dump, rows["frac"])
    assert rows["prop_sigma2"].tobytes() == want.tobytes()
    _, res80 = _crossing_run(tmp_path, _case(theta_units="degC"), name="e.zarr",
                             data=DataConfig(ts_convention="eos80"))
    r80 = _rows(res80, "sec")["prop_sigma2"]
    # the eos80 path converts the same numbers once more: 0.02-0.17 kg m-3 here
    assert abs(float(rows["prop_sigma2"][0]) - float(r80[0])) > 0.01


def test_teos10_kelvin_theta(tmp_path):
    """Theta in kelvin: the kelvin offset is taken off CT as off potential
    temperature."""
    dump = []
    _, res_k = _crossing_run(tmp_path, _case(theta_units="K"), name="k.zarr", dump=dump,
                             data=DataConfig(ts_convention="teos10"))
    _, res_c = _crossing_run(tmp_path, _case(theta_units="degC"), name="c.zarr",
                             data=DataConfig(ts_convention="teos10"))
    rk = _rows(res_k, "sec")
    rc = _rows(res_c, "sec")
    assert rk["prop_sigma2"].tobytes() == _hand_row(dump, rk["frac"], KELVIN).tobytes()
    # the kelvin values round once more (t + 273.15 - 273.15)
    np.testing.assert_allclose(rk["prop_sigma2"], rc["prop_sigma2"], rtol=0, atol=1e-11)


def _arrays(store):
    """Every array of a statistics store (path -> numpy array) and the
    attributes of every group and array."""
    import zarr

    arrays, attrs = {}, {}

    def walk(group, prefix):
        attrs[prefix or "/"] = dict(group.attrs)
        for name, arr in group.arrays():
            key = f"{prefix}/{name}"
            arrays[key] = np.asarray(arr[...])
            attrs[key] = dict(arr.attrs)
        for name, sub in group.groups():
            walk(sub, f"{prefix}/{name}")

    walk(zarr.open_group(str(store), mode="r"), "")
    return arrays, attrs


def test_eos80_explicit_rows_bitwise_equal_no_key(tmp_path):
    _, res_none = _crossing_run(tmp_path / "a", _case(theta_units="degC"), name="s.zarr")
    _, res80 = _crossing_run(tmp_path / "b", _case(theta_units="degC"), name="s.zarr",
                             data=DataConfig(ts_convention="eos80"))
    ra, rb = _rows(res_none, "sec"), _rows(res80, "sec")
    assert sorted(ra) == sorted(rb)
    for k in ra:
        assert ra[k].tobytes() == rb[k].tobytes(), k
    arr_a, attr_a = _arrays(tmp_path / "a" / "s.zarr")
    arr_b, attr_b = _arrays(tmp_path / "b" / "s.zarr")
    assert sorted(arr_a) == sorted(arr_b)
    for k in arr_a:
        assert arr_a[k].dtype == arr_b[k].dtype and arr_a[k].tobytes() == arr_b[k].tobytes(), k
    # every attribute but the random identity of each store
    assert attr_a["/"].pop("store_uuid") != attr_b["/"].pop("store_uuid")
    assert attr_a == attr_b


def _info_cfg(tmp_path, section, data):
    return AppConfig(mode=_case().mode, numerics=_numerics(), mesh=MeshConfig(type="fesom2"),
                     data=data, time=TimeConfig(n_steps=6),
                     statistics=parse_statistics(section, tmp_path))


@pytest.mark.parametrize("ts", ["eos80", "teos10"])
def test_summary_and_info_lines_name_the_convention(tmp_path, ts):
    case = _case(theta_units="degC")
    data = DataConfig(ts_convention=ts)
    stats, _ = _crossing_run(tmp_path, case, data=data)
    want = "    " + LINES[ts]
    summary = stats.summary_lines()
    assert want in summary, summary
    section = _section([_crossings(log_properties=["sigma2"])])
    info = info_lines(_info_cfg(tmp_path, section, data), case.ds)
    assert want in info, info


def test_no_convention_line_without_derived(tmp_path):
    """Mutant: the convention line printed whenever ``teos10`` -> red."""
    case = _case(theta_units="degC")
    data = DataConfig(ts_convention="teos10")
    section = {"variables": ["thetao", "so"],
               "items": [_crossings(log_properties=["thetao"])]}
    num = _numerics()
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=6,
                            numerics=num, output_path=str(tmp_path / "s.zarr"), data=data)
    _run(case, _state([5.0], [5.0]), num, n_steps=6, stats=stats)
    for line in stats.summary_lines() + info_lines(_info_cfg(tmp_path, section, data), case.ds):
        assert "ts_convention" not in line and "inputs:" not in line, line


def test_statistics_set_refuses_an_unknown_convention(tmp_path):
    """A data section changed after its load-time check (direct API only)."""
    case = _case(theta_units="degC")
    data = DataConfig()
    data.ts_convention = "TEOS10"
    section = _section([_crossings(log_properties=["sigma2"])])
    with pytest.raises(ValueError, match="ts_convention"):
        synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=6,
                        numerics=_numerics(), data=data)
