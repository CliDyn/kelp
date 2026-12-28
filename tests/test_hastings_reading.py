"""Where ``numerics.diffusion.var_kh`` comes from: the readers that take it, its place in the layers, the
records looked at before a run, later records, and what else reads the same variable.

The files are those of ``tests/_kh_cases.py``.  Each test names the change of the source (mutant) that
turns it red.
"""
import warnings

import numpy as np
import pytest

from kelp.core.config import load_config
from kelp.readers import _open_run_dataset, _prepare_dataset, get_reader, load_run_mesh
from kelp.readers._declare import declaration
from kelp.readers._kh import check_kh_source, first_records, kh_columns, kh_layers
from tests import _kh_cases as kc


def _opened(path):
    config = load_config(str(path))
    reader = get_reader(config.mesh.type)
    mesh = load_run_mesh(reader, config)
    ds = _open_run_dataset(reader, mesh, config)
    _prepare_dataset(reader, mesh, ds, config.mode)
    return config, reader, mesh, ds


@pytest.mark.parametrize("reader", [r for r in kc.READERS if r != "fesom14"])
def test_the_field_lies_in_its_layer(tmp_path, reader):
    """100 m2/s in the second layer, counted from the surface, and nothing in the others; twice as much
    in the second record.  Mutants: ``diffusion.var_kh`` not among the names that are opened; the
    first record alone looked at.  (FESOM 1.4: :func:`test_levels_are_no_layers`.)"""
    path, _, _ = kc.write(tmp_path, reader, times=(1.0, 2.0))
    config, reader, mesh, ds = _opened(path)
    assert check_kh_source(config, reader, mesh, ds) == pytest.approx(200.0)
    values = kh_layers(reader.read_scalar_fields(ds, 1, mesh, ["Kh"], config.mode)["Kh"], "Kh", mesh)
    first, last = kh_columns(mesh)
    assert (last > 0).any()
    for k in range(3):
        wet = last >= k
        np.testing.assert_allclose(values[k, wet], 2.0 * kc.IN_LAYERS[k])


@pytest.mark.parametrize("reader", kc.READERS)
def test_one_value_for_a_column(tmp_path, reader):
    """Another number in every column; it is that of the node or cell itself.  Mutant: the first
    column taken for all."""
    path, _, _ = kc.write(tmp_path, reader, layers=False)
    pieces = 3 if reader == "icon" else 1                   # the cells made of one triangle
    config, reader, mesh, ds = _opened(path)
    most = check_kh_source(config, reader, mesh, ds)
    values = kh_layers(reader.read_scalar_fields(ds, 0, mesh, ["Kh"], config.mode)["Kh"], "Kh", mesh)
    wet = kh_columns(mesh)[1] >= 0
    assert values.shape == (1, wet.size) and values[0, wet].max() == most
    assert np.unique(values[0, wet]).size * pieces == wet.sum()


def test_levels_are_no_layers(tmp_path):
    """FESOM 1.4 has its values at the levels, which are the interfaces of the layers here.  Mutant:
    the last level cut off."""
    path, _, _ = kc.write(tmp_path, "fesom14")
    with pytest.raises(ValueError, match="'Kh' has its values at the 4 interfaces of the 3 layers"):
        check_kh_source(*_opened(path))


def test_what_the_readers_declare():
    """Mutant: a reader of sigma layers with the field."""
    options = {"nemo": {"nemo_grid": "cgrid"}}
    for name in kc.READERS:
        assert declaration(name).var_kh(options.get(name, {})) is None
    assert declaration("nemo").var_kh({"nemo_grid": "tpoint"}) is not None
    assert declaration("fesomc").var_kh is None and declaration("fvcom").var_kh is None


@pytest.mark.parametrize("time,numerics,mode,want", [
    ({}, {}, {}, {0, 1}),
    ({"start_time_idx": 4}, {}, {"time_dir": -1.0}, {4, 3}),
    ({"start_time_idx": 5}, {}, {}, {5}),                                   # the last record
    ({"start_time_idx": 5, "on_exhausted": "cycle"}, {}, {}, {5, 0}),
    ({"num_runs": 2, "run_interval": 3}, {}, {}, {0, 1, 3, 4}),
    ({}, {"temporal_interp": False, "dt": 3600.0}, {}, {0, 1}),
    ({"start_time_idx": 2}, {"temporal_reconstruction": "pchip"}, {}, {1, 2, 3, 4}),
    ({"start_date": "2001-01-31T02:20:00"}, {}, {}, {2, 3}),
    ({"start_date": "2001-01-31T02:40:00"}, {}, {}, {2, 3}),
    ({"start_date": "2001-01-31T02:00:00"}, {}, {}, {2, 3}),
    ({"start_date": "2001-01-31T02:00:00"}, {}, {"time_dir": -1.0}, {2, 1}),
    ({"start_date": "2001-01-31T01:20:00", "on_exhausted": "cycle"}, {}, {"time_dir": -1.0}, {1, 2}),
    ({"start_date": "2001-01-31T01:20:00", "on_exhausted": "cycle"}, {"temporal_reconstruction": "pchip"},
     {"time_dir": -1.0}, {0, 1, 2, 3}),
    ({"start_date": "2001-01-31T04:20:00", "on_exhausted": "cycle", "num_runs": 3, "run_interval": 1}, {}, {},
     {4, 5, 0, 1}),                                                          # over the seam
])
def test_the_records_of_the_first_step(tmp_path, time, numerics, mode, want):
    """Mutants: only the start itself; the next record in time also of a backward run; the start of
    the first realization alone; with ``cycle`` the records beside the start index."""
    path, _, _ = kc.write(tmp_path, "fesom2", times=(1.0,) * 6, time=time, numerics=numerics, mode=mode)
    config, _, _, ds = _opened(path)
    assert set(first_records(config, ds)) == want


@pytest.mark.parametrize("layers", [True, False])
def test_a_cut_of_the_levels_warns_of_a_field_with_layers(tmp_path, layers):
    """One value per column is not cut by ``mode.max_levels``.  Mutant: the warning for both."""
    path, _, _ = kc.write(tmp_path, "fesom2", layers=layers, mode={"max_levels": 3})
    opened = _opened(path)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        check_kh_source(*opened)
    assert any("mode.max_levels: 3 with diffusion.var_kh" in str(w.message) for w in said) == layers


@pytest.mark.parametrize("window", [1, 2])
def test_a_later_record_is_looked_at_when_it_is_read(tmp_path, window):
    """The run stops with the place and the record.  Mutant: the check of the start alone."""
    from kelp.tracking import _VelCache, _kh_check_of_records
    times = np.ones(6)
    times[4] = -1.0
    path, _, _ = kc.write(tmp_path, "fesom2", times=times)
    config, reader, mesh, ds = _opened(path)
    diffusion = config.numerics.diffusion
    assert check_kh_source(config, reader, mesh, ds) == 100.0
    cache = _VelCache(prefetch_size=window, n_time=6, check=_kh_check_of_records(diffusion, mesh, ds))
    read = (reader, ds, mesh, config.mode, diffusion, ["Kh"])
    for record in (0, 1, 2, 3):
        assert cache.get(record, *read).scalars["Kh"][1].max() == 100.0
    with pytest.raises(ValueError, match=r"'Kh' is -100 in the water at node .* layer 2 from the top, "
                                         r"record 4 \(2001-01-31T04"):
        cache.get(4, *read)
    assert _kh_check_of_records(type(diffusion)(enabled=True, kh_zonal=1.0), mesh, ds) is None
