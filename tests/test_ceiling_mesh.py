"""The base of an ice shelf as the upper limit of the water: read from the mesh, the layers above it
filled, what is refused and what a run and ``kelp info`` say (``kelp.numerics.ceiling``).
"""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.readers import _apply_max_levels, get_reader
from tests._info_refusal import refusal
from tests import _cavity_case as cavity
from tests import _shelf_case as case
from tests._cavity_case import FRONT, LEVELS, RAMP
from tests._fesom2_synth import grid_geometry

UNDER = [1.7, 60.2]                 # under the ice of FRONT and RAMP
OPEN = [0.5, 60.2]
EAST = grid_geometry(21, 5, 0.0, 60.0, 0.1)[0] > 1.05         # nodes with ice all around


def _mesh(path, max_levels=None):
    mesh = get_reader("fesom2").load_mesh(SimpleNamespace(meshpath=str(path)))
    _apply_max_levels(mesh, SimpleNamespace(Fdrift3D=True, max_levels=max_levels))
    return mesh


def _drop(path, name):
    ds = xr.load_dataset(path).drop_vars(name)
    ds.to_netcdf(path)


def _read(c, *, float32=False, scalars=(), max_levels=None):
    """The first record of the case, as a 3-D run reads it."""
    ds = xr.merge([xr.load_dataset(p) for p in sorted(c.shelf.data.glob("*.nc"))])
    mode = SimpleNamespace(Fdrift3D=True, sigma_layer=None, var_u="unod", var_v="vnod",
                           max_levels=max_levels)
    return get_reader("fesom2").read_velocities(ds, 0, _mesh(c.shelf.mesh, max_levels), mode,
                                                sample_vars=list(scalars), velocity_float32=float32)


def _lines(text, part):
    return [ln for ln in text.splitlines() if part in ln]


# ---------------------------------------------------------------------------
# the mesh
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("drop", [False, True], ids=["all 1", "no variable"])
def test_no_ceiling_without_cavities(tmp_path, drop):
    """Mutant: the key asked instead of its values."""
    from kelp.numerics.ceiling import ceiling_of
    shelf = case.build(tmp_path)
    if drop:
        _drop(shelf.mesh, "ulevels")
    mesh = _mesh(shelf.mesh)
    assert ("elem_ulevels" in mesh.metadata) is not drop
    assert ceiling_of(mesh) is None


@pytest.mark.parametrize("max_levels, layer", [(None, 50.0), (8, 50.0), (5, 0.0)])
def test_top_and_first_layer(tmp_path, max_levels, layer):
    """``mode.max_levels`` 5 cuts the levels at 40 m, above the base at 100 m: the first wet layer
    is not kept there and the element is closed at every depth.

    Mutants: the table after the cut; the base at 100 m kept as the top."""
    from kelp.numerics.ceiling import ceiling_of
    c = cavity.build(tmp_path, FRONT)
    ceiling = ceiling_of(_mesh(c.shelf.mesh, max_levels))
    ice = c.top > 0
    assert ice.sum() == ceiling.n_under == 80
    assert ceiling.top.dtype == ceiling.layer.dtype == np.float64
    np.testing.assert_array_equal(ceiling.top, np.where(ice, 100.0 if layer else np.inf, 0.0))
    np.testing.assert_array_equal(ceiling.layer, np.where(ice, layer, 5.0))


def test_tops_at_points(tmp_path):
    """The top of the containing element; 0 and -1 outside the mask and outside the mesh; a given
    element is taken as it is, -1 is searched.

    Mutants: the mask left out; ``elem`` ignored."""
    from kelp.core.mesh import find_nearest_nodes
    from kelp.numerics.ceiling import ceiling_of, tops_at
    c = cavity.build(tmp_path, RAMP)
    mesh = _mesh(c.shelf.mesh)
    ceiling = ceiling_of(mesh)
    lon, lat = np.array([0.52, 1.23, 1.71, 1.71, 3.0]), np.array([60.13, 60.27, 60.13, 60.13, 60.1])
    mask = np.array([True, True, True, False, True])
    near = find_nearest_nodes(mesh, lon, lat)
    tops, elem = tops_at(mesh, ceiling, lon, lat, near, mask)
    np.testing.assert_array_equal(tops, [0.0, *c.top_at(lon[1:3], lat[1:3]), 0.0, 0.0])
    assert tops[1] == 100.0 and tops[2] == 200.0
    assert tops.dtype == np.float64 and elem.dtype == np.int32
    assert (elem[:3] >= 0).all() and (elem[3:] == -1).all()
    given = np.array([elem[2], -1, elem[0], elem[2], -1], dtype=np.int32)
    tops, back = tops_at(mesh, ceiling, lon, lat, near, mask, elem=given)
    np.testing.assert_array_equal(tops, [200.0, 100.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(back, [elem[2], elem[1], elem[0], -1, -1])


def test_tops_beside_the_front(tmp_path):
    """On the front at 1 E, at a node and on an edge, and some last digits of the coordinates into
    the ice, where a way along the front can end: the open sea counts, and a metre farther the ice.

    Mutants: no look at the neighbours; the bounding box of an element taken as its exact limit."""
    from kelp.core.mesh import find_nearest_nodes
    from kelp.numerics.ceiling import ceiling_of, tops_at
    mesh = _mesh(cavity.build(tmp_path, FRONT).shelf.mesh)
    lon = np.repeat(1.0 + np.array([0.0, 1e-13, 2e-5]), 2)
    lat = np.tile([60.1, 60.15], 3)
    tops, elem = tops_at(mesh, ceiling_of(mesh), lon, lat, find_nearest_nodes(mesh, lon, lat),
                         np.ones(6, dtype=bool))
    np.testing.assert_array_equal(tops, [0.0, 0.0, 0.0, 0.0, 100.0, 100.0])
    assert (elem >= 0).all()


# ---------------------------------------------------------------------------
# the layers above the base
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("float32", [False, True], ids=["float64", "float32"])
def test_layers_above_the_ice_hold_the_first_wet_layer(tmp_path, float32):
    """u, v and a scalar with the layer number as their value.  ``w`` stays 0 above the base.

    Mutants: filled from the layer above the first wet one; v or the scalar left out."""
    k = np.arange(10.0)
    got = {}
    for name, above in (("nan", np.nan), ("zero", 0.0)):
        c = cavity.build(tmp_path / name, FRONT, u=k, v=-k, w=1e-3, scalars={"temp": k + 1},
                         above=above)
        got[name] = _read(c, float32=float32, scalars=["temp"])
    np.testing.assert_array_equal(c.node_top, np.where(EAST, 100.0, 0.0))
    layer = np.where(EAST, np.maximum(k, 6.0)[:, None], k[:, None])     # 100 m: the top of layer 6
    vel = got["nan"]
    assert vel.u.dtype == vel.v.dtype == (np.float32 if float32 else np.float64)
    np.testing.assert_array_equal(vel.u, layer)
    np.testing.assert_array_equal(vel.v, -layer)
    np.testing.assert_array_equal(vel.scalars["temp"], layer + 1)
    assert (vel.w[:7, EAST] == 0).all() and (vel.w[7:10] != 0).all()
    for a, b in ((vel.u, got["zero"].u), (vel.v, got["zero"].v), (vel.w, got["zero"].w),
                 (vel.scalars["temp"], got["zero"].scalars["temp"])):
        np.testing.assert_array_equal(a, b)


def test_fill_above_leaves_what_it_reads(tmp_path):
    """A column whose first wet layer is not among the rows stays as it is, the array read is not
    written to, and without ice above any row it is returned itself.

    Mutants: written in place; the last row taken for a column without a wet one."""
    from kelp.numerics.ceiling import fill_above
    a = np.arange(12.0, dtype=np.float32).reshape(3, 4)
    before = a.copy()
    out = fill_above(a, np.array([0, 1, 2, 3]))
    np.testing.assert_array_equal(a, before)
    np.testing.assert_array_equal(out, [[0, 5, 10, 3], [4, 5, 10, 7], [8, 9, 10, 11]])
    assert out.dtype == np.float32 and out.flags.c_contiguous
    assert fill_above(a, np.array([0, 0, 3, 5])) is a


def test_scalar_just_below_the_ice(tmp_path):
    """The water is at -2 everywhere: so is every sample between the base at 100 m and the centre
    of the first layer at 125 m.

    Old source: NaN at 105 m."""
    c = cavity.build(tmp_path, FRONT, scalars={"temp": -2.0})
    cfg = case.config(c.shelf, tmp_path / "r", [[*UNDER, z] for z in (100.0, 105.0, 124.0)],
                      n_steps=3, mode={"sample_vars": ["temp"]},
                      numerics={"sample_interp": "barycentric"})
    ran = case.kelp("run", cfg)
    assert ran.code == 0, ran.err
    with xr.open_dataset(tmp_path / "r" / "tracks.nc") as ds:
        np.testing.assert_allclose(ds["temp"].values, -2.0, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def _refused(cfg, *parts):
    """``kelp run`` stops and ``kelp info`` returns 1 with the same text; nothing is written."""
    with refusal(ValueError) as stopped:
        case.kelp("run", cfg)
    told = case.kelp("info", cfg)
    assert told.code == 1, told.out
    assert f"error: {stopped.value}\n" in told.err
    for part in ("ice-shelf cavities", *parts):
        assert part in told.err, (part, told.err)
    assert not (cfg.parent / "tracks.nc").exists()


def test_least_squares_for_w_is_refused(tmp_path):
    """Mutant: ``leastsq`` left out."""
    c = cavity.build(tmp_path, FRONT)
    _refused(case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]],
                         numerics={"w_interp": "leastsq"}), "numerics.w_interp", "barycentric")


def test_idw_is_refused(tmp_path):
    """Mutant: ``idw`` left out."""
    c = cavity.build(tmp_path, FRONT)
    _refused(case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]],
                         numerics={"w_interp": "idw"}), "'idw'", "barycentric")


@pytest.mark.parametrize("uv_vertical", ["layer", "linear"])
def test_currents_on_elements_are_refused(tmp_path, uv_vertical):
    """Mutant: the call left out of ``kelp info``, which finds the layout for other meshes only."""
    c = cavity.build(tmp_path, FRONT, layout="element")
    _refused(case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]], numerics={"uv_interp": "leastsq"},
                         mode={"var_u": "u", "var_v": "v", "uv_vertical": uv_vertical}),
             "currents on elements", "nodes")


def test_one_text_names_every_setting(tmp_path):
    """A configuration with the defaults for currents, w and a sampled temperature: one start of
    ``kelp info`` names all of them, and the run says the same.

    Old source: only ``w_interp``.  Mutant: a refusal for each at its turn."""
    c = cavity.build(tmp_path, FRONT, layout="element", scalars={"temp": -2.0})
    _refused(case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]], mode={
        "var_u": "u", "var_v": "v", "sample_vars": ["temp"]},
        numerics={"uv_interp": "leastsq", "w_interp": "leastsq"}),
        "numerics.w_interp 'leastsq'", "numerics.sample_interp 'leastsq'", "temp",
        "currents on elements", "mode.var_u", "numerics.uv_interp: barycentric")
    c = cavity.build(tmp_path / "node", FRONT)
    _refused(case.config(c.shelf, tmp_path / "n", [[*OPEN, 50.0]],
                         numerics={"uv_interp": "leastsq", "w_interp": "leastsq"}),
             "numerics.w_interp 'leastsq'", "numerics.uv_interp 'leastsq'")


@pytest.mark.parametrize("method", ["leastsq", "idw"])
def test_scalars_from_nodes_in_the_ice_are_refused(tmp_path, method):
    """The fit takes the neighbours, and those under the ice hold the water of 100 m at every depth
    above.  With ``barycentric`` and ``nearest`` a particle at the surface 550 m in front of the ice
    has the temperature of the surface; a field without a depth goes with every method.

    Old source: the run goes and gives 1.41 (``leastsq``) and 0.27 (``idw``) where 0 is right.
    Mutant: the names without a depth refused too."""
    k = np.arange(10.0)
    c = cavity.build(tmp_path, FRONT, scalars={"temp": k})
    seeds = [[0.99, 60.21, 2.5]]
    _refused(case.config(c.shelf, tmp_path / method, seeds, mode={"sample_vars": ["temp", "ssh"]},
                         numerics={"sample_interp": method}),
             f"numerics.sample_interp '{method}', with which the run samples temp:")
    for name, valid in (("temp", "barycentric"), ("temp", "nearest"), ("ssh", method)):
        ran = case.kelp("run", case.config(c.shelf, tmp_path / (name + valid), seeds, n_steps=2, mode={
            "sample_vars": [name]}, numerics={"sample_interp": valid}))
        assert ran.code == 0, ran.err
        with xr.open_dataset(tmp_path / (name + valid) / "tracks.nc") as ds:
            np.testing.assert_allclose(ds[name].values, 0.0, atol=1e-12)


def test_icebergs_alone_read_the_files_as_they_are(tmp_path):
    """They never come below the ice: nothing is refused, and the layers in the ice stay as the file
    has them, zero velocity and no temperature, so that ``leastsq`` beside the front takes no water
    from below the ice for the sea before it.  With another module beside them the rules hold.

    Old source: filled, and refused.  Mutant: the layers filled for icebergs too."""
    from kelp.core.config import DiffusionConfig
    from kelp.readers import load_run_mesh
    from kelp.side_checks import refuse_run, refuse_under_ice
    c = cavity.build(tmp_path, FRONT, u=1.0, scalars={"temp": 3.0})
    ds = xr.merge([xr.load_dataset(p) for p in sorted(c.shelf.data.glob("*.nc"))])
    reader = get_reader("fesom2")
    mode = SimpleNamespace(Fdrift3D=True, sigma_layer=None, var_u="unod", var_v="vnod",
                           max_levels=None, w_source="file", var_w="w", sample_vars=["temp"])
    ice = np.arange(10)[:, None] < np.where(EAST, 6, 0)
    for modules, alone in (({"iceberg": {}}, True), ({"iceberg": {}, "windage": {}}, False),
                           ({}, False), (None, False)):
        config = SimpleNamespace(
            mesh=SimpleNamespace(meshpath=str(c.shelf.mesh), type="fesom2", options=None),
            modules=modules, mode=mode, data=SimpleNamespace(eddy_velocity=None), statistics=None,
            numerics=SimpleNamespace(w_interp="leastsq", uv_interp="leastsq",
                                     sample_interp="leastsq", diffusion=DiffusionConfig()))
        mesh = load_run_mesh(reader, config)
        vel = reader.read_velocities(ds, 0, mesh, mode, sample_vars=["temp"])
        np.testing.assert_array_equal(vel.u, np.where(ice & alone, 0.0, 1.0))
        np.testing.assert_array_equal(vel.scalars["temp"], np.where(ice & alone, np.nan, 3.0))
        if alone:
            refuse_run(config, reader, mesh)
            refuse_under_ice(config, mesh, ds, "element")
        else:
            with pytest.raises(ValueError, match="ice-shelf cavities"):
                refuse_under_ice(config, mesh, ds, "element")


def test_icebergs_share_no_fields_with_other_particles(tmp_path):
    """The shared fields of a run of icebergs alone have a name of their own: they hold what the file
    has in the ice, those of every other run the water below it.

    Mutant: one name for both."""
    from kelp.core.config import load_config
    from kelp.tracking import _shared_fields_tag
    c = cavity.build(tmp_path, FRONT)
    config = load_config(str(case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]],
                                         numerics={"shared_fields_generation": "g"})))
    tags = []
    for modules in (None, {"windage": {}}, {"iceberg": {}}, {"iceberg": {}, "windage": {}}):
        config.modules = modules
        tags.append(_shared_fields_tag(config, primary_scalars=("temp",)))
    assert tags[0] == tags[1] == tags[3] != tags[2]


def test_2d_run_is_not_refused(tmp_path):
    """Nor does it speak of the ice.

    Mutant: refused in 2-D too."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    cfg = case.config(c.shelf, tmp_path / "r", [[*OPEN, 0.0]], three_d=False, n_steps=2,
                      numerics={"w_interp": "leastsq"})
    ran, told = case.kelp("run", cfg), case.kelp("info", cfg)
    assert ran.code == told.code == 0, (ran.err, told.err)
    assert not _lines(ran.out + told.out, "Ice shelves:")


def test_a_run_without_w_may_name_any_interpolation_of_it(tmp_path):
    """``mode.w_source: zero`` reads no w.  Mutant: the condition left out."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    cfg = case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]], n_steps=2,
                      numerics={"w_interp": "leastsq"}, mode={"w_source": "zero", "var_w": None})
    ran, told = case.kelp("run", cfg), case.kelp("info", cfg)
    assert ran.code == told.code == 0, (ran.err, told.err)


@pytest.mark.parametrize("name", ["ulevels", "ulevels_nod2D"])
def test_both_level_variables_are_needed(tmp_path, name):
    """Mutants: the call left out of ``refuse_run``; one of the two directions left out."""
    c = cavity.build(tmp_path, FRONT)
    _drop(c.shelf.mesh, name)
    _refused(case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]]), "ulevels", "ulevels_nod2D",
             "nodes and elements")


def test_ice_over_one_row_of_elements(tmp_path):
    """No node has all its elements under the ice, so every ``ulevels_nod2D`` is 1.  The file has
    both variables: the run goes, and its particle stops at the face.

    Old source: refused, the file lacks the levels of the nodes."""
    c = cavity.build(tmp_path, lambda x: np.where((x > 1.0) & (x < 1.1), 100.0, 0.0), u=0.1)
    mesh = _mesh(c.shelf.mesh)
    assert (c.top > 0).any() and not mesh.metadata["node_first_layer"].any()
    got = case.kelp("run", case.config(c.shelf, tmp_path / "r", [[0.95, 60.21, 20.0]], n_steps=48))
    assert got.code == 0, got.err
    assert f"Ice shelves: {int((c.top > 0).sum())} of 160 elements" in case.line(
        got.out, "Ice shelves:")
    with xr.open_dataset(tmp_path / "r" / "tracks.nc", decode_times=False) as out:
        lon, lat = (np.asarray(out[n].values, dtype=float).ravel() for n in ("lon", "lat"))
    assert lon[-1] > 0.951 and (c.top_at(lon, lat) == 0.0).all()


# ---------------------------------------------------------------------------
# what a run and kelp info say
# ---------------------------------------------------------------------------

def test_run_and_info_say_what_lies_under_ice(tmp_path):
    """One line each and no warning; the seed in the ice is counted, the one in the water below it
    and the one in the open sea are not.

    Mutants: the line left out of the run or of info; the seeds compared with 0."""
    c = cavity.build(tmp_path, RAMP)
    seeds = [[*UNDER, 50.0], [*UNDER, 250.0], [*OPEN, 50.0]]
    cfg = case.config(c.shelf, tmp_path / "r", seeds, n_steps=2)
    told, ran = case.kelp("info", cfg), case.kelp("run", cfg)
    n = int((c.top > 0).sum())
    for got in (told, ran):
        assert got.code == 0, got.err
        line = case.line(got.out, "Ice shelves:")
        assert line == (f"Ice shelves: {n} of 160 elements; particles stay below the ice "
                        f"(tops {c.top[c.top > 0].min():g} to 200 m)")
        assert "1 inside the ice, put on its base" in case.line(got.out, "Seeds:")
        assert "ice" not in got.err
    assert not [w for w in ran.warned if "ice" in w]


def test_a_seed_in_the_ice_is_counted_once(tmp_path):
    """One at the surface and one at 50 m inside the ice, one at the surface and one at 50 m in the open
    sea: each stands in one of the three counts.  With ``mode.max_levels: 5`` no water is kept below
    the ice and nothing is put on its base.

    Old source: 2 at the surface, 2 under it; with ``max_levels`` 2 put on the base."""
    c = cavity.build(tmp_path, FRONT)
    seeds = [[*UNDER, 0.0], [*UNDER, 50.0], [*OPEN, 0.0], [*OPEN, 30.0]]
    for levels, said in ((None, "2 inside the ice, put on its base, 1 at the surface, 1 under it (30 m)"),
                         (5, "0 below the bed, 2 at the surface, 2 under it (30 to 50 m)")):
        told = case.kelp("info", case.config(c.shelf, tmp_path / f"r{levels}", seeds, n_steps=2,
                                             mode={"max_levels": levels}))
        assert told.code == 0, told.err
        assert case.line(told.out, "Seeds:").endswith(said)


# ---------------------------------------------------------------------------
# a mesh file that does not know the ice
# ---------------------------------------------------------------------------

def _without_levels(c):
    _drop(c.shelf.mesh, ["ulevels", "ulevels_nod2D"])
    return c


def test_a_gap_of_the_ice_is_not_to_be_filled(tmp_path):
    """The text names ice shelves and the two variables; a gap that does not begin at the surface,
    and one on a mesh that has the variables, have nothing to do with the ice.

    Old source: "fill the gap in the file" alone."""
    c = _without_levels(cavity.build(tmp_path, FRONT))
    with refusal(ValueError, match="no value inside the water") as told:
        case.kelp("run", case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]]))
    for part in ("ice shelf, do not fill the gap", "no ulevels and ulevels_nod2D"):
        assert part in str(told.value)
    for name, drop, row in (("deep", True, 3), ("known", False, 0)):
        shelf = case.build(tmp_path / name)
        if drop:
            _drop(shelf.mesh, ["ulevels"])
        path = shelf.data / "unod.fesom.2010.nc"
        ds = xr.load_dataset(path)
        ds["unod"][:, row, 40] = np.nan
        path.unlink()
        ds.to_netcdf(path, encoding={"time": {"units": "seconds since 2010-01-01"}})
        with refusal(ValueError, match="no value inside the water") as told:
            case.kelp("run", case.config(shelf, tmp_path / name / "r", [[*OPEN, 50.0]]))
        assert "ice shelf" not in str(told.value)


@pytest.mark.parametrize("layout", ["node", "element"])
def test_zeros_in_the_ice_of_a_mesh_without_levels_are_told_once(tmp_path, layout):
    """The file holds zeros in the ice and the mesh does not say where it is: one warning in the run,
    which names the two variables.

    Old source: not a word.  Mutant: asked at every record."""
    c = _without_levels(cavity.build(tmp_path, FRONT, u=0.1, w=1e-5, above=0.0, layout=layout))
    names = {} if layout == "node" else {"mode": {"var_u": "u", "var_v": "v"},
                                         "numerics": {"uv_interp": "leastsq"}}
    ran = case.kelp("run", case.config(c.shelf, tmp_path / "r", [[*OPEN, 50.0]], dt=86400.0 / 4,
                                       n_steps=12, **names))
    assert ran.code == 0, ran.err
    told = [w for w in ran.warned if "ice shelves" in w]
    assert len(told) == 1 and "ulevels and ulevels_nod2D" in told[0]
    # every element with ice at all its nodes; on elements: every element with ice
    n = {"node": 72, "element": 72}[layout]
    assert told[0].startswith(f"{n} elements ")


def test_no_word_of_ice_where_there_is_none(tmp_path):
    """Columns at rest from top to bottom (land in a store on nodes), a sea at rest at the top with
    w = 0 everywhere, one node at rest above moving water, and a mesh that has the levels.

    Mutants: the water below not looked at; w not looked at; one node enough."""
    from kelp.readers.fesom2 import _warn_of_unknown_ice
    import warnings
    ds = xr.Dataset(coords={"time": [0]})
    k, n = 10, 105
    u, w = np.full((k, n), 0.1), np.full((k + 1, n), 1e-5)
    land = EAST
    cases = {}
    a, b = u.copy(), w.copy()
    a[:, land], b[:, land] = 0.0, 0.0
    cases["land"] = a, b
    a = u.copy()
    a[:3] = 0.0
    cases["rest above, no w"] = a, 0.0 * w
    a, b = u.copy(), w.copy()
    a[:3, 40], b[1] = 0.0, 0.0
    cases["one node"] = a, b
    cases["no current, w alone"] = 0.0 * u, b
    c = cavity.build(tmp_path, FRONT)
    known = _mesh(c.shelf.mesh)
    _without_levels(c)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for a, b in cases.values():
            _warn_of_unknown_ice(a, 0.0 * a, b, _mesh(c.shelf.mesh), "node", ds, 0)
        a, b = u.copy(), w.copy()
        a[:3, land], b[:4, land] = 0.0, 0.0
        _warn_of_unknown_ice(a, 0.0 * a, b, known, "node", ds, 0)
        with pytest.raises(RuntimeWarning, match="ice shelves"):        # the same as ice
            _warn_of_unknown_ice(a, 0.0 * a, b, _mesh(c.shelf.mesh), "node", ds, 0)


def test_a_mesh_without_cavities_says_nothing(tmp_path):
    cfg = case.config(case.build(tmp_path), tmp_path / "r", [[*OPEN, 50.0]], n_steps=2)
    for got in (case.kelp("info", cfg), case.kelp("run", cfg)):
        assert got.code == 0, got.err
        assert not _lines(got.out + got.err, "Ice shel") and not _lines(got.out, "the ice")


# ---------------------------------------------------------------------------
# FlowSampler
# ---------------------------------------------------------------------------

def _sampler(folder, c):
    from kelp.statistics import FlowSampler
    return FlowSampler(str(case.config(c.shelf, folder, [[*OPEN, 50.0]], time={
        "start_time_idx": None, "start_date": "2010-01-02T12:00"})))


def test_flow_sampler_has_no_velocity_in_the_ice(tmp_path):
    """NaN above the base; at the base and below it the current, as in the open sea.

    Old source: 0 in the ice; with the filled layers alone: u."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    with _sampler(tmp_path / "r", c) as flow:
        u, v = flow.velocity([UNDER[0]] * 3 + [OPEN[0]], 60.2, [50.0, 100.0, 120.0, 50.0])
    np.testing.assert_allclose(u, [np.nan, 0.1, 0.1, 0.1], rtol=1e-12)
    np.testing.assert_array_equal(v, [np.nan, 0.0, 0.0, 0.0])


def test_flux_seeds_leave_out_the_ice(tmp_path):
    """A section along 1.7 E in two depth cells: the one in the ice gives no seed, the other the
    transport of its 300 m.

    Mutant: a velocity in the ice, that of the filled layers."""
    from kelp.core.geometry import METERS_PER_DEG_LAT
    from kelp.statistics.seeding import seeds_by_transport
    c = cavity.build(tmp_path, FRONT, u=0.1)
    with _sampler(tmp_path / "r", c) as flow:
        rows = seeds_by_transport(
            lambda lon, lat, z, sec: flow.velocity(lon, lat, z, release_sec=sec),
            lon_a=[1.7], lat_a=[60.3], lon_b=[1.7], lat_b=[60.1], depth_edges=[0.0, 100.0, 400.0],
            release_sec=[0.0], max_transport=2e4)
    assert rows["depth"].size > 1 and rows["depth"].min() > 100.0
    width = 0.2 * METERS_PER_DEG_LAT
    assert rows["instant_transport"][0] == pytest.approx(0.1 * 300.0 * width, rel=1e-6)
