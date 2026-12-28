"""``data.eddy_velocity`` in the FESOM2 reader: the eddy-induced velocity is read, brought to the
place and the axes of the current, and added to it.

FESOM2 writes ``bolus_u`` and ``bolus_v`` on the elements and on the axes of the model's own grid,
``bolus_w`` on the nodes and positive up.  Every expected number comes from a calculation of its
own: means with the weights written out, turns by the bearing of the pole of the model's grid
(spherical trigonometry), never from the functions of the reader.  Only synthetic data.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig
from kelp.readers.fesom2 import Fesom2Reader
from tests import _cavity_case as cavity
from tests import _shelf_case as shelf_case
from tests._eddy_case import add_eddy, eddy
from tests._fesom2_synth import node_ulevels, write_meshdiag
from tests._info_refusal import refusal

HEAD = "data.eddy_velocity: "
FESOM2 = (50.0, 15.0, -90.0)
#: the pole of the grid of the model on the equator at 90 W
SIDEWAYS = (0.0, 90.0, 0.0)
FILL = 9.969209968386869e36     # NC_FILL_DOUBLE, what the model writes for a number below 1e-30
NAN = np.nan
U = 2.0 ** -10                  # m/s: sums of small multiples are exact, in float32 too
TRI = np.array([[0, 1, 2], [0, 2, 3]])      # the square of _fesom2_synth, corners 0..3
DATE = "2010-01-02T00:00:00"


# ---------------------------------------------------------------------------
# the calculation by hand
# ---------------------------------------------------------------------------

def bearing(axes, lon, lat):
    """The direction, clockwise from north, in which the pole of the rotated grid is seen, rad.

    The first rotation is by ``alpha`` about the axis of the Earth, the second by ``beta`` about the
    new x axis (``gen_modules_rotate_grid.F90``): so the pole of the grid lies at the longitude
    ``alpha - 90`` and the latitude ``90 - beta``.  North on the rotated grid points to it."""
    alpha, beta, _ = np.radians(axes)
    dlon, polar = alpha - np.pi / 2 - np.radians(lon), np.pi / 2 - beta
    lat = np.radians(lat)
    return np.arctan2(np.sin(dlon) * np.cos(polar),
                      np.cos(lat) * np.sin(polar) - np.sin(lat) * np.cos(polar) * np.cos(dlon))


def to_geographic(u, v, axes, lon, lat):
    t = bearing(axes, lon, lat)
    return u * np.cos(t) + v * np.sin(t), -u * np.sin(t) + v * np.cos(t)


def test_the_bearing_itself():
    """The angles of the namelist put the pole of the grid at 40 W, 75 N, on Greenland: seen from
    40 W, 10 N it lies due north, from 40 W, 80 N due south, from 0 E, 75 N to the north-west."""
    assert bearing(FESOM2, -40.0, 10.0) == pytest.approx(0.0, abs=1e-12)
    assert abs(bearing(FESOM2, -40.0, 80.0)) == pytest.approx(np.pi)
    assert np.degrees(bearing(FESOM2, 0.0, 75.0)) == pytest.approx(-70.63, abs=0.01)
    assert np.degrees(bearing(SIDEWAYS, 0.0, 0.0)) == pytest.approx(-90.0)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------

def _mesh(folder, rotation=None, **write):
    """The square 0-1 E, 0-1 N of two triangles with the areas 1 and 3, or another geometry; the
    levels 0, 10, 30 m."""
    folder.mkdir(parents=True, exist_ok=True)
    if "geometry" not in write:
        write = {"elem_area": [1.0, 3.0], **write}
    if write.get("ulevels") is not None:
        write["ulevels_nod2D"] = node_ulevels(TRI + 1, write["ulevels"])
    path = write_meshdiag(folder / f"mesh{rotation is not None}.nc", "comp", **write)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # the mesh over the pole
        return Fesom2Reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(path),
                                                 rotation=rotation))


def _columns(value, n_layers, n):
    """A number, one per layer, or the full (layers, places) array."""
    a = np.asarray(value, dtype=float)
    return np.array(np.broadcast_to(a if a.ndim != 1 else a[:, None], (n_layers, n)))


def _write(folder, mesh, u=0.0, v=0.0, w=0.0, place="elem", *, stamps=(DATE,), attrs=None,
           w_attrs=None, n_layers=None, skip=0, w_place="nod2"):
    """``bolus_*.fesom.<year>.nc`` as the model writes them; a NaN is stored as the fill value."""
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {"elem": mesh.n_elements - skip, "nod2": mesh.n_nodes - skip}
    layers = mesh.sigma.size - 1 if n_layers is None else n_layers
    for name, value, dims, n in (("bolus_u", u, ("nz1", place), layers),
                                 ("bolus_v", v, ("nz1", place), layers),
                                 ("bolus_w", w, ("nz", w_place), layers + 1)):
        a = _columns(value, n, sizes[dims[1]])
        for stamp in stamps:
            year = str(stamp)[:4]
            seconds = (np.datetime64(stamp, "s") - np.datetime64(year, "s")).astype(float)
            ds = xr.Dataset({name: (("time", *dims), a[None], {"units": "m/s"})},
                            {"time": ("time", [seconds],
                                      {"units": f"seconds since {year}-01-01 00:00:00"})})
            ds.attrs.update(attrs or {})
            if name == "bolus_w":
                ds[name].attrs.update(w_attrs or {})
            ds.to_netcdf(folder / f"{name}.fesom.{year}.nc", encoding={name: {"_FillValue": FILL}})
    return folder


def _currents(mesh, u=0.0, v=0.0, w=0.0, layout="node", w_attrs=None):
    """One record in memory."""
    n = {"node": mesh.n_nodes, "element": mesh.n_elements}[layout]
    dims = ("time", "nz1", {"node": "nod2", "element": "elem"}[layout])
    k = mesh.sigma.size
    return xr.Dataset({"uc": (dims, _columns(u, k - 1, n)[None]),
                       "vc": (dims, _columns(v, k - 1, n)[None]),
                       "w": (("time", "nz", "nod2"), _columns(w, k, mesh.n_nodes)[None],
                             w_attrs or {})},
                      {"time": ("time", np.array([DATE], dtype="datetime64[ns]"))})


def _mode(**keys):
    return ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="uc", var_v="vc", **keys)


def _attach(folder, mesh, currents=None, axes="geographic", mode=None, **block):
    """The currents with the eddy files of ``folder`` attached, as a run opens them."""
    from kelp.readers._eddy import attach_eddy_velocity
    config = AppConfig(mesh=MeshConfig(type="fesom2"), mode=mode or _mode(), data=DataConfig(
        ncinput=str(folder), time_averaging="instant",
        eddy_velocity=eddy(axes if isinstance(axes, str) else list(axes), **block)))
    return attach_eddy_velocity(_currents(mesh) if currents is None else currents, Fesom2Reader,
                                mesh, config)


def _sum(folder, mesh, currents=None, axes="geographic", mode=None, float32=False, **block):
    """The velocity a step of the run gets."""
    ds = _attach(folder, mesh, currents, axes, mode, **block)
    try:
        return Fesom2Reader.read_velocities(ds, 0, mesh, mode or _mode(),
                                            velocity_float32=float32)
    finally:
        ds.close()


def _refused(call, *args, **kw) -> str:
    with pytest.raises(ValueError) as said:
        call(*args, **kw)
    assert str(said.value).startswith(HEAD), str(said.value)
    return str(said.value)


# ---------------------------------------------------------------------------
# from the elements to the nodes: oce_dyn.F90, compute_vel_nodes
# ---------------------------------------------------------------------------

def test_mean_by_area_over_the_elements_with_the_layer(tmp_path):
    """Areas 1 and 3; the second element ends above the lower layer.  Corner 0 belongs to both:
    (1*8 + 3*4) / 4 = 5 above, 6 below.  Added to a current of 16.
    Mutants: no weights, 6; every element counted in the lower layer, 6/4."""
    mesh = _mesh(tmp_path, nlevels=[3, 2])
    folder = _write(tmp_path / "e", mesh, U * np.array([[8, 4], [6, NAN]]),
                    U * np.array([[-8, -4], [2, NAN]]))
    got = _sum(folder, mesh, _currents(mesh, 16 * U, 16 * U))
    assert (got.u / U).tolist() == [[21, 24, 21, 20], [22, 22, 22, 16]]
    assert (got.v / U).tolist() == [[11, 8, 11, 12], [18, 18, 18, 16]]
    assert got.uv_layout == "node"


def test_the_mean_on_a_cut_mesh_warns(tmp_path):
    """The mean at the nodes of a mesh cut out of a larger one lacks elements: one warning.  Not
    for the full mesh, and not where nothing is averaged.
    Mutants: no warning; a warning for every eddy velocity on such a mesh."""
    mesh = _mesh(tmp_path, nlevels=[3, 3], nlevels_nod2D=[3, 3, 3, 3])
    folder = _write(tmp_path / "e", mesh, U)

    def told(currents=None):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            _attach(folder, mesh, currents).close()
        return [str(w.message) for w in said if "cut out of a larger one" in str(w.message)]

    assert told() == []
    mesh.metadata["mesh_cut"] = "a regional extract (subset_tool)"
    assert len(told()) == 1 and "outermost row" in told()[0]
    assert told(_currents(mesh, layout="element")) == []


def test_missing_inside_the_water_is_zero(tmp_path):
    """The model writes a fill value for every number below 1e-30: such an element counts with a
    velocity of 0 and its full area, (1*8 + 3*0) / 4 = 2.
    Mutant: the mean over the elements with a value, 8."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    got = _sum(_write(tmp_path / "e", mesh, U * np.array([[8, NAN], [8, 4]])), mesh)
    assert (got.u / U).tolist() == [[2, 8, 2, 0], [5, 8, 5, 4]]


def test_elements_under_ice_do_not_count(tmp_path):
    """The second element starts at the second layer: above it only the first one counts, and
    corner 3, under the ice alone, holds the value of its first water there.
    Mutant: ``ulevels`` not asked, 2 at the corners 0 and 2."""
    mesh = _mesh(tmp_path, nlevels=[3, 3], ulevels=[1, 2])
    got = _sum(_write(tmp_path / "e", mesh, U * np.array([[8, NAN], [8, 4]])), mesh)
    assert (got.u / U).tolist() == [[8, 8, 8, 4], [5, 8, 5, 4]]


def test_no_nlevels_is_refused(tmp_path):
    """Without the number of layers of each element there is no mean; the bed alone will not do.
    Currents on the elements need none.
    Mutant: the layers guessed from ``zbar_e_bottom``."""
    for k, levels in enumerate(({}, {"zbar_e_bottom": [30.0, 10.0]})):
        mesh = _mesh(tmp_path / str(k), **levels)
        folder = _write(tmp_path / str(k) / "e", mesh, U)
        said = _refused(_attach, folder, mesh)
        assert "nlevels" in said and "; valid: " in said
        got = _sum(folder, mesh, _currents(mesh, layout="element"))
        assert (got.u / U).tolist() == [[1, 1], [1, 1]]


# ---------------------------------------------------------------------------
# the axes
# ---------------------------------------------------------------------------

def test_turn_at_one_node(tmp_path):
    """Written (3, 4).  With the pole of the grid on the equator at 90 W, seen from 0 E, 0 N due
    west, north on the grid is west and its east is north: (-4, 3).  With the angles of the model
    the pole is seen from there at t = atan(-sin 40 cot 75) = -9.772426 degrees:
    3 cos t + 4 sin t = 2.277528, -3 sin t + 4 cos t = 4.451165.
    Mutants: the turn the other way, (4, -3); no turn; the angles in another order."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    folder = _write(tmp_path / "e", mesh, 3.0, 4.0)
    got = _sum(folder, mesh, axes=SIDEWAYS)
    assert (got.u[0, 0], got.v[0, 0]) == pytest.approx((-4.0, 3.0), abs=1e-12)
    got = _sum(folder, mesh, axes=FESOM2)
    assert (got.u[0, 0], got.v[0, 0]) == pytest.approx((2.277528, 4.451165), abs=1e-6)
    u, v = to_geographic(3.0, 4.0, FESOM2, np.array([0.0, 1.0, 1.0, 0.0]),
                         np.array([0.0, 0.0, 1.0, 1.0]))
    assert got.u == pytest.approx(np.array([u, u]), abs=1e-12)
    assert got.v == pytest.approx(np.array([v, v]), abs=1e-12)


def _over_the_pole(folder, **kw):
    """A node at the pole and four at 89 N, four triangles of the same area."""
    return _mesh(folder, geometry=(np.array([0.0, 0.0, 90.0, 180.0, -90.0]),
                                   np.array([90.0, 89.0, 89.0, 89.0, 89.0]),
                                   np.array([[1, 2, 3], [1, 3, 4], [1, 4, 5], [1, 5, 2]])),
                 nlevels=[3] * 4, **kw)


def test_over_the_pole_first_mean_then_turn(tmp_path):
    """One flow across the pole, written as (1, 0) on every element: at 0, 90, 180 and 270 E it
    goes north, east, south, west, each with its full speed, and at the pole itself, stored at
    0 E, north like at 0 E.  In a run on the rotated grid of the model the same.
    Mutants: turned on the elements and averaged then, a speed of 0.71; the geographic longitude
    of the pole found again from its rotated place, where it can be any."""
    for rotation in (None, "fesom2"):
        mesh = _over_the_pole(tmp_path, rotation=rotation)
        got = _sum(_write(tmp_path / "e", mesh, 1.0), mesh, axes=SIDEWAYS)
        u, v = got.u[0], got.v[0]
        if rotation:
            u, v = to_geographic(u, v, FESOM2, np.array([0.0, 0.0, 90.0, 180.0, -90.0]),
                                 np.array([90.0, 89.0, 89.0, 89.0, 89.0]))
        assert u == pytest.approx([0, 0, 1, 0, -1], abs=1e-12)
        assert v == pytest.approx([1, 1, 0, -1, 0], abs=1e-12)


@pytest.mark.parametrize("layout", ["node", "element"])
def test_turns_cancel(tmp_path, layout):
    """The run on the rotated grid of the model: the velocity comes out as it was written, on the
    elements to 1e-12, on the nodes as the mean made by hand.
    Mutant: the rotated coordinates of the mesh taken for geographic ones."""
    mesh = _mesh(tmp_path, "fesom2", nlevels=[3, 2])
    u, v = np.array([[8, 4], [6, 0]]), np.array([[-8, 4], [2, 0]])
    got = _sum(_write(tmp_path / "e", mesh, u, v), mesh, _currents(mesh, layout=layout), FESOM2)
    if layout == "node":
        u, v = [[5, 8, 5, 4], [6, 6, 6, 0]], [[1, -8, 1, 4], [2, 2, 2, 0]]
    assert got.u == pytest.approx(np.array(u, float), abs=1e-12)
    assert got.v == pytest.approx(np.array(v, float), abs=1e-12)


@pytest.mark.parametrize("layout", ["node", "element"])
def test_the_frame_of_the_mesh_changes_nothing(tmp_path, layout):
    """Other axes than those of the mesh: with ``mesh.rotation`` and without it the sum is the same
    geographic velocity, current (1, 2) plus eddy part (3, 4) turned by hand.
    Mutants: the turn left out for a rotated mesh; made twice."""
    lon, lat = np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0])
    if layout == "element":
        lon, lat = lon[TRI].mean(axis=1), lat[TRI].mean(axis=1)
    u, v = to_geographic(3.0, 4.0, SIDEWAYS, lon, lat)
    for rotation in (None, "fesom2"):
        mesh = _mesh(tmp_path, rotation, nlevels=[3, 3])
        got = _sum(_write(tmp_path / "e", mesh, 3.0, 4.0), mesh,
                   _currents(mesh, 1.0, 2.0, layout=layout), SIDEWAYS)
        gu, gv = (got.u, got.v) if rotation is None else to_geographic(got.u, got.v, FESOM2,
                                                                      lon, lat)
        # the centre KELP keeps is the circular mean of the longitudes
        assert gu[0] == pytest.approx(1.0 + u, abs=1e-5 if layout == "element" else 1e-12)
        assert gv[1] == pytest.approx(2.0 + v, abs=1e-5 if layout == "element" else 1e-12)


def test_elements_at_the_seam_of_longitude(tmp_path):
    """Triangles from 179.5 E to 179.5 W at 60 N: turned at 179.83 W and 179.83 E, not at the mean
    of the numbers 179.5 and -179.5, 60 W and 60 E; the corners each at its own place.
    Mutant: the centre from the plain mean of the longitudes."""
    lon, lat = np.array([179.5, -179.5, -179.5, 179.5]), np.array([60.0, 60.0, 61.0, 61.0])
    mesh = _mesh(tmp_path, geometry=(lon, lat, TRI + 1), nlevels=[3, 3])
    folder = _write(tmp_path / "e", mesh, 3.0, 4.0)
    for layout, at, tol in (("element", (np.array([-179.5 - 1 / 3, 179.5 + 1 / 3]),
                                         lat[TRI].mean(axis=1)), 1e-5),
                            ("node", (lon, lat), 1e-12)):
        got = _sum(folder, mesh, _currents(mesh, layout=layout), FESOM2)
        u, v = to_geographic(3.0, 4.0, FESOM2, *at)
        assert got.u[1] == pytest.approx(u, abs=tol)
        assert got.v[1] == pytest.approx(v, abs=tol)


def test_eddy_velocity_on_the_nodes(tmp_path):
    """On the nodes already, as other tools write it: turned there and added; no levels of the
    elements are needed.
    Mutant: the turn made only after a mean."""
    mesh = _mesh(tmp_path)
    got = _sum(_write(tmp_path / "e", mesh, [[3, 1, 1, 1], [1, 1, 1, 1]], 4.0, place="nod2"),
               mesh, _currents(mesh, 10.0, 10.0), SIDEWAYS)
    assert (got.u[0, 0], got.v[0, 0]) == pytest.approx((6.0, 13.0), abs=1e-12)


# ---------------------------------------------------------------------------
# the vertical part, the water, the arrays
# ---------------------------------------------------------------------------

def test_sign_of_w(tmp_path):
    """``bolus_w`` is positive up, whatever ``mode.w_positive`` says of the file of the current:
    a current of 1 down and an eddy part of 1 up cancel.  Its own attribute counts.
    Mutant: the sign from the mode, 2 down."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    w = np.array([NAN, 1.0, NAN]) * U       # 0 at the surface and the bed, so a fill value there
    folder = _write(tmp_path / "a", mesh, 0.0, w=w)
    got = _sum(folder, mesh, _currents(mesh, w=[0, U, 0], w_attrs={"positive": "down"}),
               mode=_mode(w_positive="down"))
    assert np.all(got.w == 0.0)
    got = _sum(folder, mesh, _currents(mesh, w=[0, U, 0]))
    assert (got.w / U).tolist() == [[0] * 4, [-2] * 4, [0] * 4]
    folder = _write(tmp_path / "b", mesh, 0.0, w=w, w_attrs={"positive": "down"})
    assert (_sum(folder, mesh).w / U).tolist() == [[0] * 4, [1] * 4, [0] * 4]


def test_a_gap_of_the_current_is_still_refused(tmp_path):
    """A value of the current missing inside the water stops the run, also where the eddy part has
    one; below the bed both are nothing.
    Mutant: the sum before the check of the current."""
    mesh = _mesh(tmp_path, nlevels=[3, 2], nlevels_nod2D=[3, 3, 3, 2])
    folder = _write(tmp_path / "e", mesh, U * np.array([[8, 4], [6, NAN]]))
    ground = [[1, 1, 1, 1], [1, 1, 1, NAN]]
    got = _sum(folder, mesh, _currents(mesh, U * np.array(ground)))
    assert (got.u / U).tolist() == [[6, 9, 6, 5], [7, 7, 7, 0]]
    with pytest.raises(ValueError, match="^velocity 'uc' has no value inside the water at 1 node"):
        _sum(folder, mesh, _currents(mesh, U * np.array([[NAN, 1, 1, 1], ground[1]])))


def test_max_levels_and_float32(tmp_path):
    """Two levels of three kept, single precision: one layer, two interfaces, the same numbers.
    Mutants: the record not cut; the sum in double precision."""
    mesh = _mesh(tmp_path, nlevels=[3, 2])
    folder = _write(tmp_path / "e", mesh, U * np.array([[8, 4], [6, NAN]]), w=[0, 3 * U, 0])
    full = _sum(folder, mesh, float32=True)
    cut = _sum(folder, mesh, mode=_mode(max_levels=2), float32=True)
    for name, shape in (("u", (1, 4)), ("v", (1, 4)), ("w", (2, 4))):
        a = getattr(cut, name)
        assert a.shape == shape and a.dtype == getattr(full, name).dtype == np.float32
        assert np.array_equal(a, getattr(full, name)[:shape[0]])
    assert (cut.u / U).tolist() == [[5, 8, 5, 4]] and (cut.w / U).tolist() == [[0] * 4, [-3] * 4]


def test_no_array_is_written_into(tmp_path):
    """A record read twice is the same, the currents in memory and the kept eddy record too.
    Mutant: ``u += ue``."""
    from kelp.readers._eddy import eddy_source
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    currents = _currents(mesh, U, 2 * U, [0, 3 * U, 0], w_attrs={"positive": "down"})
    before = currents.copy(deep=True)
    ds = _attach(_write(tmp_path / "e", mesh, 8 * U, 4 * U, [0, U, 0]), mesh, currents)
    first = Fesom2Reader.read_velocities(ds, 0, mesh, _mode())
    kept = [a.copy() for a in eddy_source(ds)._held[0]]
    again = Fesom2Reader.read_velocities(ds, 0, mesh, _mode())
    for name in ("u", "v", "w"):
        assert np.array_equal(getattr(first, name), getattr(again, name))
        old = {"u": "uc", "v": "vc", "w": "w"}[name]
        assert np.array_equal(ds[old].values, before[old].values)
    assert all(np.array_equal(a, b) for a, b in zip(kept, eddy_source(ds)._held[0]))
    assert (first.u[0, 0], first.v[0, 0], first.w[1, 0]) == (9 * U, 6 * U, 2 * U)
    ds.close()


def test_below_the_bed_and_above_the_ice(tmp_path):
    """The shelf ice of ``_cavity_case``: 100 m of ice east of 1 E.  The eddy velocity stands in the
    water alone; at the nodes the layers in the ice hold the value of the first water below it, and
    ``w`` is 0 there and at the bed.
    Mutant: the sum made after the layers in the ice were filled, 0 there."""
    case = cavity.build(tmp_path, cavity.FRONT)
    add_eddy(case.shelf, 2.0 ** -4, w=2.0 ** -12, missing=NAN)
    mesh = Fesom2Reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(case.shelf.mesh)))
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="unod", var_v="vnod")
    ds = Fesom2Reader.open_dataset(str(case.shelf.data), mode_cfg=mode)
    config = AppConfig(mesh=MeshConfig(type="fesom2"), mode=mode, data=DataConfig(
        ncinput=str(case.shelf.data), time_averaging="mean", eddy_velocity=eddy()))
    from kelp.readers._eddy import attach_eddy_velocity
    ds = attach_eddy_velocity(ds, Fesom2Reader, mesh, config)
    got = Fesom2Reader.read_velocities(ds, 2, mesh, mode)
    ds.close()
    assert (case.node_top > 0).sum() > 10
    assert got.u == pytest.approx(np.full(got.u.shape, 2.0 ** -4), abs=1e-12)
    assert np.all(got.v == 0.0)
    level = cavity.LEVELS[:, None]
    inside = (level > case.node_top) & (level < 400.0)
    assert np.array_equal(got.w, np.where(inside, -2.0 ** -12, 0.0))


def test_an_empty_record_is_refused(tmp_path):
    """No value at all in a record: the file was not filled; zeros are a field.  A record whose
    kept levels hold no number is no empty one.
    Mutant: the missing values read as zeros without a look."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    for k, name in enumerate(("u", "v", "w")):
        folder = _write(tmp_path / name, mesh, **{name: NAN})
        said = _refused(_sum, folder, mesh)
        assert f"'bolus_{name}' has no value in its record of {DATE}" in said
        assert not np.any(getattr(_sum(_write(tmp_path / f"{k}", mesh), mesh), name))
    folder = _write(tmp_path / "deep", mesh, [NAN, U], w=[NAN, NAN, U])
    assert not _sum(folder, mesh, mode=_mode(max_levels=2)).u.any()


# ---------------------------------------------------------------------------
# what is refused
# ---------------------------------------------------------------------------

def _frame(auto, force):
    return {"FESOM_autorotate_back_to_geo": auto, "FESOM_force_rotation": force}


def test_axes_against_the_file(tmp_path):
    """``axes: geographic`` beside a file that says the model turned its grid and nothing back is
    refused; where it says its vectors are geographic a warning tells that this pair is not.
    Mutants: the attributes not read; the warning also for the axes of the model."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])

    def opened(name, frame, axes):
        folder = _write(tmp_path / name, mesh, U, attrs=frame)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _attach(folder, mesh, axes=axes).close()
        return [str(w.message) for w in caught]
    said = _refused(opened, "a", _frame(0, 1), "geographic")
    assert "bolus_u.fesom.2010.nc" in said and "axes: fesom2" in said
    assert opened("b", _frame(0, 1), FESOM2) == opened("c", _frame(1, 1), FESOM2) == []
    assert opened("d", _frame(0, 0), "geographic") == opened("e", {}, "geographic") == []
    for name, frame in (("f", _frame(1, 1)), ("g", _frame(-1, -1)),
                        ("h", {"FESOM_force_rotation": 1})):
        warned = opened(name, frame, "geographic")
        assert len(warned) == 1 and warned[0].startswith(HEAD) and "axes: fesom2" in warned[0]


def test_turned_axes_on_a_model_without_a_rotated_grid(tmp_path):
    """``axes: fesom2`` beside a file that says the model had no rotated grid warns once, in a run
    and in ``kelp info``; a mesh rotated before the run is named.
    Old source: no word."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    for name, auto in (("a", 0), ("b", 1)):
        folder = _write(tmp_path / name, mesh, U, attrs=_frame(auto, 0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _attach(folder, mesh, axes=FESOM2).close()
        warned = [str(w.message) for w in caught]
        assert len(warned) == 1 and caught[0].category is RuntimeWarning, warned
        assert warned[0].startswith(HEAD + "axes [50, 15, -90], but")
        assert "FESOM_force_rotation = 0" in warned[0] and "axes: geographic" in warned[0]
        assert "rotated before" in warned[0] and "bolus_u.fesom.2010.nc" in warned[0]
    shelf = shelf_case.build(tmp_path / "shelf")
    folder = add_eddy(shelf, 0.1, folder=tmp_path / "eddy")
    for path in folder.glob("bolus_*.nc"):
        ds = xr.load_dataset(path, decode_times=False)
        ds.attrs.update(_frame(0, 0))
        ds.to_netcdf(path)
    path = shelf_case.config(shelf, tmp_path / "run", [[0.4, 60.2, 30.0]], n_steps=2,
                             data={"eddy_velocity": eddy("fesom2", path=str(folder))})
    info = shelf_case.kelp("info", path)
    assert info.code == 0
    assert sum("FESOM_force_rotation = 0" in s for s in info.warned) == 1, info.warned


@pytest.mark.parametrize("write, text", [
    ({"skip": 1}, "bolus_u.fesom.2010.nc has 1 elements on 'elem', the mesh of the run 2"),
    ({"place": "nod2", "skip": 1}, "has 3 nodes on 'nod2', the mesh of the run 4"),
    ({"n_layers": 1}, "has 1 entries on 'nz1', the mesh of the run 2 layers"),
    ({"w_place": "elem"}, "bolus_w.fesom.2010.nc holds it on the elements; it must be on the nodes"),
], ids=["elements", "nodes", "layers", "w"])
def test_another_mesh_is_refused(tmp_path, write, text):
    """Before a record is read.  Mutant: the check of the sizes left out."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    folder = _write(tmp_path / "e", mesh, U, **write)
    assert text in _refused(_attach, folder, mesh)


def test_u_and_v_in_two_places_are_refused(tmp_path):
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    a, b = _write(tmp_path / "a", mesh, U), _write(tmp_path / "b", mesh, U, place="nod2")
    said = _refused(_attach, a, mesh, path=[str(a / "bolus_u.fesom.2010.nc"),
                                            str(b / "bolus_v.fesom.2010.nc"),
                                            str(a / "bolus_w.fesom.2010.nc")])
    assert "'bolus_u' is on the elements, 'bolus_v' on the nodes" in said


def test_eddy_on_nodes_with_currents_on_elements_is_refused(tmp_path):
    """By run and info with the same words, before any output."""
    from kelp.cli.main import main
    shelf = cavity.build(tmp_path, lambda x: 0.0 * x, layout="element").shelf
    folder = add_eddy(shelf, 0.1, folder=tmp_path / "eddy", layout="node")
    path = shelf_case.config(shelf, tmp_path / "run", [[0.4, 60.2, 30.0]], n_steps=2,
                             mode={"var_u": "u", "var_v": "v"},
                             numerics={"uv_interp": "leastsq"},
                             data={"eddy_velocity": eddy(path=str(folder))})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with refusal(ValueError, match="^" + HEAD) as exc:
            main(["run", str(path)])
        said = str(exc.value)
    assert "the current of the run is on the elements" in said and "; valid: " in said
    info = shelf_case.kelp("info", path)
    assert info.code == 1 and info.err.splitlines()[-1] == f"error: {said}"
    assert sorted(p.name for p in path.parent.iterdir()) == ["run.yaml", "seeds.dat"]


def test_a_missing_year_is_refused(tmp_path):
    """Yearly means of 2004 and 2006: the middle of the second would come out half a year early and
    the gap would be bridged.  With 2005 the run goes, without a word on the calendar.
    Old source: the two records are taken for one interval of two years."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    years = [f"{y}-12-31T23:20:00" for y in (2004, 2005, 2006)]
    currents = _currents(mesh).assign_coords(time=np.array(["2005-06-01"], "datetime64[ns]"))
    gap = _write(tmp_path / "gap", mesh, U, stamps=years[::2])
    said = _refused(_attach, gap, mesh, currents)
    assert said.startswith(HEAD + "time_averaging: mean needs regular record stamps")
    assert "(2004-12-31T23:20:00 .. 2006-12-31T23:20:00)" in said and "aux_streams" not in said
    whole = _write(tmp_path / "whole", mesh, U, stamps=years)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _sum(whole, mesh, currents).u[0, 0] == U


def test_records_without_their_place(tmp_path):
    """No coordinate, nothing added; the coordinate without the files, or a record outside the time
    covered, is refused with its date.
    Mutant: the check of the source left out."""
    from kelp.readers._eddy import EDDY_POSITION, EDDY_SOURCE_ATTR
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    ds = _attach(_write(tmp_path / "e", mesh, U), mesh)
    read = Fesom2Reader.read_velocities
    assert not read(ds.drop_vars(EDDY_POSITION), 0, mesh, _mode()).u.any()
    bare = ds.copy()
    del bare.attrs[EDDY_SOURCE_ATTR]
    outside = ds.assign_coords({EDDY_POSITION: ("time", [NAN])})
    for broken, text in ((bare, "files"), (outside, "lies outside the time")):
        said = _refused(read, broken, 0, mesh, _mode())
        assert f"the record of {DATE}" in said and text in said
    ds.close()


def test_currents_of_other_layers_are_refused(tmp_path):
    """A current of one layer is not spread over the layers of the eddy velocity.
    Mutant: the shapes not compared."""
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    ds = _attach(_write(tmp_path / "e", mesh, U), mesh, _currents(mesh).isel(nz1=slice(0, 1)))
    said = _refused(Fesom2Reader.read_velocities, ds, 0, mesh, _mode())
    assert "'uc' has the shape (1, 4), the eddy-induced velocity (2, 4)" in said
    ds.close()


def test_the_files_are_closed(tmp_path, monkeypatch):
    """With the dataset of the run, and when they are refused.
    Mutants: no close hook; the files left open by a refusal."""
    from kelp.readers import fesom2
    mesh = _mesh(tmp_path, nlevels=[3, 3])
    good, bad = _write(tmp_path / "a", mesh, U), _write(tmp_path / "b", mesh, U, place="nod2")
    (bad / "bolus_v.fesom.2010.nc").unlink()
    open_files, seen = set(), []
    plain = xr.open_dataset

    def counted(path, **kw):
        ds = plain(path, **kw)
        hook = ds._close
        open_files.add(str(path))
        seen.append(str(path))
        ds.set_close(lambda: (open_files.discard(str(path)), hook()))
        return ds
    monkeypatch.setattr(fesom2.xr, "open_dataset", counted)
    ds = _attach(good, mesh)
    assert len(open_files) == 3
    ds.close()
    assert not open_files
    _refused(_attach, good, mesh, path=[str(bad / "bolus_u.fesom.2010.nc")])
    assert len(seen) == 4 and not open_files


# ---------------------------------------------------------------------------
# a run
# ---------------------------------------------------------------------------

P, X0, WIDTH, DEPTH = 20.0, 0.2, 1.6, 400.0         # m2/s, degrees, degrees, m
METRES = 111120.0 * np.cos(np.radians(60.2))        # of one degree of longitude


def _psi(lon, z):
    """The stream function of the overturning, m2/s: 0 at the surface, the bed and both sides."""
    return P * np.sin(np.pi * np.clip((lon - X0) / WIDTH, 0.0, 1.0)) * np.sin(np.pi * z / DEPTH)


def test_a_particle_follows_the_closed_cell(tmp_path):
    """An overturning cell as the model writes it, u, v on the elements and the axes of its grid, w
    on the nodes, on a resting current: ``u = -d psi / dz`` as the mean of each layer, so that every
    column adds up to zero, and ``w = -d psi / dx`` up, by the continuity of the model
    (``oce_ale.F90``: div(hu) + w at the top - w at the bottom of a layer = 0).  A particle goes round and comes back to where it
    started, at the same stream line.
    Mutants, both in the reader and written into the files here: ``w`` turned, and the particle
    leaves its stream line for the surface or the bed; the axes taken for geographic."""
    shelf = shelf_case.build(tmp_path, u=0.0, n_records=20)
    with xr.open_dataset(shelf.mesh) as mesh:
        lon, lat = mesh["lon"].values, mesh["lat"].values
        tri = mesh["elements"].values.T - 1
    z = shelf_case.LEVELS
    centre, middle = lon[tri].mean(axis=1), lat[tri].mean(axis=1)
    psi = _psi(centre[None, :], z[:, None])
    east = -np.diff(psi, axis=0) / np.diff(z)[:, None]
    assert np.abs((east * np.diff(z)[:, None]).sum(axis=0)).max() < 1e-12
    # on the axes of the grid: the turn of to_geographic the other way
    t = bearing(FESOM2, centre, middle)
    d = 1e-4                                         # degrees
    up = -(_psi(lon + d, z[:, None]) - _psi(lon - d, z[:, None])) / (2 * d * METRES)
    up[[0, -1]] = 0.0

    def track(name, sign):
        folder = add_eddy(shelf, (east * np.cos(t))[None], (east * np.sin(t))[None],
                          sign * up[None], folder=tmp_path / name,
                          stamps=np.array(["2010-01-10"], "datetime64[s]"))
        path = shelf_case.config(shelf, tmp_path / f"run_{name}", [[1.0, 60.2, 100.0]],
                                 n_steps=440,
                                 data={"eddy_velocity": eddy("fesom2", path=str(folder))})
        assert shelf_case.kelp("run", path).code == 0
        with xr.open_dataset(path.parent / "tracks.nc") as ds:
            names = {n.lower(): n for n in ds.variables}
            return tuple(np.asarray(ds[names[n]].values, float).reshape(-1)
                         for n in ("lon", "lat", "z"))
    x, y, depth = track("cell", 1.0)
    assert np.abs(y - 60.2).max() < 1e-3
    start = _psi(1.0, 100.0)
    assert np.abs(_psi(x, depth) - start).max() < 0.1 * P
    # round the cell: under the start on the other side of the middle depth, then back
    away = np.hypot((x - 1.0) / WIDTH, (depth - 100.0) / DEPTH)
    turn = int(np.argmax(away))
    assert away[turn] > 0.45 and depth[turn] > 250.0
    assert away[turn:].min() < 0.03
    assert x.min() < 0.8 and x.max() > 1.2
    x, y, depth = track("turned", -1.0)
    assert np.abs(_psi(x, depth) - start).max() > 0.5 * P
