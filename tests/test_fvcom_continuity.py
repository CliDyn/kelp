"""``mode.w_source: continuity`` (``mesh.type: fvcom``): w through the sigma levels from u and v.

The model sums the water that leaves the box around a node layer by layer (Chen, Liu and Beardsley 2003).  The
box is bounded by the lines from the middles of the edges to the centres of the triangles; the reference below
walks along these lines and says which nodes of the edge it takes as open.  Each test names the change of the source (mutant) that turns it red."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

from kelp.cli.main import main as kelp
from kelp.core.config import ModeConfig
from kelp.readers import _apply_max_levels, get_reader, load_run_mesh
from kelp.readers._declare import declaration
from kelp.readers._w_source import refuse_w_source
from tests._fvcom_files import M, SIGLEV, Case, write
from tests._gen_golden_stores import _yaml3d
from tests.test_fvcom_reader import _config, _run

UNEVEN = lambda h: np.array([0 * h, -0.1 - 0.001 * h, -0.3 - 0.002 * h, -0.6 - 0.003 * h, 0 * h - 1.0])
MODE = dict(Fdrift2D=False, Fdrift3D=True, w_source="continuity")


def _flow(per_node=False, clockwise=True):
    """A flow that gathers in the second layer and spreads in the others, over a bed that slopes both ways;
    uneven from triangle to triangle, so that the edge is open at some nodes and a coast at others."""
    case = Case(bed=lambda x, y: 20.0 + 300.0 * x + 150.0 * y, zeta=lambda x, y, t: 1.0 + 20.0 * x,
                siglev=UNEVEN if per_node else SIGLEV, clockwise=clockwise)
    x, y = case.lon[case.tri].mean(1), case.lat[case.tri].mean(1)
    for k, (a, b) in enumerate(((3.0, 1.0), (-4.0, 0.5), (1.0, -2.0), (0.5, 0.5))):
        case.u[:, k], case.v[:, k] = 0.1 + a * (x - 0.04), b * (y - 0.03) + 2.0 * (x - 0.04) * k
    case.u += np.random.default_rng(3).normal(0.0, 0.05, case.u.shape)
    return case


def _rim(case, a, b):
    return sum(a in t and b in t for t in case.tri.tolist()) == 1


def _by_hand(case, record=0):
    """w (m/s, positive up) through the levels of every node: along the lines around its box."""
    x, y = case.lon * M, case.lat * M          # at the equator; cos(lat) is 1 to 2e-7
    out, crossed = np.zeros((len(case.siglev), x.size)), np.zeros(x.size, bool)
    for n in range(x.size):
        leaves, through, area = np.zeros(len(case.siglev) - 1), np.zeros(len(case.siglev) - 1), 0.0
        for e in np.flatnonzero((case.tri == n).any(1)):
            here = np.array([x[n], y[n]])
            nodes = case.tri[e]
            corners = np.stack([x[nodes], y[nodes]], 1)
            a, b = corners[nodes != n]
            centre = corners.mean(0)
            water = (case.h + case.zeta[record])[nodes].mean()
            thick = -np.diff(case.siglev[:, nodes].mean(1)) * water
            for p, q in (((here + a) / 2, centre), (centre, (here + b) / 2)):
                across = np.array([q[1] - p[1], p[0] - q[0]])
                across *= np.sign(across @ (0.5 * (p + q) - here))
                leaves += thick * (case.u[record, :, e] * across[0] + case.v[record, :, e] * across[1])
                p, q = p - here, q - here
                area += 0.5 * abs(p[0] * q[1] - p[1] * q[0])
            for other in (a, b):                    # half of an edge that no second triangle has
                if _rim(case, n, np.flatnonzero((case.lon * M == other[0]) & (case.lat * M == other[1]))[0]):
                    across = np.array([other[1] - here[1], here[0] - other[0]]) / 2
                    across *= np.sign(across @ (here - centre))
                    through += thick * (case.u[record, :, e] * across[0] + case.v[record, :, e] * across[1])
        if np.abs(leaves + through).sum() < 0.4 * np.abs(leaves).sum():     # the layers are balanced: an open boundary
            leaves = leaves + through
            crossed[n] = True
        out[1:, n] = np.cumsum(leaves) / area
    rim = np.isin(x, (x.min(), x.max())) | np.isin(y, (y.min(), y.max()))
    return out + case.siglev * out[-1], crossed[rim]          # what a column gains lifts its surface


def _read(path, folder, record=0, **mode):
    """w of one record as the run gets it: positive down."""
    cfg, reader = _config(path, folder, mode={"w_source": "continuity", **mode}), get_reader("fvcom")
    mesh = load_run_mesh(reader, cfg)
    _apply_max_levels(mesh, cfg.mode)
    ds = reader.open_dataset(str(path), mode_cfg=cfg.mode, mesh=mesh)
    return reader.read_velocities(ds, record, mesh, mode_cfg=cfg.mode).w


@pytest.mark.parametrize("per_node", [False, True], ids=["one_table", "levels_per_node"])
@pytest.mark.parametrize("clockwise", [True, False])
def test_w_of_the_boxes(tmp_path, per_node, clockwise):
    """Mutants: the sign; the water at rest; the layers of the first node; the gain spread evenly over the
    numbers of the levels; the turn of the triangles; the area of the triangles in place of the box;
    every edge of the mesh open, or none."""
    case = _flow(per_node, clockwise)
    got = _read(write(tmp_path / "a.nc", case, skip=("omega",)), tmp_path, 1)
    want, is_open = _by_hand(case, 1)
    assert is_open.any() and not is_open.all()
    assert np.abs(want[1:-1]).max() > 1e-4 and want[1:-1].min() < 0 < want[1:-1].max()
    np.testing.assert_allclose(got, -want, rtol=0, atol=2e-6 * np.abs(want).max())
    assert not got[0].any() and np.abs(got[-1]).max() < 1e-15


def test_a_run_follows_it(tmp_path, capsys):
    """The run is that with the same w as ``omega`` in the files; both commands say where w comes from.
    Mutant: the vertical speed left at 0."""
    case = _flow()
    plain = write(tmp_path / "bare.nc", case, skip=("omega",))
    case.omega[:] = [_by_hand(case, i)[0] for i in range(len(case.t))]
    full = write(tmp_path / "full.nc", case)
    a = _run(_config(plain, tmp_path, mode={"w_source": "continuity"}, out="a.nc"))
    said = capsys.readouterr().out
    b = _run(_config(full, tmp_path, out="b.nc"))
    np.testing.assert_allclose(a["z"], b["z"], rtol=0, atol=1e-4)
    assert np.abs(b["z"][:, -1] - 4.0).max() > 0.3
    path = _yaml3d(tmp_path / "info", mesh={"type": "fvcom", "meshpath": str(plain)}, data=plain,
                   seeds=[(0.021, 0.022, 4.0)], mode={"w_source": "continuity"}, output="out.nc",
                   numerics={"dt": 600.0, "integrator": "rk2", "w_interp": "barycentric", "temporal_interp": True},
                   time_={"start_time_idx": 0, "n_steps": 3})
    assert kelp(["info", str(path)]) == 0
    for text in (said, capsys.readouterr().out):
        assert "from the continuity of u and v (mode.w_source: continuity)" in text


def test_a_cut_column_keeps_its_w(tmp_path):
    """Layers left out by ``mode.max_levels`` still take part in the sum.  Mutant: the sum of the layers kept."""
    path = write(tmp_path / "a.nc", _flow())
    cut = _read(path, tmp_path, max_levels=3)
    assert len(cut) == 3
    np.testing.assert_array_equal(cut, _read(path, tmp_path)[:3])


def test_the_water_that_crosses_an_open_boundary(tmp_path):
    """A current through the whole grid: at the ends the box takes in or loses the water that crosses the edge
    of the mesh, and nothing moves up or down.  Mutant: every edge of the mesh a coast."""
    case = Case(u=lambda x, y, s, t: 0.5 * (1 + s) + 0 * x)
    got = _read(write(tmp_path / "a.nc", case), tmp_path)
    assert np.abs(got).max() < 1e-9


def test_an_exchange_in_two_layers_through_an_open_boundary(tmp_path):
    """As much goes out below as comes in above: the whole column is balanced with the water at the edge or
    without it, the layers only with it.  Mutant: the sums over the column compared."""
    case = Case(u=lambda x, y, s, t: np.where(s > -0.5, 0.5, -0.5) + 0 * x, siglev=np.array([0.0, -0.25, -0.5, -1.0]))
    case.u[:, 2] = -(case.u[:, :2] * 0.25).sum(1) / 0.5
    got = _read(write(tmp_path / "a.nc", case), tmp_path)
    assert np.abs(got).max() < 1e-9


@pytest.mark.parametrize("mode, text", [
    ({"var_w": "omega"}, "reads no vertical velocity"), ({"w_positive": "down"}, "reads no vertical velocity"),
    ({"Fdrift3D": False, "Fdrift2D": True}, "3-D")])
def test_refusals(mode, text):
    with pytest.raises(ValueError, match=text):
        ModeConfig(**{**MODE, **mode})


def test_other_meshes():
    """Refused where the reader has no such way, accepted where w always comes from the flow.  Mutant: the key
    passed over."""
    def ask(kind, w_file=None):
        refuse_w_source(NS(mode=ModeConfig(**MODE), mesh=NS(type=kind, options={}), data=NS(ncinput_w=w_file)),
                        declaration(kind))
    with pytest.raises(ValueError, match="fesom2.*does not compute.*valid: .*file, zero"):
        ask("fesom2")
    with pytest.raises(ValueError, match="remove data.ncinput_w"):
        ask("fvcom", "w.nc")
    ask("fvcom"), ask("roms")
