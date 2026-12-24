"""What a run with icebergs asks of a mesh with velocities on the cell sides, and what ``kelp info``
says: the open edges, the bed, the record interval of the ocean, the refusals; and one short run per
model.

The files are those of ``tests/_side_iceberg_case.py``.  Every refusal has the same text in the run
and in ``kelp info`` and comes before any output.  Each test names the mutant of the source that
turns it red.
"""
import contextlib
import io
import warnings

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.tracking import run_tracking
from tests import _iceberg_case as ic, _side_iceberg_case as case
from tests._iceberg_case import BEACHED, GROUNDED, HOUR, OUTSIDE, SETTLED, SURFACED, row
from tests._info_refusal import info_error
from tests._interval_warning import interval_warnings, long_interval
from tests._map_file import centres, write

DRY = {"decay": False}                      # no melt
FLAT = {**ic.SURFACE, **DRY}
RECORDS = np.arange(0.0, 2.1, 0.25)         # days
COS = np.cos(np.deg2rad(ic.LAT0))
NOTE = ("modules.iceberg:   the bed is that of the {}, the sea surface at 0 m; bergs slide along "
        "closed sides and leave through open edges")


def _config(folder, model="nemo", seeds=None, *, wind=(0.0, 0.0), change=None, berg=DRY, dt=HOUR,
            n_steps=2, files=None, days=RECORDS, **kw):
    sea, streams = getattr(case, model)(folder, days=days, **(files or {}))
    streams["atmos"] = ic.wind(folder, np.arange(0.0, days[-1] + 0.1, 0.25), *wind)
    seeds = [row(-50.1, -65.1, 900, 700, 120)] if seeds is None else seeds
    return case.config(folder, sea, seeds, streams, dt=dt, n_steps=n_steps, berg=berg,
                       change=change, **kw)


def _info(cfg) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert kelp(["info", str(cfg)]) == 0
    return out.getvalue()


def _refusal(cfg) -> str:
    """The text of the run, the same as that of ``kelp info``; nothing is written."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        with pytest.raises(Exception) as why:
            run_tracking(load_config(str(cfg)))
        assert info_error(cfg) == str(why.value)
    assert not list(cfg.parent.glob("out*"))
    return str(why.value)


def _set(**keys):
    return lambda doc: doc["modules"]["iceberg"].update(keys)


# ---------------------------------------------------------------------------
# the edges, the bed and what is refused
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model, three_d", [("nemo", True), ("nemo", False), ("mitgcm", True)])
def test_regional_box_is_accepted(tmp_path, model, three_d):
    """A box of 9 degrees with open borders needs no ``boundaries_as_coast``, since the mesh knows
    them; ``kelp info`` says what bed, surface and edges are.  Mutant: ``open_edges_known`` False
    -> refused as on a mesh that does not say which of its edges are open.  With a map the bed is
    said once.  Mutant: the bed of the mesh said too -> red."""
    files = {"three_d": three_d, "border": "open"} if model == "nemo" else {}
    text = _info(_config(tmp_path, model, files=files, berg=DRY if three_d else FLAT))
    assert NOTE.format("cell") in text and "row iceberg_side" in text.replace("'", "")
    path = write(tmp_path / "relief.nc", centres(-60, -40, 0.5), centres(-75, -55, 0.5),
                 lambda lon, lat: 400.0 + 0.0 * lon, positive="down")
    text = _info(_config(tmp_path / "map", model, files=files, data={"maps": {"bed": {
        "path": path, "variable": "z"}}}, berg={**(DRY if three_d else FLAT),
                                                "bed_map": {"map": "bed"}}))
    assert "the bed is that" not in text and "bed: the map bed (relief.nc, z)" in text
    assert "iceberg:   the sea surface at 0 m; bergs slide along closed sides" in text


@pytest.mark.parametrize("model", ["nemo", "mitgcm"])
def test_boundaries_as_coast_is_refused(tmp_path, model):
    """Mutant: the key read as on the other meshes -> accepted."""
    assert _refusal(_config(tmp_path, model, change=_set(boundaries_as_coast=True))) == (
        "modules.iceberg: boundaries_as_coast: true, and this mesh knows its open edges: bergs leave "
        "there and slide along the coast; valid: no boundaries_as_coast")


@pytest.mark.parametrize("three_d", [True, False])
def test_diffusion_is_refused(tmp_path, three_d):
    """The reason is the diffusion, in 3-D too.  Mutant: the row of the diffusion after
    ``side_3d`` -> its list of modules."""
    text = _refusal(_config(
        tmp_path, files={"three_d": three_d}, berg=DRY if three_d else FLAT, numerics={
            "diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 1.0,
                          "kh_meridional": 1.0}}))
    assert "row 'iceberg_side_diffusion': numerics.diffusion.enabled: true; a random walk" in text


def test_no_bed(tmp_path):
    """A mesh file of the surface alone: refused without a depth variable, accepted with
    ``grounding: false``; with one the bed is that of the nearest node, as on other meshes."""
    files = {"three_d": False, "levels": False, "bathymetry": False}
    text = _refusal(_config(tmp_path / "none", files=files, berg=FLAT))
    assert text.startswith("modules.iceberg: grounding needs the bed depth and the mesh has none (")
    assert "a bathymetry or a mesh file with levels on a C-grid" in text
    text = _info(_config(tmp_path / "off", files=files, berg={**FLAT, "grounding": False}))
    assert "bergs slide along closed sides" in text and "the bed is that" not in text
    text = _info(_config(tmp_path / "flat", files={**files, "bathymetry": True}, berg=FLAT))
    assert NOTE.format("nearest node") in text


# ---------------------------------------------------------------------------
# the record interval of the ocean
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("names", [("UVEL", "VVEL"), ("U", "V"), ("uVeltave", "vVeltave")])
def test_cadence_of_the_velocity(tmp_path, names):
    """The interval is that of the files' own velocity, whatever its name: a day is accepted, a
    month gives a warning with its key.  Red on a reader that looks for a variable
    ``u``: an ``IndexError`` in both."""
    files = {"names": names}
    _info(_config(tmp_path / "day", "mitgcm", files=files, days=np.arange(3.0)))
    monthly = 30.0 * np.arange(3)
    texts = interval_warnings(_config(tmp_path / "month", "mitgcm", files=files, days=monthly))
    (text,) = texts
    assert "data.ncinput: role u: " in text
    assert "records 0 and 1 (2005-01-01T00:00:00 .. 2005-01-31T00:00:00) is 30 days" in text
    assert text.endswith(long_interval("iceberg", "ocean_max_interval_d", 86400))


def test_cadence_over_several_files(tmp_path):
    """The velocity in a file per record, its names against the order of the times, the scalars in
    another file: each interval comes from its own files, a day.  Red as above.  Mutant: the
    files in the order of their names -> the velocity passes, a warning for the temperature."""
    def files(doc):
        doc["data"]["ncinput"] = str(tmp_path / "part_*.nc")
    cfg = _config(tmp_path, "mitgcm", days=np.arange(3.0), berg={}, change=files)
    with xr.open_dataset(tmp_path / "ocean.nc", decode_times=False) as ds:
        for k in range(3):
            ds[["UVEL", "VVEL"]].isel(time=[k]).to_netcdf(tmp_path / f"part_{3 - k}.nc")
        ds[["THETA", "SALT"]].to_netcdf(tmp_path / "part_scalars.nc")
    assert NOTE.format("cell") in _info(cfg)
    doc = yaml.safe_load(cfg.read_text())
    doc["modules"]["iceberg"]["ocean_max_interval_d"] = 0.5
    cfg.write_text(yaml.safe_dump(doc))
    assert ("roles u, t_top, s_top, t_keel, side_rate: the interval between records 0 and 1 "
            "(2005-01-01T00:00:00 .. 2005-01-02T00:00:00) is 1 day") in "\n".join(interval_warnings(cfg))


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("three_d", [True, False])
def test_the_floor_of_the_cell(tmp_path, three_d):
    """0.5 m/s to the east over a bottom step at 50 W, 400 m deep before it and 180 m behind: a
    draft of 207 m is aground in step 3, less than a step's way behind the side; drafts of 166 and
    180 m (179.95) pass.  Mutant, red in 2-D: the depth of the nearest node, aground in step 10,
    half a cell further on."""
    seeds = [row(-50.1, lat, 1500, 1200, thick) for lat, thick in
             ((-65.1, 250), (-64.6, 200), (-64.1, 217))]
    cfg = _config(tmp_path, seeds=seeds, n_steps=12, berg=DRY if three_d else FLAT,
                  files={"u": 0.5, "three_d": three_d,
                         "bed": lambda lon, lat: np.where(lon > -49.9, 180.0, 400.0)})
    t = ic.run(cfg)
    aground = t["status"] == SETTLED
    assert aground.any(axis=1).tolist() == [True, False, False]
    assert aground[0].argmax() == 2 and (t["failure_reason"][0, 2:] == GROUNDED).all()
    assert 0.0 < (t["lon"][0, -1] + 50.0) * COS * ic.M < 0.5 * HOUR
    np.testing.assert_allclose(t["berg_water_depth"][0, [0, 1, 2]], [400.0, 400.0, 180.0], rtol=1e-12)
    assert (t["lon"][1:, -1] > -49.9).all()


#: off the coast in the east, over the bank in the south, in the pack ice, small in warm water,
#: beside the open edge in the west
SEEDS = [row(-49.0, -64.9, 300, 200, 60), row(-50.1, -66.2, 1500, 1200, 250),
         row(-53.1, -64.4, 900, 700, 120), row(-50.4, -63.9, 14, 11, 10, scale=500),
         row(-53.8, -66.0, 400, 300, 90)]


@pytest.mark.parametrize("three_d", [True, False])
def test_short_run_on_nemo_files(tmp_path, three_d):
    """Wind and current against a coast, onto a bank, in the ice, melt, and a way out of the box,
    with ``numerics.beaching`` on: a berg slides, one is aground, one moves with the ice of 0.1 and
    0.05 m/s, one loses more than half of its mass, one leaves, none is beached.  Mutants: the
    eastward ice speed 0 -> the third; the open edge a coast -> the last."""
    files = {
        "three_d": three_d, "temp": 6.0, "border": "open", "land": lambda lon, lat: lon > -48.6,
        "u": lambda d, z, lon, lat: np.where(lon < -53.4, -0.6, 0.3), "v": 0.02,
        "bed": lambda lon, lat: np.where((lon > -49.9) & (lat < -65.9), 180.0, 400.0),
        "ice": {**case.PACK, "conc": lambda d, lon, lat: np.where(
            (lon < -51.5) & (lat > -65.1), 0.95, 0.0)}}
    cfg = _config(tmp_path, seeds=SEEDS, wind=(12.0, 4.0), files=files, n_steps=12, dt=2 * HOUR,
                  berg={} if three_d else ic.SURFACE,
                  numerics={"beaching": {"enabled": True, "criteria": ["on_failure"]}})
    assert "numerics.beaching has no effect on icebergs" in _info(cfg)
    t = ic.run(cfg)
    assert t["status"][:, -1].tolist() == [SURFACED, SETTLED, SURFACED, SURFACED, OUTSIDE]
    assert not (t["status"] == BEACHED).any() and t["berg_n_slid"][0] > 0
    assert t["berg_n_locked"][2] == 12
    moved = np.diff(t["lon"][2]) * np.cos(np.deg2rad(t["lat"][2, 1:])) * ic.M / (2 * HOUR)
    np.testing.assert_allclose(moved, case.PACK["u"], rtol=2e-3)
    np.testing.assert_allclose(np.diff(t["lat"][2]) * ic.M / (2 * HOUR), case.PACK["v"], rtol=2e-3)
    assert t["berg_mass"][3, -1] < 0.5 * t["berg_mass"][3, 0]
    assert not any(t[f"berg_n_no_{what}"].any() for what in ("wind", "water", "ice", "bed"))


@pytest.mark.parametrize("three_d", [True, False])
def test_short_run_on_mitgcm_files(tmp_path, three_d):
    """Two islands, a floor of 40 to 100 m, open borders and ice in the west: one berg slides, one
    is aground, one drifts, one leaves, one moves with the ice.  Red on a reader that looks for a
    variable ``u``: an ``IndexError``."""
    seeds = [row(-49.1, -64.7, 300, 200, 20), row(-50.2, -63.3, 600, 500, 115),
             row(-50.3, -66.1, 300, 200, 40), row(-46.7, -63.8, 400, 300, 30),
             row(-50.9, -64.4, 500, 400, 30)]
    cfg = _config(tmp_path, "mitgcm", seeds, wind=(12.0, 3.0), n_steps=12, dt=2 * HOUR,
                  berg={} if three_d else ic.SURFACE,
                  files={"u": 0.3, "v": 0.05, "temp": 2.0, "islands": ((4, 6), (4, 7)),
                         "three_d": three_d, "ice": {**case.PACK, "conc": lambda lon, lat: np.where(
                             lon < -50.5, 0.95, 0.2)}})
    assert NOTE.format("cell") in _info(cfg)
    t = ic.run(cfg)
    assert t["status"][:, 0].tolist() == [SURFACED, SETTLED, SURFACED, SURFACED, SURFACED]
    assert t["status"][:, -1].tolist() == [SURFACED, SETTLED, SURFACED, OUTSIDE, SURFACED]
    assert t["berg_n_slid"][0] > 0 and t["berg_n_locked"].tolist() == [0, 0, 0, 0, 12]
    moved = np.diff(t["lon"][4]) * np.cos(np.deg2rad(t["lat"][4, 1:])) * ic.M / (2 * HOUR)
    np.testing.assert_allclose(moved, case.PACK["u"], rtol=2e-3)
    assert (t["berg_mass"][:, 1] < t["berg_mass"][:, 0])[[0, 1, 2, 3]].all()
    assert not any(t[f"berg_n_no_{what}"].any() for what in ("wind", "water", "ice", "bed"))
