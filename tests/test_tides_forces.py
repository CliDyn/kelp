"""``modules.tides`` beside grains on the bed and icebergs: the water that pulls on them holds the tide.

The tide of these tests is made up.  ``ssa`` has a period of half a year, so over a few hours its current
stands still, and a run with it can be compared with one whose model has the same steady current."""
import numpy as np
import pytest
import xarray as xr

from kelp.numerics.tides import power_law_share, time_factors
from tests import _column_mesh as cm
from tests import _iceberg_case as ice
from tests import test_buoyancy_resuspend as sand
from tests._tides_files import write_fes


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def atlas(folder, constituent, east, north):
    write_fes(folder, (constituent,), lambda c, x, y: complex(east), lambda c, x, y: complex(north))
    return {"tides": {"atlas": "fes2014", "path": str(folder)}}


def tide(data, constituent, east, north, seconds=0.0):
    """The current of :func:`atlas` that many seconds after the first record of ``data``."""
    with xr.open_dataset(data) as ds:
        start = np.datetime64(ds["time"].values[0])
    days = (start - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "s") / 86400.0
    f = complex(np.ravel(time_factors((constituent,), days + seconds / 86400.0))[0])
    return (east * f).real, (north * f).real


def test_power_law():
    """Soulsby (1997): the mean over the depth is 1, near the bed the current is weaker."""
    z = (np.arange(200000) + 0.5) / 200000
    assert power_law_share(z * 40.0, 40.0).mean() == pytest.approx(1.0, abs=2e-3)
    assert power_law_share(0.32 * 40.0, 40.0) == pytest.approx(1.0)
    assert power_law_share(1.0, 40.0) == pytest.approx((1.0 / 12.8) ** (1.0 / 7.0))
    assert power_law_share(30.0, 40.0) == 1.07


def test_the_stress_on_the_bed_holds_the_tide(tmp_path):
    """Model currents of 1, 0.6 and 0.1 m/s in the three layers above a bed at 40 m (the lowest is 15 m thick) and
    a tide across them: grains with thresholds 1 % below and above the stress of the sum part.  Mutants: no tide,
    the tide of the mean over the depth, a sum of the squares -> red."""
    case = sand._channel(tmp_path, [1.0, 0.6, 0.1, 2.0], **sand._PARTIAL)
    east, north = 0.2 + 0.3j, 0.4 - 0.1j
    module = atlas(tmp_path / "atlas", "m2", east, north)
    u, v = tide(case[1], "m2", east, north, 600.0)          # the second step begins there
    share = power_law_share(7.5, 40.0)
    speed = np.hypot(0.1 + share * u, share * v)
    assert speed > 0.15 and abs(speed - np.hypot(0.1, share * np.hypot(u, v))) > 0.01
    seeds = cm.seed_rows([40.0] * 8, columns=[sand._brackets(speed)])
    sand._run(sand._config(tmp_path / "run", case, seeds, sand._section(
        resuspend=sand._resuspend({"source": "seed_column", "column": 7}, 1.0e3)), steps=2, modules=module))
    sand._assert_bracketed(tmp_path / "run" / "out.nc")


@pytest.mark.parametrize("bed", [400.0, 100.0], ids=["afloat", "aground"])
def test_a_berg_in_the_tide(tmp_path, bed):
    """A berg in the steady tide drifts and melts as in a model with that current, also one that is aground,
    past which the tide flows.  Mutant: the tide left out of the water at the keel -> red."""
    days = np.arange(3.0)
    still = ice.ocean(tmp_path / "still", days=days, bed=bed)
    east, north = 0.25, 0.1
    u, v = tide(still.data, "ssa", east, north, 6 * 3600.0)
    flow = ice.ocean(tmp_path / "flow", days=days, bed=bed, u=u, v=v)
    assert np.hypot(u, v) > 0.05
    module = atlas(tmp_path / "atlas", "ssa", east, north)
    got = {}
    for name, sea, more in (("tide", still, module), ("model", flow, {}), ("none", still, {})):
        streams = {"atmos": ice.wind(tmp_path / name, days, u10=5.0)}
        got[name] = ice.run(ice.berg_config(tmp_path / name, sea, [ice.row(ice.LON0, ice.LAT0, 400.0, 300.0, 200.0)],
                                            streams, dt=1800.0, n_steps=24,
                                            change=lambda doc: doc["modules"].update(more)))
    t, m, n = (got[k] for k in ("tide", "model", "none"))
    assert (t["status"] == m["status"]).all()
    for name in ("lon", "lat"):
        way = m[name][0, -1] - m[name][0, 0]
        assert t[name][0, -1] - t[name][0, 0] == pytest.approx(way, rel=0.01)
    if bed < 200.0:
        assert np.ptp(t["lon"]) == 0.0
    melt = [float(k["berg_mass"][0, 0] - k["berg_mass"][0, -1]) for k in (t, m, n)]
    assert melt[0] == pytest.approx(melt[1], rel=0.01)
    assert bed > 200.0 or melt[1] > 1.02 * melt[2]
