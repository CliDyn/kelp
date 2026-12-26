# record0.py — python record0.py config.yaml : zero fraction of the surface elevation at records 0 / mid / end; the speeds where there is no elevation
import sys
import numpy as np
from kelp.core.config import load_config
from kelp.readers import _open_run_dataset, _prepare_dataset, get_reader, load_run_mesh
cfg = load_config(sys.argv[1]); rd = get_reader(cfg.mesh.type)
mesh = load_run_mesh(rd, cfg)
ds = _open_run_dataset(rd, mesh, cfg)                      # as kelp run and kelp info open it
_prepare_dataset(rd, mesh, ds, cfg.mode)
n = ds.sizes["time"]
rows = []
for t in (0, n // 2, n - 1):
    f = rd.read_velocities(ds, t, mesh, cfg.mode)
    a = np.concatenate([np.ravel(f.u), np.ravel(f.v)])
    a = a[np.isfinite(a) & (a != 0.0)]                     # without land
    rows.append((t, np.mean(f.eta == 0.0), np.sqrt(np.mean(a ** 2)) if a.size else 0.0))
if any(zero < 1.0 for _, zero, _ in rows):
    for t, zero, _ in rows:
        print(f"record {t}: ssh zero fraction {zero:.3f}")   # ~1.0 at record 0 = cold start
else:                                                      # the reader gives no elevation for this mesh, or the files hold none
    print("no surface elevation to look at (eta is 0 in every record); the speeds instead:")
    for t, _, rms in rows:
        print(f"record {t}: rms of the velocity components {rms:.4f} m/s")
    print("zero or far smaller speeds at record 0 = cold start; similar speeds do not prove that the spin-up is over: "
          "look into the description of the model run")
