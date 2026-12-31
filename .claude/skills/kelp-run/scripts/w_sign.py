# w_sign.py — python w_sign.py config.yaml : the FILE's mean w, 2°S–2°N, 150–100°W, level nearest 50 m, records 1–30
import sys
import numpy as np
from kelp.core.config import load_config
from kelp.core.rotation import euler_matrix, unrotate_lonlat
from kelp.readers import _open_run_dataset, _prepare_dataset, get_reader, load_run_mesh
from kelp.readers._declare import declaration
cfg = load_config(sys.argv[1])
if cfg.mode.w_source in ("zero", "continuity"):
    print(f"no sign to check: the run reads no vertical velocity of the water (mode.w_source: {cfg.mode.w_source})")
    sys.exit(0)
if declaration(cfg.mesh.type).computes_w(cfg.mesh.options):
    print(f"no sign to check: mesh.type {cfg.mesh.type} computes w from the flow through the sides of the cells; leave mode.w_positive unset")
    sys.exit(0)
if cfg.mesh.type == "fvcom":
    print("no sign to check: omega of FVCOM is positive up, and the reader takes it so; leave mode.w_positive unset")
    sys.exit(0)
cfg.mode.w_positive = "up"                                 # read AS IF positive up: file w = −(KELP's positive-down w)
rd = get_reader(cfg.mesh.type)
mesh = load_run_mesh(rd, cfg)
ds = _open_run_dataset(rd, mesh, cfg)                      # as kelp run and kelp info open it
_prepare_dataset(rd, mesh, ds, cfg.mode)
cells = mesh.sides is not None                             # w stands in the cells of the grid, else at the nodes
lon, lat = (mesh.elem_center_lon, mesh.elem_center_lat) if cells else (mesh.nodes_lon, mesh.nodes_lat)
if mesh.rotation_angles is not None:                       # rotated mesh: back to geographic
    lon, lat = unrotate_lonlat(lon, lat, euler_matrix(*mesh.rotation_angles))
k = int(np.argmin(np.abs(mesh.sigma - 50.0)))
box = (np.abs(lat) <= 2) & (lon >= -150) & (lon <= -100)     # equatorial upwelling; a regional store needs its own region of known sign
if cells:
    box &= mesh.sides.cell_levels > k                      # without land
assert box.sum() >= 10, "store does not cover 2°S–2°N, 150–100°W: run this on a config that points at the global SOURCE files (before any crop), or pick a region of known up- or downwelling inside the store"
n = ds.sizes["time"]; recs = range(min(1, n - 1), min(31, n))  # records 1–30 (record 0 may be a cold start), fewer on a short store
w = np.mean([-rd.read_velocities(ds, t, mesh, cfg.mode).w[k, box].mean() for t in recs])
print(f"mean w (file) = {w:+.2e} m/s at {mesh.sigma[k]:.0f} m over {int(box.sum())} {'cells' if cells else 'nodes'} -> mode.w_positive: {'up' if w > 0 else 'down'}")
