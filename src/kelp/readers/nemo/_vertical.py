"""NEMO z-level vertical grid: partial-step checks and thicknesses.

The checks refuse what the C-grid path does not support (s-coordinates,
ice-shelf cavities, face thicknesses off the partial-step rule);
:func:`_partial_level` brings face thicknesses to the form one partial level
per face.
"""
from __future__ import annotations

import numpy as np


def _refuse_unsupported_vertical(ds, path) -> None:
    """z-levels with partial bottom cells only: s-coordinates and ice-shelf
    cavities are refused (the file's attributes, ``top_level``, ``misf``)."""
    vc = ds.attrs.get("VertCoord")
    if vc is not None and str(vc).strip().lower() not in ("zco", "zps"):
        raise NotImplementedError(
            f"mesh file {path!r}: VertCoord = {str(vc)!r}; only z-levels "
            "(zco, zps) are supported, not s-coordinates")
    # only real cavities: the variables count at WET columns (ORCA05 mesh_mask
    # carries misf = 1 and isfdraft = 0 there, and 0 on land)
    if "tmask" in ds.variables:
        tm = np.asarray(ds["tmask"]).squeeze()
        wet = (tm > 0.5).any(0) if tm.ndim == 3 else tm > 0.5
    elif "bottom_level" in ds.variables:
        wet = np.asarray(ds["bottom_level"]).squeeze() > 0
    else:
        wet = None
    cav = int(np.asarray(ds.attrs.get("IsfCav", 0)).reshape(-1)[0]) != 0
    for name, bad in (("misf", lambda a: a > 1), ("top_level", lambda a: a > 1),
                      ("isfdraft", lambda a: a > 0)):
        if cav or name not in ds.variables:
            continue
        a = np.asarray(ds[name]).squeeze()
        cav = bool((bad(a) if wet is None or a.shape != wet.shape else bad(a) & wet).any())
    if cav:
        raise NotImplementedError(
            f"mesh file {path!r} has ice-shelf cavities (IsfCav / misf > 1 / "
            "top_level > 1 / isfdraft > 0 at wet columns); they are not "
            "supported (levels must start at the surface)")


def _check_zps_rule(zw, nlev, e3b, e3u0, e3v0):
    """Load-time consistency check: the model's face thickness at a face's
    bottom level must be the NEMO partial-step rule, the smaller of its two
    cells' thickness there (``e3u(j,i) = min(e3t(j,i), e3t(j,i+1))``; ``v``
    likewise towards ``j+1``).  Interior faces of wet cells only (the crop's
    last column / row has no neighbour cell here; the mesh keeps the file's
    value there).  The kernel uses the file's e3u_0 / e3v_0, not this rule."""
    ref = np.diff(zw)

    bad = 0.0
    for e3f, sl_a, sl_b in ((e3u0, np.s_[:, :-1], np.s_[:, 1:]),
                            (e3v0, np.s_[:-1, :], np.s_[1:, :])):
        na, nb = nlev[sl_a], nlev[sl_b]
        kb = np.minimum(na, nb) - 1
        wet = kb >= 0
        k = np.maximum(kb, 0)
        rule = np.minimum(np.where(na - 1 == k, e3b[sl_a], ref[k]),
                          np.where(nb - 1 == k, e3b[sl_b], ref[k]))
        got = np.take_along_axis(e3f[(slice(None),) + sl_a], k[None], 0)[0]
        bad = max(bad, float(np.max(np.abs(got - rule)[wet] / rule[wet], initial=0.0)))
        above = np.arange(len(ref))[:, None, None] < kb[None]      # wet levels above the bottom
        bad = max(bad, float(np.max(np.abs(e3f[(slice(None),) + sl_a] / ref[:, None, None] - 1)
                                    * above, initial=0.0)))
    if bad > 1e-4:
        raise ValueError(
            "mesh.nemo_grid: cgrid 3-D: e3u_0/e3v_0 differ from the partial-step "
            f"rule min(e3t_0 of the two cells) by {bad:.2e} (relative); only "
            "z-levels with partial steps (zps) are supported")


def _partial_level(zw, e3):
    """Compact form of zps thicknesses ``e3 (K, n)``: per point the first level
    whose thickness differs from the reference layer and that thickness ->
    ``(kb int32, th)``, both ``(n,)``; ``kb = -1`` where none does.  Only a
    face's bottom wet level can differ (zps; the reader checks it); levels
    below it are land."""
    ref = np.diff(zw)[:, None]
    diff = np.abs(e3 - ref) > 1e-4 * ref
    kb = np.where(diff.any(0), diff.argmax(0), -1).astype(np.int32)
    th = np.take_along_axis(e3, np.maximum(kb, 0)[None], 0)[0]
    return kb, np.where(kb >= 0, th, 0.0)
