"""Reference runs of the exact C-grid path: every case of
``tests/_gen_golden_cgrid.py`` re-run and compared with its stored file.

Two modes, chosen by the ``ENV.json`` fingerprint beside the files
(``tests/_bitwise.golden_env_matches``) and printed by the test:

* **exact** - this environment made the files: every array has the same dtype,
  shape and values (``np.array_equal``, NaN equal to NaN; the sign of a zero is
  not compared).  Only this mode shows that a change leaves the runs as they
  were.
* **tolerance** - another environment, where the last bit of a transcendental
  function may differ: float arrays to ``rtol = atol = 1e-9``, everything else
  exact.

Attributes compare as strings.  An attribute that was given another name, or
whose value is spelled differently, since the files were written is listed in
:data:`RENAMED_ATTRS` / :data:`RENAMED_VALUES`, one written only since then with
its value in :data:`NEW_ATTRS`.

A failure means a C-grid run changed.  If that is intended, regenerate the
files (the generator's docstring has the command) and say why in the commit.
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")

from tests._bitwise import golden_env_matches  # noqa: E402
from tests._gen_golden_cgrid import CASES, coverage, run_case  # noqa: E402

GOLDEN_DIR = Path(__file__).resolve().parent / "data" / "golden_cgrid"
#: True: compare exactly; False: the tolerance mode
EXACT = golden_env_matches(GOLDEN_DIR)
RTOL = ATOL = 1e-9
#: name of a global attribute in the files -> its present name
RENAMED_ATTRS: dict = {"nemo_cgrid_layout": "mesh_layout",
                       "nemo_partial_cells": "partial_cells"}
#: (present name, value in the files) -> its present value
RENAMED_VALUES: dict = {("uv_interp", "nemo_cgrid"): "side"}
#: attribute the files do not have -> the value it must have where a run writes it
NEW_ATTRS: dict = {"attr__sample_interp": "cell and layer value"}

#: per case, the least number of particles that meet a feature
#: (``_gen_golden_cgrid.coverage``)
_FOLD = {"fold": 2, "seam": 1}
_DEEP = {"depths": 15, "layers": 15, "bottom": 9}
NEEDS = {
    "2d_open_crop": {"left": 15}, "3d_open_crop": {"left": 15, **_DEEP},
    "2d_diffusion_uniform": {"left": 15}, "2d_on_3d_mesh": {"thin": 15},
    "3d_full_rk4": {"floor": 3, **_DEEP}, "3d_zps_shrunk_rk4": {"floor": 3, **_DEEP},
    "3d_zps_porous_rk2": {"floor": 3, **_DEEP}, "3d_zps_euler_back": _DEEP,
    "3d_float32": _DEEP, "3d_prefetch": _DEEP, "3d_shared": _DEEP,
    "3d_sampled": {"floor": 3, **_FOLD, **_DEEP},
    **{n: _FOLD for n in ("2d_foldT_halo", "2d_foldT_nohalo", "2d_foldF_halo",
                          "2d_foldF_nohalo", "2d_walk")},
    **{n: {**_FOLD, **_DEEP} for n in ("3d_foldT_zps", "3d_foldF_zps", "3d_statistics",
                                       "3d_restart")}}


def _load(name):
    with np.load(GOLDEN_DIR / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def _present(stored):
    """The stored result with its attributes under their present spelling."""
    out = {}
    for k, v in stored.items():
        if k.startswith("attr__"):
            name = RENAMED_ATTRS.get(k[6:], k[6:])
            k, v = f"attr__{name}", np.array(RENAMED_VALUES.get((name, str(v)), str(v)))
        out[k] = v
    return out


def _compare(got, stored, exact):
    exp = _present(stored)
    exp.update({k: np.array(v) for k, v in NEW_ATTRS.items() if k in got})
    assert sorted(got) == sorted(exp), (
        f"keys differ: missing {sorted(set(exp) - set(got))}, "
        f"extra {sorted(set(got) - set(exp))}")
    for k in sorted(exp):
        a, b = got[k], exp[k]
        if k.startswith(("attr__", "statsattr__")):
            assert str(a) == str(b), f"{k}: {str(a)!r} != {str(b)!r}"
            continue
        assert a.dtype == b.dtype, f"{k}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{k}: shape {a.shape} != {b.shape}"
        if b.dtype.kind == "f" and not exact:
            np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=k)
        else:
            np.testing.assert_array_equal(a, b, err_msg=k)


def test_mode(capsys):
    """Prints the mode; the files are those of the cases."""
    with capsys.disabled():
        print(f"\n[golden_cgrid: {'exact' if EXACT else 'TOLERANCE (no proof of identity)'}"
              " comparison]", end=" ")
    assert sorted(p.stem for p in GOLDEN_DIR.glob("*.npz")) == sorted(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden(name, tmp_path):
    _compare(run_case(name, tmp_path), _load(name), EXACT)


@pytest.mark.parametrize("name", sorted(set(CASES) - {"flow_sampler_3d"}))
def test_case_meets_its_features(name, tmp_path):
    """The stored runs do cross what the case is named after."""
    res = _load(name)
    seen = coverage(name, res, tmp_path)
    need = {"cells": 15, "shore": 15, "dry": 3, **NEEDS.get(name, {})}
    short = {k: (seen[k], n) for k, n in need.items() if seen[k] < n}
    assert not short, f"{name}: (found, needed) {short}"
    if "thetao" in res:                             # sampled in water, missing on land
        assert 0 < np.isnan(res["thetao"]).sum() < res["thetao"].size / 2
    if "rows__sections__line" in res:
        assert set(res["rows__sections__line"].tolist()) == {0, 1}
        assert (res["stats__flow__sum_w"] != 0).sum() >= 10


def test_sampler_case_meets_its_features():
    res = _load("flow_sampler_3d")
    assert len(np.unique(res["bed_depth"][res["bed_depth"] > 0])) > 50
    assert (res["bed_depth"] == 0).sum() >= 3
    below = res["z"] >= res["bed_depth"]
    assert below.sum() >= 10 and (res["u__0"][below] == 0).all()
    # (a bottom cell deeper than all its neighbours is water at rest)
    for u, later in (("u__0", "u__14400"), ("u__14400", "u__39600")):
        assert ((res[u] != 0) & (res[u] != res[later]))[~below].sum() > 130


def test_compare_modes():
    """A change of one unit in the last place fails the exact mode only; a
    larger one, another dtype and another integer fail both modes; the sign of
    a zero fails neither."""
    exp = _present(_load("3d_zps_shrunk_rk4"))
    i = np.flatnonzero(np.isfinite(exp["lon"]))[0]

    def changed(key, value=None, **kw):
        a = exp[key].copy()
        if value is not None:
            a.flat[i] = value
        return dict(exp, **{key: a}, **kw)
    ulp = changed("lon", np.nextafter(exp["lon"].flat[i], np.inf))
    with pytest.raises(AssertionError):
        _compare(ulp, exp, True)
    _compare(ulp, exp, False)
    zero = np.flatnonzero(exp["vel_u"] == 0)[0]
    minus = exp["vel_u"].copy()
    minus.flat[zero] = -minus.flat[zero]
    assert minus.tobytes() != exp["vel_u"].tobytes()
    for exact in (True, False):
        _compare(dict(exp, vel_u=minus), exp, exact)
        for bad in (changed("lon", exp["lon"].flat[i] * (1 + 1e-6)),
                    changed("status", exp["status"].flat[i] + 1),
                    dict(exp, z=exp["z"].astype(np.float32)),
                    dict(exp, attr__integrator=np.array("rk2"))):
            with pytest.raises(AssertionError):
                _compare(bad, exp, exact)
