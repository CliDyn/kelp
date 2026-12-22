"""The units of the concentration of a pure-ice run, decided from the values.

A concentration store is a fraction (0-1) or a percentage (0-100); its
``units`` attribute is not trusted (an archive with ``units = "%"`` holding
fractions exists).  The rule:

- one segment per source file of the concentration the run reads, in the
  order the run reads them (a single file or store is one segment; the
  FESOM2 yearly layout one per ``<var>.fesom.<YYYY>.nc``; a HEALPix scalar
  store joined by ``data.ncinput_scalars`` one, named by its path);
- in each segment the maxima over the run's nodes of each record are
  scanned from the first record the run reads there to the end of the file
  in the travel direction; a record whose maximum is not finite or ``<= 0``
  holds no ice; the first record with ice decides: ``M <= 1.01`` fraction,
  ``15 < M <= 101`` percent, ``M > 101`` refused; ``1.01 < M <= 15`` looks
  further for the first maximum above 15 (percent, or refused above 101),
  none -> ambiguous; no ice -> none;
- the first segment must decide fraction or percent; a later one must agree,
  or be ambiguous in a percent run (a file with little ice);
- a ``units`` attribute that disagrees with the decision gives a warning.

The records of a FESOM2 yearly file are mapped to the merged axis by order
(record ``k`` of file ``j`` is merged record ``sum(n_i, i < j) + k``); a test
pins that the decoded stamps of each file equal the merged stamps on its
range for every layout a pure-ice run reads.

Only synthetic files in ``tmp_path``.  Each test names the mutant that
turns it red.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from tests._sea_ice_meshes import lonlat_mesh
from tests._sea_ice_synth import (NPIX, daily_stamps, fesom2_ice_case, healpix_ice_set,
                                  pixel_field, write_fesom2_yearly, write_healpix_store)


@pytest.fixture
def fresh_warnings(monkeypatch):
    """The HEALPix reader's once-per-process warnings, emptied for the test."""
    import kelp.readers.healpix as hpx
    monkeypatch.setattr(hpx, "_WARNED", set())


def _mode(**kw):
    from kelp.core.config import ModeConfig
    base = dict(Fdrift2D=True, Fdrift3D=False, var_u="uice", var_v="vice")
    base.update(kw)
    return ModeConfig(**base)


def _config(mesh_type, ncinput):
    """The parts of a run configuration the units decision reads."""
    return SimpleNamespace(mesh=SimpleNamespace(type=mesh_type),
                           data=SimpleNamespace(ncinput=str(ncinput)),
                           mode=_mode())


def _small_mesh():
    """A 5 x 5 node lon/lat patch at 70-72 N (25 nodes)."""
    return lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)


def _open_fesom2(path, **kw):
    from kelp.readers.fesom2 import Fesom2Reader
    return Fesom2Reader.open_dataset(str(path), mode_cfg=_mode(), extra_vars=("a_ice",), **kw)


# ---------------------------------------------------------------------------
# the scan of one segment
# ---------------------------------------------------------------------------

#: records 150-170 without ice in a year of fractions
_GAP = [0.97] * 150 + [0.0] * 21 + [0.97] * 194

#: (maxima, start, direction, expected kind, expected deciding record); the
#: first nine rows are the single-decision rows of the rule (a
#: scan from record 0, the first record with ice deciding), the next five its
#: scan rows, then the band edges
_SCAN_ROWS = {
    "fractions_under_percent_attribute": ([0.0, 1.0], 0, 1, "fraction", 1),
    "fraction_with_nan": ([0.99], 0, 1, "fraction", 0),
    "percent_0_100": ([100.0], 0, 1, "percent", 0),
    "percent_under_fraction_attribute": ([99.2], 0, 1, "percent", 0),
    "remap_overshoot": ([1.004], 0, 1, "fraction", 0),
    "ambiguous_single": ([7.5], 0, 1, "ambiguous", None),
    "neither_250": ([250.0], 0, 1, "refused", 0),
    "no_ice": ([0.0, float("nan")], 0, 1, "none", None),
    "first_ice_free_then_percent": ([0.0, 64.0], 0, 1, "percent", 1),
    "gap_forward_from_165": (_GAP, 165, 1, "fraction", 171),
    "gap_backward_from_165": (_GAP, 165, -1, "fraction", 149),
    "band_then_percent": ([0.0, 4.2, 7.5, 12.0, 38.0, 55.0], 0, 1, "percent", 4),
    "band_to_the_end": ([0.0, 4.2, 7.5, 12.0, 0.0], 0, 1, "ambiguous", None),
    "backward_band_then_percent": ([64.0, 0.0, 9.0, 3.0], 3, -1, "percent", 0),
    "edge_1_01_fraction": ([1.01], 0, 1, "fraction", 0),
    "edge_15_band": ([15.0], 0, 1, "ambiguous", None),
    "edge_101_percent": ([101.0], 0, 1, "percent", 0),
    "band_then_above_101": ([3.0, 0.5, 120.0], 0, 1, "refused", 2),
    "negative_no_ice": ([-1.0, -0.5], 0, 1, "none", None),
    "just_above_1_01_band": ([1.011], 0, 1, "ambiguous", None),
    "just_above_15_percent": ([15.01], 0, 1, "percent", 0),
    "just_above_101_refused": ([101.01], 0, 1, "refused", 0),
    "band_then_15_stays_band": ([3.0, 15.0], 0, 1, "ambiguous", None),
    "band_then_just_above_15_percent": ([3.0, 15.01], 0, 1, "percent", 1),
}


@pytest.mark.parametrize("row", sorted(_SCAN_ROWS))
def test_units_scan_table(row):
    """Each row: the record maxima of one file, the first record the run reads
    there, the travel direction, and the decision with its deciding record
    (the decision table of the rule).  Among them: a year of fractions 0.97
    with records 150-170 ice-free, the scan from record 165 decides fraction
    at record 171 forward and at record 149 backward; maxima 0, 4.2, 7.5, 12,
    38, 55 decide percent at record 4 (the band looks further); 0, 4.2, 7.5,
    12, 0 stay ambiguous; 64, 0, 9, 3 from record 3 backward decide percent
    at record 0.  The thresholds are inclusive on their lower side only: 1.01,
    15 and 101 decide fraction, band and percent, while 1.011, 15.01 and
    101.01 just above them open the band, decide percent and are refused; a
    15 after the band has opened stays in the band, 15.01 decides percent.
    An ambiguous result carries the largest maximum of the band (12 for 0,
    4.2, 7.5, 12, 0), the largest finite maximum above 0 the scan passed.

    Mutants: the scan from record 0 instead of ``start`` -> red (the gap rows
    decide at record 0); the band refused without looking further -> red
    (``band_then_percent`` and ``backward_band_then_percent`` come back
    ambiguous or refused); ``FRACTION_MAX = 2.0`` -> red
    (``just_above_1_01_band``); ``AMBIGUOUS_MAX = 25.0`` -> red
    (``just_above_15_percent``); ``PERCENT_MAX = 110.0`` -> red
    (``just_above_101_refused``); the in-band test ``m < AMBIGUOUS_MAX`` ->
    red (``band_then_15_stays_band``); the band maximum not updated -> red
    (``band_to_the_end`` gives 4.2)."""
    from kelp.engine.primary_ice import UnitsScan, units_scan
    maxima, start, direction, kind, index = _SCAN_ROWS[row]
    got = units_scan(np.asarray(maxima, dtype=np.float64), start, direction)
    assert isinstance(got, UnitsScan)
    assert (got.kind, got.index) == (kind, index)
    if index is not None:
        assert got.m == pytest.approx(maxima[index], rel=0, abs=0)
    if kind == "ambiguous":
        passed = maxima[start::direction]
        assert got.m == max(v for v in passed if math.isfinite(v) and v > 0.0)
    if kind == "none":
        assert got.m is None


def test_units_scan_reads_only_up_to_the_decision():
    """The scan stops at the deciding record: a sequence that raises past
    record 2 decides fraction at record 1 without touching record 3 (the
    reads of a long file stop early).

    Mutant: maxima taken for the whole file first -> red (IndexError raised
    by the probe)."""
    from kelp.engine.primary_ice import units_scan

    class Probe:
        def __len__(self):
            return 365

        def __getitem__(self, k):
            if k > 2:
                raise IndexError(f"record {k} read")
            return [0.0, 0.8, 0.9][k]

    assert units_scan(Probe(), 0, 1).index == 1


# ---------------------------------------------------------------------------
# the decision across segments
# ---------------------------------------------------------------------------

def _scan(maxima, start=0, direction=1):
    from kelp.engine.primary_ice import units_scan
    return units_scan(np.asarray(maxima, dtype=np.float64), start, direction)


def test_units_recheck_table():
    """A fraction file then a file with maxima 0, 71 -> refused (the run
    changes units), the message naming the later file, its record and
    maximum; percent (maximum 95) then a file with maxima 0, 3, 6 -> accepted
    (ambiguous by itself: little ice, which fits percent); a fraction run
    then such an ambiguous file -> refused; a first file ambiguous or
    without ice -> refused; a maximum above 101 in a later file -> refused.

    Mutant: the recheck refusing an ambiguous later file in a percent run ->
    red (``percent_then_ambiguous`` raises)."""
    from kelp.engine.primary_ice import units_recheck
    frac, pct = _scan([0.0, 0.9]), _scan([0.0, 95.0])
    labels = ["a_ice.fesom.2005.nc", "a_ice.fesom.2006.nc"]

    with pytest.raises(ValueError) as exc:
        units_recheck([frac, _scan([0.0, 71.0])], labels)
    msg = str(exc.value)
    assert "a_ice.fesom.2006.nc" in msg and "record 1" in msg and "71.0" in msg
    assert "fraction" in msg and "percent" in msg

    assert units_recheck([pct, _scan([0.0, 3.0, 6.0])], labels) == "percent"
    assert units_recheck([frac, _scan([0.5])], labels) == "fraction"
    assert units_recheck([pct], labels[:1]) == "percent"

    with pytest.raises(ValueError, match="a_ice.fesom.2006.nc"):
        units_recheck([frac, _scan([0.0, 3.0, 6.0])], labels)
    with pytest.raises(ValueError, match="a_ice.fesom.2005.nc"):
        units_recheck([_scan([0.0, 3.0, 6.0]), pct], labels)
    with pytest.raises(ValueError, match="a_ice.fesom.2005.nc"):
        units_recheck([_scan([0.0, 0.0]), pct], labels)
    with pytest.raises(ValueError, match=r"250.0 at record 0 of a_ice.fesom.2006.nc"):
        units_recheck([pct, _scan([250.0])], labels)
    with pytest.raises(ValueError, match=r"250.0 at record 0 of a_ice.fesom.2005.nc"):
        units_recheck([_scan([250.0]), pct], labels)


def test_units_recheck_later_file_without_ice(tmp_path):
    """A later file without ice (maxima 0, NaN, 0: no record with ice from
    the first record the run reads there to the end of the file) is accepted
    in a fraction run and in a percent run: no ice is 0 in both units, so the
    file says nothing about them (an ice-free year in a regional crop).  The
    first file without ice stays refused (the run cannot decide).  The same
    through ``decide_units`` on yearly FESOM2 files: 2005 fractions (0.9) or
    percentages (90), 2006 zero everywhere -> fraction and percent, decided
    in 2005.

    Mutant: a later file without ice refused -> red (``ValueError`` naming
    the 2006 file)."""
    from kelp.engine.primary_ice import decide_units, units_recheck
    from kelp.readers.fesom2 import Fesom2Reader
    labels = ["a_ice.fesom.2005.nc", "a_ice.fesom.2006.nc", "a_ice.fesom.2007.nc"]
    no_ice = _scan([0.0, float("nan"), 0.0])
    assert no_ice.kind == "none"
    frac, pct = _scan([0.0, 0.9]), _scan([0.0, 95.0])
    assert units_recheck([frac, no_ice], labels[:2]) == "fraction"
    assert units_recheck([pct, no_ice], labels[:2]) == "percent"
    assert units_recheck([frac, no_ice, _scan([0.7])], labels) == "fraction"
    with pytest.raises(ValueError, match="a_ice.fesom.2007.nc"):
        units_recheck([frac, no_ice, _scan([70.0])], labels)
    with pytest.raises(ValueError, match="a_ice.fesom.2005.nc"):
        units_recheck([no_ice, frac], labels[:2])

    mesh = _small_mesh()
    for name, ice, scale in (("frac", 0.9, 1.0), ("pct", 90.0, 0.01)):
        case = fesom2_ice_case(tmp_path / name, mesh, years={2005: 5, 2006: 5},
                               values={"a_ice": lambda k, a=ice: a if k < 5 else 0.0})
        ds = _open_fesom2(case.data_dir)
        try:
            got = decide_units(Fesom2Reader, ds, mesh, _config("fesom2", case.data_dir),
                               "a_ice", np.arange(2, 9), 1)
        finally:
            ds.close()
        assert got[0] == scale, name
        assert got[1].endswith(f"at record 2 of {case.data_dir / 'a_ice.fesom.2005.nc'})")


def test_units_declared_without_ice():
    """A first file without any ice takes the units the configuration declares, and every later
    file with ice is held to them; without a declaration it is refused as before, the message
    ending with the setting.  Values that decide win over the declaration.  A little ice alone
    (maxima up to 15) passes as declared percent, not as a fraction.  Mutants: the declaration
    taken before the values -> red (the second block); the later files not compared -> red."""
    from kelp.engine.primary_ice import declared_units, units_recheck
    assert [declared_units(u) for u in ("1", "fraction", "%", " Percent ", "", None, "m")] == [
        "fraction", "fraction", "percent", "percent", None, None, None]
    none, frac, pct, little = _scan([0.0, 0.0]), _scan([0.9]), _scan([90.0]), _scan([0.0, 6.0])
    labels = ["y0.nc", "y1.nc"]
    for kind, agrees, differs in (("fraction", frac, pct), ("percent", pct, frac)):
        assert units_recheck([none], labels[:1], declared=kind) == kind
        assert units_recheck([none, agrees], labels, declared=kind) == kind
        with pytest.raises(ValueError, match=f"y1.nc decides .*; the run is declared as {kind}"):
            units_recheck([none, differs], labels, declared=kind)
        assert units_recheck([differs], labels[:1], declared=kind) != kind
    assert units_recheck([little], labels[:1], declared="percent") == "percent"
    for scan, declared in ((little, "fraction"), (little, None), (none, None)):
        with pytest.raises(ValueError, match="cannot be decided from the values.*; valid: KEY$"):
            units_recheck([scan], labels[:1], declared=declared, key="KEY")


def test_units_recheck_messages_carry_the_record_time():
    """With the record stamps of each segment the messages name the record's
    time too (``record 1 (2006-01-02T23:15:00) of a_ice.fesom.2006.nc``): on
    a change of units and on a maximum above 101, in a later file and in the
    first.

    Mutant: the above-101 message without the time (``record <k> of
    <file>``) -> red."""
    from kelp.engine.primary_ice import units_recheck
    stamps = [("2005-01-01T23:15:00", "2005-01-02T23:15:00"),
              ("2006-01-01T23:15:00", "2006-01-02T23:15:00")]
    with pytest.raises(ValueError) as exc:
        units_recheck([_scan([0.0, 0.9]), _scan([0.0, 71.0])],
                      ["a_ice.fesom.2005.nc", "a_ice.fesom.2006.nc"], stamps=stamps)
    msg = str(exc.value)
    assert "record 1 (2006-01-02T23:15:00) of a_ice.fesom.2006.nc" in msg
    assert "record 1 (2005-01-02T23:15:00) of a_ice.fesom.2005.nc" in msg

    labels = ["a_ice.fesom.2005.nc", "a_ice.fesom.2006.nc"]
    with pytest.raises(ValueError) as exc:
        units_recheck([_scan([0.0, 0.9]), _scan([0.0, 250.0])], labels, stamps=stamps)
    assert "250.0 at record 1 (2006-01-02T23:15:00) of a_ice.fesom.2006.nc" in str(exc.value)
    with pytest.raises(ValueError) as exc:
        units_recheck([_scan([0.0, 250.0]), _scan([0.9])], labels, stamps=stamps)
    assert "250.0 at record 1 (2005-01-02T23:15:00) of a_ice.fesom.2005.nc" in str(exc.value)


# ---------------------------------------------------------------------------
# the units attribute
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("attr, kind, disagrees", [
    ("%", "fraction", True), ("percent", "fraction", True), ("Percentage", "fraction", True),
    ("pct", "fraction", True), ("%", "percent", False),
    ("1", "percent", True), ("fraction", "percent", True), ("Fraction", "percent", True),
    ("frac", "percent", True), ("0-1", "percent", True), ("dimensionless", "percent", True),
    ("Fraction", "fraction", False), ("1", "fraction", False),
    (None, "fraction", False), (None, "percent", False), ("", "percent", False),
    ("m", "fraction", False), ("m", "percent", False),
])
def test_units_attribute_tokens(attr, kind, disagrees):
    """The attribute's tokens (case and outer blanks ignored): ``%``,
    ``percent``, ``percentage``, ``pct`` say percent; ``1``, ``fraction``,
    ``frac``, ``0-1``, ``dimensionless`` say fraction; no attribute and other
    words disagree with nothing."""
    from kelp.engine.primary_ice import attribute_disagrees
    assert attribute_disagrees(attr if attr is None else f" {attr} ", kind) is disagrees


def _single_file(path, a_ice, *, units, n_nodes=25, zarr=False):
    """One FESOM2 file with ``uice`` 0.1, ``vice`` 0 and ``a_ice`` rows
    ``a_ice`` (one per daily record) whose variable attribute ``units`` is
    ``units`` (None: no attribute); a Zarr store at ``path`` with ``zarr``."""
    rows = np.asarray(a_ice, dtype=np.float32)
    n = rows.shape[0]
    rows = np.broadcast_to(rows.reshape(n, -1), (n, n_nodes)).astype(np.float32)
    attrs = {} if units is None else {"units": units}
    ds = xr.Dataset(
        {"uice": (("time", "nod2"), np.full((n, n_nodes), 0.1, dtype=np.float32)),
         "vice": (("time", "nod2"), np.zeros((n, n_nodes), dtype=np.float32)),
         "a_ice": (("time", "nod2"), rows, attrs)},
        coords={"time": ("time", daily_stamps(n),
                         {"units": "seconds since 2005-01-01 00:00:00",
                          "calendar": "standard"})})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if zarr:
        ds.to_zarr(path)
    else:
        ds.to_netcdf(path)
    return Path(path)


def test_units_attribute_warning(tmp_path):
    """A single FESOM2 file: fractions (record maxima 0, 1.0, 0.73) under
    ``units = "%"`` -> fraction (scale 1.0), decided at record 1 with maximum
    1.0, and a warning naming the attribute; percent (maxima 0, 95) under
    ``"%"`` -> percent (scale 0.01), no warning; percent under ``"1"`` ->
    percent with the warning; no attribute -> no warning.

    Mutant: the units taken from the attribute -> red (``"%"`` on fractions
    gives scale 0.01)."""
    from kelp.engine.primary_ice import decide_units, units_attribute
    from kelp.readers.fesom2 import Fesom2Reader
    mesh = _small_mesh()
    rows = {"frac_pct": ([0.0, 1.0, 0.73], "%", 1.0, True),
            "pct_pct": ([0.0, 95.0, 90.0], "%", 0.01, False),
            "pct_one": ([0.0, 95.0, 90.0], "1", 0.01, True),
            "frac_none": ([0.0, 1.0, 0.73], None, 1.0, False)}
    for name, (vals, units, scale, warns) in rows.items():
        p = _single_file(tmp_path / f"{name}.nc", vals, units=units)
        ds = _open_fesom2(p)
        try:
            got = decide_units(Fesom2Reader, ds, mesh, _config("fesom2", p), "a_ice",
                               np.arange(0, 3), 1)
            assert units_attribute(ds, "a_ice") == units
        finally:
            ds.close()
        assert got[0] == scale, name
        kind = "fraction" if scale == 1.0 else "percent"
        m = "1.0" if kind == "fraction" else "95.0"
        assert got[1] == f"{kind} (max {m} at record 1 of {p})", name
        if warns:
            assert got[2] is not None and repr(units) in got[2] and kind in got[2], name
        else:
            assert got[2] is None, name


_PAST_ROWS = {
    # name: (record maxima of the file, records the run reads, time_dir,
    #        scale, maximum, deciding record)
    "forward_ice_free_window": ([0.0, 0.0, 0.0, 0.0, 0.9, 0.0], range(0, 3), 1,
                                1.0, "0.9", 4),
    "forward_band_window": ([0.0, 3.0, 6.0, 0.0, 40.0, 0.0], range(0, 3), 1,
                            0.01, "40.0", 4),
    "backward_ice_free_window": ([0.9, 0.0, 0.0, 0.0, 0.0, 0.0], range(5, 2, -1), -1,
                                 1.0, "0.9", 0),
    "backward_band_window": ([40.0, 0.0, 0.0, 6.0, 3.0, 0.0], range(5, 2, -1), -1,
                             0.01, "40.0", 0),
}


@pytest.mark.parametrize("row", sorted(_PAST_ROWS))
def test_units_decided_past_the_run_last_record(tmp_path, row):
    """A single FESOM2 file of six daily records whose records the run reads
    (0-2 forward, 5-3 backward) are ice-free or only in the band (1.01, 15]:
    the scan goes on past the run's last record to the end of the file in
    the travel direction, so a later record decides (0.9 -> fraction, 40 ->
    percent at record 4 forward, at record 0 backward); record 3 in between
    holds no ice in the forward rows.

    Mutant: ``decide_units`` scanning only the records between the run's
    first and last record (the others read as no ice) -> red (the first
    file has no ice or is ambiguous: refused)."""
    from kelp.engine.primary_ice import decide_units
    from kelp.readers.fesom2 import Fesom2Reader
    vals, records, time_dir, scale, m, k = _PAST_ROWS[row]
    mesh = _small_mesh()
    p = _single_file(tmp_path / f"{row}.nc", vals, units=None)
    ds = _open_fesom2(p)
    try:
        got = decide_units(Fesom2Reader, ds, mesh, _config("fesom2", p), "a_ice",
                           np.asarray(list(records)), time_dir)
    finally:
        ds.close()
    kind = "fraction" if scale == 1.0 else "percent"
    assert got[:2] == (scale, f"{kind} (max {m} at record {k} of {p})")


def test_single_zarr_store_under_home(tmp_path, monkeypatch):
    """``data.ncinput`` naming a FESOM2 Zarr store without the ``.zarr``
    suffix through ``~`` (the home folder, here a folder under ``tmp_path``):
    the reader opens it (the path expanded before the engine is detected),
    and so do the units decision's sources: one segment labelled by the
    expanded path, decided fraction at record 1.

    Red on the source without the expansion on the single-file path:
    ``xr.open_dataset`` with the NetCDF engine on the store ("Unknown file
    format")."""
    from kelp.engine.primary_ice import conc_segments, decide_units
    from kelp.readers.fesom2 import Fesom2Reader
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    store = _single_file(home / "a_ice_store", [0.0, 0.9, 0.8], units=None, zarr=True)
    assert store.suffix == "" and store.is_dir()
    ncinput = str(Path("~") / "a_ice_store")
    mesh = _small_mesh()
    ds = _open_fesom2(ncinput)
    try:
        cfg = _config("fesom2", ncinput)
        (seg,) = conc_segments("fesom2", ds, cfg, "a_ice", np.arange(0, 3), 1)
        assert (seg.label, seg.start) == (str(store), 0)
        np.testing.assert_array_equal(seg.merged, np.arange(3))
        got = decide_units(Fesom2Reader, ds, mesh, cfg, "a_ice", np.arange(0, 3), 1)
    finally:
        ds.close()
    assert got[:2] == (1.0, f"fraction (max 0.9 at record 1 of {store})")


# ---------------------------------------------------------------------------
# segments and provenance
# ---------------------------------------------------------------------------

def _merged_labels(ds):
    """ISO text of the merged dataset's decoded stamps (the same decoding as
    the header pass)."""
    from kelp.engine.primary_ice import source_axis
    return source_axis([("merged", ds)]).labels


@pytest.mark.parametrize("epoch, calendar", [("file", "standard"), (2005, "standard"),
                                             ("file", "noleap"), (2005, "noleap")])
def test_fesom2_segments_by_file_order(tmp_path, epoch, calendar):
    """Yearly ``a_ice`` files of 365 daily records each, every file counting
    from its own 1 January (``seconds since 2005-01-01``, ``seconds since
    2006-01-01``) or both from 2005, in the standard and the noleap
    calendar: 2005 covers merged records 0-364, 2006 records 365-729, and the
    decoded stamps of each file equal the merged axis' stamps on that range.
    A run starting in record 300 of 2005 scans 2005 from record 300 forward
    and 2006 from its first record: records 0-299 of 2005 hold 250 (refused
    if read), records 300 on fractions, so the decision is fraction at
    record 300 of 2005.

    Mutant: the first segment scanned from its first record -> red (refused
    on 250)."""
    from kelp.engine.primary_ice import conc_segments, decide_units
    from kelp.readers.fesom2 import Fesom2Reader
    mesh = _small_mesh()
    case = fesom2_ice_case(tmp_path, mesh, years={2005: 365, 2006: 365},
                           values={"a_ice": lambda k: 250.0 if k < 300 else 0.9},
                           epoch=epoch)
    if calendar != "standard":     # rewrite the three families in that calendar
        for nm in ("uice", "vice", "a_ice"):
            for p in case.data_dir.glob(f"{nm}.fesom.*.nc"):
                p.unlink()
            write_fesom2_yearly(case.data_dir, nm, {2005: 365, 2006: 365},
                                (lambda k: 250.0 if k < 300 else 0.9) if nm == "a_ice"
                                else (0.1 if nm == "uice" else 0.0),
                                n_nodes=mesh.n_nodes, epoch=epoch, calendar=calendar)
    ds = _open_fesom2(case.data_dir)
    try:
        cfg = _config("fesom2", case.data_dir)
        indices = np.arange(300, 400)
        segs = conc_segments("fesom2", ds, cfg, "a_ice", indices, 1)
        files = [str(case.data_dir / f"a_ice.fesom.{y}.nc") for y in (2005, 2006)]
        assert [s.label for s in segs] == files
        np.testing.assert_array_equal(segs[0].merged, np.arange(0, 365))
        np.testing.assert_array_equal(segs[1].merged, np.arange(365, 730))
        assert (segs[0].start, segs[1].start) == (300, 0)
        merged = _merged_labels(ds)
        for s in segs:
            assert s.stamps == merged[s.merged[0]:s.merged[-1] + 1]
        assert segs[0].stamps[0] == "2005-01-01T23:15:00"
        assert segs[1].stamps[0] == "2006-01-01T23:15:00"
        scale, text, warn = decide_units(Fesom2Reader, ds, mesh, cfg, "a_ice", indices, 1)
    finally:
        ds.close()
    assert scale == 1.0 and warn is None
    assert text == f"fraction (max 0.9 at record 300 of {files[0]})"


def test_segments_by_order_single_and_healpix_layouts(tmp_path):
    """The other layouts a pure-ice run reads are one segment each, whose
    stamps equal the merged stamps over the whole axis: a single FESOM2 file
    (label: the file), a HEALPix main store holding the concentration
    (label: the main store) and a HEALPix scalar store joined by
    ``data.ncinput_scalars`` (label: that store)."""
    from kelp.engine.primary_ice import conc_segments
    from kelp.readers.healpix import HealpixReader
    p = _single_file(tmp_path / "single.nc", [0.0, 0.5, 0.9, 0.9], units=None)
    ds = _open_fesom2(p)
    try:
        (seg,) = conc_segments("fesom2", ds, _config("fesom2", p), "a_ice", np.arange(1, 3), 1)
        assert (seg.label, seg.start) == (str(p), 1)
        np.testing.assert_array_equal(seg.merged, np.arange(4))
        assert seg.stamps == _merged_labels(ds)
    finally:
        ds.close()

    st = healpix_ice_set(tmp_path / "hp", n_records=4)
    ds = HealpixReader.open_dataset(str(st.uice), v_path=str(st.vice), mode_cfg=_mode(),
                                    scalar_paths=[str(st.a_ice)], scalar_names=["a_ice"])
    try:
        (seg,) = conc_segments("healpix", ds, _config("healpix", st.uice), "a_ice",
                               np.arange(3, 0, -1), -1)
        assert (seg.label, seg.start) == (str(st.a_ice), 3)
        assert seg.stamps == _merged_labels(ds)
        assert seg.stamps[0] == "2005-01-01T23:15:00"
    finally:
        ds.close()

    main = write_healpix_store(tmp_path / "main" / "uice.nc",
                               {"uice": pixel_field({"ice": 0.05}),
                                "a_ice": pixel_field({"ocean": 0.0, "ice": 0.9})},
                               n_records=4)
    ds = HealpixReader.open_dataset(str(main), v_path=str(st.vice), mode_cfg=_mode())
    try:
        (seg,) = conc_segments("healpix", ds, _config("healpix", main), "a_ice",
                               np.arange(0, 2), 1)
        assert (seg.label, seg.start) == (str(main), 0)
        assert seg.stamps == _merged_labels(ds)
    finally:
        ds.close()


def test_units_backward_across_year_files(tmp_path):
    """A backward run starting at record 40 of 2006 (50 daily records per
    year): segment order 2006 (from record 40 back to 0), then 2005 (from its
    last record back to its first).  2006 holds fractions in records 0-39, no
    ice at record 40 and 250 after it (refused if read), so the backward scan
    of 2006 decides fraction at record 39; a 2005 file in percent is then
    refused,
    the message naming the 2005 file; a 2005 file of fractions is accepted.

    Mutant: segments in file order instead of the travel order -> red (the
    2005 file first); the 2006 scan run forward -> red (refused on 250)."""
    from kelp.engine.primary_ice import conc_segments, decide_units
    from kelp.readers.fesom2 import Fesom2Reader
    mesh = _small_mesh()
    years = {2005: 50, 2006: 50}
    for name, y2005 in (("pct", 90.0), ("frac", 0.8)):
        case = fesom2_ice_case(tmp_path / name, mesh, years=years,
                               values={"a_ice": lambda k, y=y2005: (
                                   y if k < 50 else 0.9 if k < 90 else 0.0 if k == 90
                                   else 250.0)})
        ds = _open_fesom2(case.data_dir)
        try:
            cfg = _config("fesom2", case.data_dir)
            indices = np.arange(90, 29, -1)
            segs = conc_segments("fesom2", ds, cfg, "a_ice", indices, -1)
            f05, f06 = (str(case.data_dir / f"a_ice.fesom.{y}.nc") for y in (2005, 2006))
            assert [s.label for s in segs] == [f06, f05]
            assert (segs[0].start, segs[1].start) == (40, 49)
            if name == "pct":
                with pytest.raises(ValueError) as exc:
                    decide_units(Fesom2Reader, ds, mesh, cfg, "a_ice", indices, -1)
                msg = str(exc.value)
                assert f05 in msg and "percent" in msg and "fraction" in msg
                assert "record 49 (2005-02-19T23:15:00)" in msg
            else:
                scale, text, _ = decide_units(Fesom2Reader, ds, mesh, cfg, "a_ice", indices, -1)
                assert scale == 1.0
                assert text == f"fraction (max 0.9 at record 39 of {f06})"
        finally:
            ds.close()


def test_segments_only_files_the_run_reaches(tmp_path):
    """Yearly files 2005-2007 of 10 records each; a run inside 2006 (merged
    records 12-15) has one segment, the 2006 file; 2005 and 2007 hold
    percentages and do not refuse the run, which decides fraction.

    Mutant: a segment for every file -> red (the percent files refused)."""
    from kelp.engine.primary_ice import conc_segments, decide_units
    from kelp.readers.fesom2 import Fesom2Reader
    mesh = _small_mesh()
    case = fesom2_ice_case(tmp_path, mesh, years={2005: 10, 2006: 10, 2007: 10},
                           values={"a_ice": lambda k: 0.9 if 10 <= k < 20 else 80.0})
    ds = _open_fesom2(case.data_dir)
    try:
        cfg = _config("fesom2", case.data_dir)
        for indices, d in ((np.arange(12, 16), 1), (np.arange(15, 11, -1), -1)):
            segs = conc_segments("fesom2", ds, cfg, "a_ice", indices, d)
            assert [s.label for s in segs] == [str(case.data_dir / "a_ice.fesom.2006.nc")]
            assert segs[0].start == (2 if d > 0 else 5)
            scale, _, _ = decide_units(Fesom2Reader, ds, mesh, cfg, "a_ice", indices, d)
            assert scale == 1.0
    finally:
        ds.close()


def _hp_mesh(st):
    from kelp.core.config import MeshConfig
    from kelp.readers.healpix import HealpixReader
    return HealpixReader.load_mesh(MeshConfig(type="healpix", meshpath=str(st.ocean),
                                              wet_mask_vars=["uo", "vo"]), mode_cfg=_mode())


def test_healpix_scalar_store_segment(tmp_path, fresh_warnings):
    """HEALPix (nside 16, 105 ocean nodes): ``a_ice`` from
    ``data.ncinput_scalars`` is one segment named by its path; ``a_ice`` in
    the main store decides from the main store; with the scalar store's first
    record all-NaN (open water in summer, no finite value in the whole store)
    and ice of 0.9 later, the decision is fraction at record 1 of the scalar
    store, not the joined-store refusal; a percent scalar store (90) is
    percent.

    Mutant: ``decide_units`` without the open-water keyword -> red
    (``ValueError`` from the joined-store check: "'a_ice' from ... has no
    finite value")."""
    from kelp.engine.primary_ice import decide_units
    from kelp.readers.healpix import HealpixReader
    nan = np.full(NPIX, np.nan)
    ice = pixel_field({"ocean": 0.0, "ice": 0.9})
    st = healpix_ice_set(tmp_path, n_records=4,
                         fields={"a_ice": lambda k: nan if k == 0 else ice})
    mesh = _hp_mesh(st)
    ds = HealpixReader.open_dataset(str(st.uice), v_path=str(st.vice), mode_cfg=_mode(),
                                    scalar_paths=[str(st.a_ice)], scalar_names=["a_ice"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scale, text, warn = decide_units(HealpixReader, ds, mesh,
                                             _config("healpix", st.uice), "a_ice",
                                             np.arange(0, 3), 1)
    finally:
        ds.close()
    assert scale == 1.0 and warn is None
    assert text == f"fraction (max 0.9 at record 1 of {st.a_ice})"

    pct = healpix_ice_set(tmp_path / "pct", n_records=3,
                          fields={"a_ice": pixel_field({"ocean": 0.0, "ice": 90.0})})
    ds = HealpixReader.open_dataset(str(pct.uice), v_path=str(pct.vice), mode_cfg=_mode(),
                                    scalar_paths=[str(pct.a_ice)], scalar_names=["a_ice"])
    try:
        scale, text, _ = decide_units(HealpixReader, ds, mesh, _config("healpix", pct.uice),
                                      "a_ice", np.arange(0, 2), 1)
    finally:
        ds.close()
    assert scale == 0.01 and text == f"percent (max 90.0 at record 0 of {pct.a_ice})"

    main = write_healpix_store(tmp_path / "main" / "uice.nc",
                               {"uice": pixel_field({"ice": 0.05}),
                                "a_ice": pixel_field({"ocean": 0.0, "ice": 0.7})},
                               n_records=4)
    ds = HealpixReader.open_dataset(str(main), v_path=str(st.vice), mode_cfg=_mode())
    try:
        scale, text, _ = decide_units(HealpixReader, ds, mesh, _config("healpix", main),
                                      "a_ice", np.arange(0, 2), 1)
    finally:
        ds.close()
    assert scale == 1.0 and text == f"fraction (max 0.7 at record 0 of {main})"


def test_conc_var_missing(tmp_path):
    """A concentration variable the dataset does not hold is refused, the
    message listing the variables present."""
    from kelp.engine.primary_ice import conc_segments
    p = _single_file(tmp_path / "single.nc", [0.9, 0.9], units=None)
    ds = _open_fesom2(p)
    try:
        with pytest.raises(ValueError) as exc:
            conc_segments("fesom2", ds, _config("fesom2", p), "siconc", np.arange(0, 2), 1)
    finally:
        ds.close()
    assert str(exc.value) == ("siconc is not in the dataset; variables present: "
                              "['a_ice', 'uice', 'vice']")
