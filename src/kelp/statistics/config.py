"""The ``statistics:`` section of a run configuration: strict parser and destinations.

Validation is strict, unlike the lenient ``core.config._build_section``: an
ignored statistics key yields a wrong number, not a crash.  Unknown keys,
types, names and references are refused with a ``ValueError`` whose text
starts with the dotted path of the key (``statistics.items[2].by``) and ends
with the valid list (``valid: ...``).

The module is import-light (no numba, no xarray, no tracking): ``kelp info``
imports it.  Nothing here opens a data file; paths are only resolved, like
the other config paths (``~`` expanded, relative to the config directory).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import numbers
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, NoReturn,
                    Optional, Sequence, Tuple, Union)

if TYPE_CHECKING:
    from ..api import PropertySpec

#: Version of the statistics store layout of a section without the sampled
#: keys (root attribute ``kelp_statistics_format``); :func:`store_format` gives
#: the version of a parsed section.
STATISTICS_FORMAT = 1

#: ``by:`` vocabulary per item type.
BY_KEYS: Dict[str, Tuple[str, ...]] = {
    "counts":            ("cell", "label", "depth", "window", "cohort", "age", "class", "group"),
    "failures":          ("cell", "label", "depth", "window", "cohort", "age", "class", "group"),
    "crossings":         ("line", "line_segment", "direction", "depth", "window", "cohort",
                          "age", "class", "group"),
    "horizon_crossings": ("label", "direction", "window", "cohort", "age", "class", "group"),
    "snapshots":         ("cell", "label", "depth", "window", "cohort", "class", "group"),
    "sums":              ("cell", "label", "depth", "window", "cohort", "age", "class", "group"),
    "field_events":      ("hold", "field", "level", "direction", "depth", "label", "window",
                          "cohort", "age", "class", "group"),
    "regions":           ("cohort", "window", "age", "class", "group"),
    "age_moments":       ("cohort", "class", "group", "field_index"),
    "budget":            ("window", "cohort", "class", "group"),
    "along_path":        (),
    "pair_separation":   ("cohort", "group"),
    "face_transports":   ("window", "cohort", "class", "group"),
    "field_excursions":  ("field", "level", "side", "release_side", "label", "depth", "window",
                          "cohort", "age", "class", "group"),
}

ITEM_TYPES: Tuple[str, ...] = tuple(BY_KEYS)
#: The face families of a ``face_transports`` item, in their stored order:
#: faces on lines of longitude (eastward crossings), on lines of latitude
#: (northward crossings) and on depth edges (downward crossings).
FACE_FAMILIES: Tuple[str, ...] = ("east", "north", "down")
COHORT_KEYS: Tuple[str, ...] = ("release_time", "release_depth", "release_label")
COUNT_STATUSES: Tuple[str, ...] = ("alive", "alive_and_beached")
#: The names a counts or snapshots status list may hold, in code order (1, 2, 5, 6, 7, 8).
STATUS_LIST_NAMES: Tuple[str, ...] = ("alive", "beached", "expired", "surfaced", "settled", "retired")
#: The item types that add a particle's weight when an interval closes: refused with
#: ``weighted: true`` next to a weight that changes during the run.
INTERVAL_ITEMS: Tuple[str, ...] = ("regions", "field_events", "field_excursions")
#: The item types that read the statuses 1-5 only and are refused next to module statuses.
UNHANDLED_MODULE_STATUS_ITEMS: Tuple[str, ...] = ("field_events", "field_excursions", "regions",
                                                  "age_moments", "along_path", "pair_separation")
#: The largest number of ages of one ``snapshots`` item (``ages_days``).
SNAPSHOT_MAX_AGES = 256
#: The largest number of ages of one ``age_moments`` item (``ages_days`` or ``age_bins``).
AGE_MOMENTS_MAX_AGES = 4096
WINDOW_EVERY: Tuple[str, ...] = ("1D", "1M")
#: The quantities every run can sample, besides the names of ``statistics.variables``.
BUILTIN_QUANTITIES: Tuple[str, ...] = ("u", "v", "w", "z", "age", "u_eddy", "v_eddy")
#: The displacement quantities of ``age_moments`` (not sampled quantities).
DISPLACEMENT_QUANTITIES: Tuple[str, ...] = ("dx", "dy")
#: The separation quantity of ``pair_separation`` (not a sampled quantity).
PAIR_QUANTITIES: Tuple[str, ...] = ("separation",)
#: The names ``log_properties`` takes besides the names of ``statistics.variables``.
PROPERTY_QUANTITIES: Tuple[str, ...] = ("u", "v", "w")
#: ``statistics.beyond_max``: what a finite sample beyond the bound of its quantity does.
BEYOND_MAX: Tuple[str, ...] = ("refuse", "count")
#: The largest number of quantities of one ``sums`` item.
SUMS_MAX_QUANTITIES = 16
#: The largest numbers of levels and of holds of one ``field_events`` item.
FIELD_EVENTS_MAX_LEVELS = 1024
FIELD_EVENTS_MAX_HOLDS = 16
#: ``hold`` and ``candidate`` of a ``field_events`` hold.
HOLD_RULES: Tuple[str, ...] = ("side", "offset", "home")
HOLD_CANDIDATES: Tuple[str, ...] = ("first", "any")
#: The formulas of ``statistics.derived`` and the largest number of its entries.
DERIVED_FORMULAS: Tuple[str, ...] = ("sigma2_teos10",)
DERIVED_MAX = 16
#: The largest numbers of offsets and of duration edges of one ``field_excursions`` item.
FIELD_EXCURSIONS_MAX_OFFSETS = 64
FIELD_EXCURSIONS_MAX_DURATION_EDGES = 257
#: Admissible number of hash classes (``statistics.classes.count``).
CLASSES_MIN = 2
CLASSES_MAX = 64
#: Built-in quantities accepted by ``along_path.extrema``.
ALONG_PATH_EXTREMA_BUILTINS: Tuple[str, ...] = ("z", "u", "v", "w")
#: Largest number of extrema and decay rates of one ``along_path`` item.
ALONG_PATH_MAX_EXTREMA = 16
ALONG_PATH_MAX_DECAYS = 16
#: Admissible cluster size limit (``statistics.pairs.max_cluster``).
PAIRS_MIN_CLUSTER = 2
PAIRS_MAX_CLUSTER = 8
#: Admissible counts for ``pair_separation`` scales and histogram edges.
PAIR_SEPARATION_MIN_SCALES = 2
PAIR_SEPARATION_MAX_SCALES = 64
PAIR_SEPARATION_MIN_EDGES = 2
PAIR_SEPARATION_MAX_EDGES = 4097

_TOP_KEYS = ("output_path", "max_memory_gb", "job", "trajectories", "grids", "labels",
             "depth_bins", "age_bins", "headroom", "windows", "cohorts", "weights", "items",
             "variables", "quantities", "beyond_max", "fields", "references", "groups",
             "classes", "end_record", "seed_grid", "pairs", "derived")

_COMMON_ITEM_KEYS = ("name", "type", "by")
_ITEM_KEYS: Dict[str, Tuple[str, ...]] = {
    "counts": _COMMON_ITEM_KEYS + ("grid", "labels", "depth_bins", "window", "age_bins",
                                   "status", "every_steps", "every_steps_origin",
                                   "min_follow_up_days", "weighted"),
    "failures": _COMMON_ITEM_KEYS + ("grid", "labels", "depth_bins", "window", "age_bins",
                                     "weighted"),
    "crossings": _COMMON_ITEM_KEYS + ("depth_bins", "window", "age_bins", "lines",
                                      "max_piece_km", "per_particle", "log", "weighted",
                                      "log_properties", "first_of_set"),
    "horizon_crossings": _COMMON_ITEM_KEYS + ("window", "age_bins", "depth", "area",
                                              "weighted", "log", "log_properties"),
    "snapshots": _COMMON_ITEM_KEYS + ("grid", "labels", "depth_bins", "window", "status",
                                      "ages_days", "per_particle", "weighted"),
    "sums": _COMMON_ITEM_KEYS + ("grid", "labels", "depth_bins", "window", "age_bins",
                                 "every_steps", "every_steps_origin", "min_follow_up_days",
                                 "quantities", "products", "reference", "weighted"),
    "field_events": _COMMON_ITEM_KEYS + ("field", "levels", "holds", "depth_bins", "labels",
                                         "window", "age_bins", "log", "log_properties",
                                         "pending_capacity", "stream", "weighted",
                                         "label_per_entry", "log_instants", "change_sums"),
    "regions": _COMMON_ITEM_KEYS + ("labels", "source_labels", "window", "age_bins",
                                    "duration_bins", "first_entries", "first_entry_ages_days",
                                    "per_particle", "log", "log_properties", "weighted"),
    "age_moments": _COMMON_ITEM_KEYS + ("ages_days", "age_bins", "displacement", "across",
                                        "along", "velocity", "reference", "davis", "weighted"),
    "budget": ("name", "type", "by", "window", "every_steps", "every_steps_origin", "weighted"),
    "along_path": ("name", "type", "path_length", "extrema", "exposure", "surface_contact"),
    "pair_separation": _COMMON_ITEM_KEYS + ("ages_days", "separation_bins_km", "moments",
                                            "scales_km", "tau_bins_days", "log"),
    "face_transports": _COMMON_ITEM_KEYS + ("grid", "vertical", "faces", "window", "weighted"),
    "field_excursions": _COMMON_ITEM_KEYS + ("field", "levels", "offsets", "duration_edges_days",
                                             "labels", "label_per_entry", "depth_bins",
                                             "window", "age_bins", "weighted"),
}

_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_NAME_VALID = "a name of letters, digits and single underscores that starts with a letter"
_ISO_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?\Z")
_ISO_VALID = "an ISO date YYYY-MM-DD or YYYY-MM-DDTHH:MM[:SS], without a time zone"
_BOX_VALID = ("[lon0, lon1, lat0, lat1] in degrees with lon0 < lon1 <= lon0 + 360 "
              "and -90 <= lat0 < lat1 <= 90")
_EDGES_VALID = "a list of at least two finite numbers, strictly increasing"
_ZARR_VALID = "a path ending in .zarr"


# ---------------------------------------------------------------------------
# The parsed section
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GridSpec:
    """A named grid: ``kind`` ``"healpix"`` (``nside``, optional ``box``) or
    ``"lonlat"`` (``lon`` / ``lat`` = ``(start, stop, step)`` cell edges, or ``file``)."""
    name: str
    kind: str
    nside: Optional[int] = None
    box: Optional[Tuple[float, float, float, float]] = None   # (lon0, lon1, lat0, lat1)
    lon: Optional[Tuple[float, float, float]] = None          # (start, stop, step)
    lat: Optional[Tuple[float, float, float]] = None
    file: Optional[str] = None


@dataclass(frozen=True)
class BandLabelSpec:
    """A signed field band, optionally keyed by a gridded segment per entry."""
    field: str
    band_km: float
    combine: str
    entry_labels: Optional[str] = None


@dataclass(frozen=True)
class LabelsSpec:
    """Integer labels bound to a named grid: from a ``file`` (``var``), from
    ``boxes`` (ordered ``(name, (lon0, lon1, lat0, lat1))``; the first listed box
    wins), from ``polygons`` (a GeoJSON path), or from a field band."""
    name: str
    grid: str
    file: Optional[str] = None
    var: Optional[str] = None
    boxes: Optional[Tuple[Tuple[str, Tuple[float, float, float, float]], ...]] = None
    polygons: Optional[str] = None
    derived: Optional[BandLabelSpec] = None


@dataclass(frozen=True)
class WindowSpec:
    """A time window family: ``every`` ``"1D"`` / ``"1M"`` (calendar), or
    ``every_days`` from ``origin`` (normalised ISO date; ``None`` = the run's
    first step start)."""
    name: str
    every: Optional[str] = None
    every_days: Optional[float] = None
    origin: Optional[str] = None


@dataclass(frozen=True)
class AgeBinsSpec:
    """Age bins of ``every_days`` up to ``max_days`` (a whole multiple, see
    :func:`whole_ratio`)."""
    name: str
    every_days: float
    max_days: float


@dataclass(frozen=True)
class ReleaseTimeSpec:
    """``cohorts.release_time``: bins of ``bins_days`` from ``origin`` (ISO, optional)."""
    bins_days: float
    origin: Optional[str] = None


@dataclass(frozen=True)
class ReleaseDepthSpec:
    """``cohorts.release_depth``: bin edges in metres, positive down."""
    edges_m: Tuple[float, ...]


@dataclass(frozen=True)
class ReleaseLabelSpec:
    """``cohorts.release_label``: the label of the release position on ``labels``
    (``layer`` required when the labels have more than one layer)."""
    labels: str
    layer: Optional[int] = None


@dataclass(frozen=True)
class CohortSpec:
    """``statistics.cohorts``: ``by`` in the listed order and the optional
    definitions of its keys (``None`` = the plain key: the release step, each
    distinct release depth)."""
    by: Tuple[str, ...]
    release_time: Optional[ReleaseTimeSpec] = None
    release_depth: Optional[ReleaseDepthSpec] = None
    release_label: Optional[ReleaseLabelSpec] = None


@dataclass(frozen=True)
class WeightsSpec:
    """``statistics.weights``: particle weights from the fifth seed column, summed
    in fixed point as the integers ``rint(w / quantum)``; ``units`` names the
    unit of the weights (text, optional).  With ``property`` the weight is the
    value of that particle property at every step end (a dynamic weight) and
    ``max`` the largest ``|value|`` it may take."""
    quantum: float
    units: Optional[str] = None
    property: Optional[str] = None
    max: Optional[float] = None


@dataclass(frozen=True)
class QuantitySpec:
    """One entry of ``statistics.quantities``: the fixed-point rule a section
    sets for a quantity (``None``: the quantity's default stays)."""
    quantum: Optional[float] = None
    max: Optional[float] = None


@dataclass(frozen=True)
class FieldSpec:
    """``statistics.fields.<name>``: a static field on a grid of the section,
    the variable ``var`` of ``file``."""
    name: str
    grid: str
    file: str
    var: str


@dataclass(frozen=True)
class ReferenceSpec:
    """``statistics.references.<name>``: a mean velocity on a grid of the
    section (in 3-D on the layers of ``depth_bins``), the components ``u``
    (east) and ``v`` (north) of ``file``."""
    name: str
    grid: str
    depth_bins: Optional[str]
    file: str
    u: str
    v: str


@dataclass(frozen=True)
class GroupsSpec:
    """``statistics.groups``: per-particle group assignments read from
    ``var`` of ``file``."""
    file: str
    var: str


@dataclass(frozen=True)
class ClassesSpec:
    """``statistics.classes``: hash-assigned particle classes
    (``2 <= count <= 64``, ``seed >= 0``)."""
    count: int
    seed: int


@dataclass(frozen=True)
class PairsSpec:
    """``statistics.pairs``: particle clusters from the sixth seed column
    (``2 <= max_cluster <= 8``, default 2)."""
    max_cluster: int = 2


@dataclass(frozen=True)
class ItemSpec:
    """One statistics item.  ``grid`` ... ``age_bins`` name definitions of the
    section; ``options`` holds the type's own keys with their defaults filled in."""
    name: str
    type: str
    by: Tuple[str, ...] = ()
    grid: Optional[str] = None
    labels: Optional[str] = None
    depth_bins: Optional[str] = None
    window: Optional[str] = None
    age_bins: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrajectorySelection:
    """Which trajectories the run writes: ``all``, ``none``, ``every_nth``
    (``n``) or ``sample`` (``p``, optional ``seed``)."""
    kind: str = "all"
    n: Optional[int] = None
    p: Optional[float] = None
    seed: Optional[int] = None

    @property
    def thinned(self) -> bool:
        """True when the run writes a thinned trajectory file (``every_nth``
        or ``sample``)."""
        return self.kind in ("every_nth", "sample")


@dataclass(frozen=True)
class StatisticsConfig:
    """The parsed ``statistics:`` section (see :func:`parse_statistics`)."""
    output_path: Optional[str] = None
    max_memory_gb: float = 8.0
    job: int = 0
    trajectories: TrajectorySelection = field(default_factory=TrajectorySelection)
    grids: Dict[str, GridSpec] = field(default_factory=dict)
    labels: Dict[str, LabelsSpec] = field(default_factory=dict)
    depth_bins: Dict[str, Tuple[float, ...]] = field(default_factory=dict)
    age_bins: Dict[str, AgeBinsSpec] = field(default_factory=dict)
    headroom: Optional[Dict[str, int]] = None          # {"particles": P, "steps": S}
    windows: Dict[str, WindowSpec] = field(default_factory=dict)
    cohorts: Optional[CohortSpec] = None
    items: Tuple[ItemSpec, ...] = ()
    weights: Optional[WeightsSpec] = None
    # the sampled and grouping keys; each default means "not set"
    variables: Tuple[str, ...] = ()
    quantities: Dict[str, QuantitySpec] = field(default_factory=dict)
    beyond_max: Optional[str] = None
    fields: Dict[str, FieldSpec] = field(default_factory=dict)
    references: Dict[str, ReferenceSpec] = field(default_factory=dict)
    groups: Optional[GroupsSpec] = None
    classes: Optional[ClassesSpec] = None
    end_record: Optional[bool] = None
    seed_grid: Optional[Tuple[int, ...]] = None
    pairs: Optional[PairsSpec] = None
    #: ``statistics.derived``: name -> ``{"formula", "theta", "salinity"}``.
    derived: Dict[str, Dict[str, str]] = field(default_factory=dict)

    def _canonical(self) -> Dict[str, Any]:
        trajectories: Any = self.trajectories.kind
        if self.trajectories.kind == "every_nth":
            trajectories = {"every_nth": self.trajectories.n}
        elif self.trajectories.kind == "sample":
            trajectories = {"sample": self.trajectories.p, "seed": self.trajectories.seed}
        cohorts = None
        if self.cohorts is not None:
            c = self.cohorts
            cohorts = {
                "by": list(c.by),
                "release_time": None if c.release_time is None else {
                    "bins_days": c.release_time.bins_days, "origin": c.release_time.origin},
                "release_depth": None if c.release_depth is None else {
                    "edges_m": list(c.release_depth.edges_m)},
                "release_label": None if c.release_label is None else {
                    "labels": c.release_label.labels, "layer": c.release_label.layer},
            }
        out = {
            "output_path": self.output_path,
            "max_memory_gb": self.max_memory_gb,
            "job": self.job,
            "trajectories": trajectories,
            "grids": {n: _grid_canonical(g) for n, g in sorted(self.grids.items())},
            "labels": {n: _labels_canonical(s) for n, s in sorted(self.labels.items())},
            "depth_bins": {n: list(e) for n, e in sorted(self.depth_bins.items())},
            "age_bins": {n: {"every_days": a.every_days, "max_days": a.max_days}
                         for n, a in sorted(self.age_bins.items())},
            "headroom": None if self.headroom is None else dict(self.headroom),
            "windows": {n: {"every": w.every, "every_days": w.every_days, "origin": w.origin}
                        for n, w in sorted(self.windows.items())},
            "cohorts": cohorts,
            "weights": None if self.weights is None else {
                "quantum": self.weights.quantum, "units": self.weights.units,
                # a dynamic weight only, so the text of a static one stays what it was
                **({} if self.weights.property is None else
                   {"property": self.weights.property, "max": self.weights.max})},
            "items": [_item_canonical(it) for it in self.items],
        }
        # the sampled keys enter the text only when set, so the text of a section
        # without them stays what it was
        if self.variables:
            out["variables"] = list(self.variables)
        if self.quantities:
            out["quantities"] = {n: {"quantum": q.quantum, "max": q.max}
                                 for n, q in sorted(self.quantities.items())}
        if self.beyond_max is not None:
            out["beyond_max"] = self.beyond_max
        if self.fields:
            out["fields"] = {n: {"grid": f.grid, "file": f.file, "var": f.var}
                             for n, f in sorted(self.fields.items())}
        if self.references:
            out["references"] = {n: {"grid": r.grid, "depth_bins": r.depth_bins,
                                     "file": r.file, "u": r.u, "v": r.v}
                                 for n, r in sorted(self.references.items())}
        if self.groups is not None:
            out["groups"] = {"file": self.groups.file, "var": self.groups.var}
        if self.classes is not None:
            out["classes"] = {"count": self.classes.count, "seed": self.classes.seed}
        if self.end_record is not None:
            out["end_record"] = self.end_record
        if self.seed_grid is not None:
            out["seed_grid"] = {"shape": list(self.seed_grid)}
        if self.pairs is not None:
            out["pairs"] = {"max_cluster": self.pairs.max_cluster}
        if self.derived:
            out["derived"] = {n: dict(sorted(d.items())) for n, d in sorted(self.derived.items())}
        return out

    @property
    def text(self) -> str:
        """Canonical JSON of the whole parsed section.

        Mapping keys whose order carries no meaning are sorted (the keys inside
        every definition and item, the names of ``grids``, ``labels``,
        ``depth_bins``, ``age_bins``, ``windows``, ``quantities``, ``fields``,
        ``references``, ``derived``); every order-sensitive definition stays an
        ordered list: ``boxes`` as ``[name, [lon0, lon1, lat0, lat1]]`` pairs
        in the listed order (the first box wins), inline lines, the cohort
        ``by``, the items, ``variables`` and every other list.  ``variables``,
        ``quantities``, ``beyond_max``, ``fields``, ``references``,
        ``groups``, ``classes``, ``end_record``, ``seed_grid``, ``pairs`` and
        ``derived`` are in the text only when the section sets them, and an
        item's options hold ``log_properties`` (and the ``log`` of a
        ``horizon_crossings`` item, or ``per_particle`` of a ``snapshots``
        item) only when the item sets the key, and the ``log_instants`` and
        ``change_sums`` of a ``field_events`` item only when they are set
        (``false`` is the default and leaves them out).
        """
        return json.dumps(self._canonical(), sort_keys=True, separators=(",", ":"),
                          allow_nan=False)

    def compat_dict(self, ts_convention: str = "eos80") -> Dict[str, Any]:
        """The canonical section minus ``output_path``, ``max_memory_gb``,
        ``trajectories`` and ``job`` (the job key is compared on its own) and
        minus the ``pending_capacity`` of every item (a memory key: a resume
        may raise it).

        With ``ts_convention == "teos10"`` (``data.ts_convention``) every
        entry of ``derived`` gains ``"ts_convention": "teos10"``: the key
        changes only the numbers of the derived scalars, so a section
        without ``derived`` and the default ``eos80`` leave the dict as it
        was before the key existed."""
        out = json.loads(self.text)
        for key in ("output_path", "max_memory_gb", "trajectories", "job"):
            out.pop(key, None)
        for item in out.get("items", []):
            item.get("options", {}).pop("pending_capacity", None)
        if ts_convention == "teos10":
            for entry in out.get("derived", {}).values():
                entry["ts_convention"] = "teos10"
        return out


@dataclass(frozen=True)
class Destinations:
    """The files of one realization: the trajectory file (``None`` when none is
    written), the statistics store and the standalone statistics restart file
    (``None`` without checkpoints)."""
    trajectory: Optional[str]
    store: str
    restart: Optional[str]


def _grid_canonical(g: GridSpec) -> Dict[str, Any]:
    return {"kind": g.kind, "nside": g.nside,
            "box": None if g.box is None else list(g.box),
            "lon": None if g.lon is None else list(g.lon),
            "lat": None if g.lat is None else list(g.lat),
            "file": g.file}


def _labels_canonical(s: LabelsSpec) -> Dict[str, Any]:
    if s.derived is not None:
        return {"grid": s.grid, "derived": band_label_definition(s.derived)}
    return {"grid": s.grid, "file": s.file, "var": s.var,
            "boxes": None if s.boxes is None else [[n, list(b)] for n, b in s.boxes],
            "polygons": s.polygons}


def band_label_definition(spec: BandLabelSpec) -> Dict[str, Any]:
    """The canonical definition stored in statistics metadata."""
    return {"field": spec.field, "band_km": spec.band_km, "combine": spec.combine,
            "entry_labels": spec.entry_labels}


def derived_line(name: str, theta: str, salinity: str, theta_units: Optional[str],
                 ts_convention: str) -> str:
    """The line naming a derived scalar of ``statistics.derived`` (the run's
    summary and ``kelp info``, which indent it by four spaces): the formula,
    its two inputs (theta with its ``units`` when known) and what they are
    under ``data.ts_convention``.

    Parameters
    ----------
    name, theta, salinity : str
        The derived name and its two input variables.
    theta_units : str or None
        The ``units`` attribute of theta (None: not known).
    ts_convention : str
        ``"eos80"`` or ``"teos10"``.
    """
    t = f"{theta} [{theta_units}]" if theta_units is not None else theta
    if ts_convention == "teos10":
        return (f"derived: {name} = TEOS-10 sigma2 (75-term polynomial, 2000 dbar) of {t} "
                f"and {salinity}, kg m-3; inputs: Conservative Temperature and Absolute "
                "Salinity (data.ts_convention: teos10)")
    return (f"derived: {name} = TEOS-10 sigma2 (75-term polynomial, 2000 dbar, Reference "
            f"Salinity) of {t} and {salinity}, kg m-3; inputs: potential temperature and "
            "practical salinity (data.ts_convention: eos80)")


def derived_label_lines(stats: StatisticsConfig) -> List[str]:
    """Descriptions of the field bands used as labels."""
    lines = []
    for name, spec in stats.labels.items():
        band = spec.derived
        if band is not None:
            source = (f", entry labels {band.entry_labels}" if band.entry_labels is not None
                      else "")
            lines.append(f"labels.{name}: derived from field {band.field}, "
                         f"band {band.band_km:g} km, combine {band.combine}{source}")
    return lines


def _item_canonical(it: ItemSpec) -> Dict[str, Any]:
    return {"name": it.name, "type": it.type, "by": list(it.by), "grid": it.grid,
            "labels": it.labels, "depth_bins": it.depth_bins, "window": it.window,
            "age_bins": it.age_bins, "options": it.options}


# ---------------------------------------------------------------------------
# Small validators (each failure: "<dotted path>: <problem>; valid: <list>")
# ---------------------------------------------------------------------------

def _fail(path: str, problem: str, valid: str) -> NoReturn:
    raise ValueError(f"{path}: {problem}; valid: {valid}")


#: Relative tolerance of a ratio of two configured numbers that must be whole.
WHOLE_RATIO_RTOL = 1e-9


def whole_ratio(numerator: float, denominator: float) -> Optional[int]:
    """The whole number ``numerator / denominator`` is, or None.

    The ratio counts as the nearest whole number ``n`` when it lies within
    :data:`WHOLE_RATIO_RTOL` (relative) of it, so a decimal width such as
    ``0.3 / 0.1`` (``2.9999999999999996`` in binary) gives 3.

    Returns
    -------
    int or None
        ``n``; None when the ratio is not finite or off every whole number.
    """
    try:
        r = float(numerator) / float(denominator)
    except ZeroDivisionError:
        return None
    if not math.isfinite(r):
        return None
    n = round(r)
    return int(n) if abs(r - n) <= WHOLE_RATIO_RTOL * abs(r) else None


def _known(names: Iterable[Any], allowed: Sequence[str], path_of: Callable[[Any], str],
           what: str, context: str = "") -> List[str]:
    """Return ``names``; refuse an unknown name, naming the valid list."""
    valid = ", ".join(allowed)
    out = []
    for name in names:
        if not isinstance(name, str) or name not in allowed:
            _fail(path_of(name), f"unknown {what} {name!r}{context}", valid)
        out.append(name)
    return out


def _check_keys(raw: Mapping[Any, Any], path: str, allowed: Sequence[str]) -> None:
    _known(raw.keys(), allowed, lambda k: f"{path}.{k}", "key")


def _mapping(v: Any, path: str, valid: str) -> Dict[Any, Any]:
    if not isinstance(v, dict):
        _fail(path, f"got {v!r} ({type(v).__name__})", valid)
    return v


def _seq(v: Any, path: str, valid: str) -> List[Any]:
    if not isinstance(v, (list, tuple)):
        _fail(path, f"got {v!r} ({type(v).__name__})", valid)
    return list(v)


def _is_number(v: Any) -> bool:
    return (isinstance(v, numbers.Real) and not isinstance(v, bool)
            and math.isfinite(float(v)))


def _positive(v: Any, path: str) -> float:
    if not _is_number(v) or float(v) <= 0.0:
        _fail(path, f"got {v!r} ({type(v).__name__})", "a finite number > 0")
    return float(v)


def _nonnegative(v: Any, path: str) -> float:
    if not _is_number(v) or float(v) < 0.0:
        _fail(path, f"got {v!r} ({type(v).__name__})", "a finite number >= 0")
    return float(v)


def _int(v: Any, path: str, minimum: int) -> int:
    if not isinstance(v, numbers.Integral) or isinstance(v, bool) or int(v) < minimum:
        _fail(path, f"got {v!r} ({type(v).__name__})", f"an integer >= {minimum}")
    return int(v)


def _bool(v: Any, path: str) -> bool:
    if not isinstance(v, bool):
        _fail(path, f"got {v!r} ({type(v).__name__})", "true, false")
    return v


def _text(v: Any, path: str, valid: str) -> str:
    if not isinstance(v, str) or not v:
        _fail(path, f"got {v!r} ({type(v).__name__})", valid)
    return v


def _name(v: Any, path: str) -> str:
    if not isinstance(v, str) or not _NAME_RE.match(v) or "__" in v:
        _fail(path, f"got {v!r}", _NAME_VALID)
    return v


def _ref(v: Any, path: str, what: str, defined: Mapping[str, Any], section: str) -> str:
    """A reference to a named definition of the section."""
    valid = ", ".join(sorted(defined)) or f"(none defined under {section})"
    if not isinstance(v, str) or v not in defined:
        _fail(path, f"unknown {what} {v!r}", valid)
    return v


def _iso(v: Any, path: str) -> str:
    """An ISO date, normalised to ``YYYY-MM-DDTHH:MM:SS`` (its calendar is checked
    against the run's time axis when the run starts)."""
    if isinstance(v, _dt.datetime):        # YAML reads an unquoted timestamp
        if v.tzinfo is not None or v.microsecond:
            _fail(path, f"got {v!r}", _ISO_VALID)
        parts = (v.year, v.month, v.day, v.hour, v.minute, v.second)
    elif isinstance(v, _dt.date):          # ... and an unquoted date
        parts = (v.year, v.month, v.day, 0, 0, 0)
    elif isinstance(v, str) and _ISO_RE.match(v.strip()):
        g = _ISO_RE.match(v.strip()).groups()
        parts = tuple(int(x) if x is not None else 0 for x in g)
    else:
        _fail(path, f"got {v!r}", _ISO_VALID)
    y, mo, d, h, mi, s = parts
    if not (1 <= mo <= 12 and 1 <= d <= 31 and h <= 23 and mi <= 59 and s <= 59):
        _fail(path, f"got {v!r}", _ISO_VALID)
    return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}"


def _box(v: Any, path: str) -> Tuple[float, float, float, float]:
    if (not isinstance(v, (list, tuple)) or len(v) != 4
            or not all(_is_number(x) for x in v)):
        _fail(path, f"got {v!r}", _BOX_VALID)
    lon0, lon1, lat0, lat1 = (float(x) for x in v)
    if not (lon0 < lon1 <= lon0 + 360.0 and -90.0 <= lat0 < lat1 <= 90.0):
        _fail(path, f"got {v!r}", _BOX_VALID)
    return (lon0, lon1, lat0, lat1)


def _boxes(v: Any, path: str) -> Tuple[Tuple[str, Tuple[float, float, float, float]], ...]:
    raw = _mapping(v, path, "a mapping of names to [lon0, lon1, lat0, lat1]")
    if not raw:
        _fail(path, "no box given", "a mapping of names to [lon0, lon1, lat0, lat1]")
    out = []
    for name, box in raw.items():        # the listed order: the first box wins
        name = _text(name, f"{path}.{name}", "a box name (non-empty text)")
        out.append((name, _box(box, f"{path}.{name}")))
    return tuple(out)


def _triple(v: Any, path: str, axis: str) -> Tuple[float, float, float]:
    if axis == "lon":
        valid = "[start, stop, step] in degrees with step > 0 and start < stop <= start + 360"
    else:
        valid = "[start, stop, step] in degrees with step > 0 and -90 <= start < stop <= 90"
    if (not isinstance(v, (list, tuple)) or len(v) != 3
            or not all(_is_number(x) for x in v)):
        _fail(path, f"got {v!r}", valid)
    start, stop, step = (float(x) for x in v)
    ok = step > 0.0 and start < stop
    ok = ok and (stop <= start + 360.0 if axis == "lon" else (-90.0 <= start and stop <= 90.0))
    if not ok:
        _fail(path, f"got {v!r}", valid)
    return (start, stop, step)


def _edges(v: Any, path: str) -> Tuple[float, ...]:
    if (not isinstance(v, (list, tuple)) or len(v) < 2
            or not all(_is_number(x) for x in v)):
        _fail(path, f"got {v!r}", _EDGES_VALID)
    edges = tuple(float(x) for x in v)
    if any(b <= a for a, b in zip(edges, edges[1:])):
        _fail(path, f"edges not strictly increasing: {list(v)!r}", _EDGES_VALID)
    return edges


def _resolve_path(p: str, config_dir: Path) -> str:
    """As ``core.config._resolve_paths``: ``~`` expanded, relative to ``config_dir``."""
    expanded = Path(p).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str((config_dir / expanded).resolve())


def _path(v: Any, path: str, config_dir: Path) -> str:
    return _resolve_path(_text(v, path, "a file path"), config_dir)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _parse_trajectories(v: Any) -> TrajectorySelection:
    path = "statistics.trajectories"
    valid = "all, none, {every_nth: N} with N >= 1, {sample: p, seed: s} with 0 < sample <= 1"
    if isinstance(v, str) and v in ("all", "none"):
        return TrajectorySelection(v, None)
    if isinstance(v, dict):
        _check_keys(v, path, ("every_nth", "sample", "seed"))
        has_nth = "every_nth" in v
        has_sample = "sample" in v or "seed" in v
        if has_nth and has_sample:
            _fail(path, "trajectories takes one of every_nth and sample", valid)
        if has_nth:
            return TrajectorySelection("every_nth", _int(v["every_nth"], f"{path}.every_nth", 1))
        if "sample" in v:
            sample = v["sample"]
            if not _is_number(sample) or not 0.0 < float(sample) <= 1.0:
                _fail(f"{path}.sample", f"got {sample!r}", "a number with 0 < sample <= 1")
            p = float(sample)
            if p < 1.0 and "seed" not in v:
                _fail(f"{path}.seed", "missing: sample below 1 needs seed (the sample is a "
                                      "hash of the particle and the seed)", "an integer >= 0")
            seed = _int(v["seed"], f"{path}.seed", 0) if "seed" in v else None
            return TrajectorySelection("sample", None, p, seed)
        if "seed" in v:
            _fail(f"{path}.sample", "missing (seed goes with sample)",
                  "a number with 0 < sample <= 1")
        _fail(path, "empty mapping; trajectories takes one of every_nth and sample", valid)
    _fail(path, f"got {v!r}", valid)


def _parse_classes(v: Any) -> ClassesSpec:
    """``statistics.classes``: ``{count: K, seed: s}`` with ``2 <= K <= 64``
    and ``seed >= 0``."""
    path = "statistics.classes"
    valid = f"{{count: K, seed: s}} with {CLASSES_MIN} <= K <= {CLASSES_MAX} and seed >= 0"
    raw = _mapping(v, path, valid)
    _check_keys(raw, path, ("count", "seed"))
    cvalid = f"an integer from {CLASSES_MIN} to {CLASSES_MAX}"
    if "count" not in raw:
        _fail(f"{path}.count", "missing", cvalid)
    count = raw["count"]
    if (not isinstance(count, numbers.Integral) or isinstance(count, bool)
            or not CLASSES_MIN <= int(count) <= CLASSES_MAX):
        _fail(f"{path}.count", f"got {count!r} ({type(count).__name__})", cvalid)
    if "seed" not in raw:
        _fail(f"{path}.seed", "missing", "an integer >= 0")
    seed = _int(raw["seed"], f"{path}.seed", 0)
    return ClassesSpec(int(count), seed)


def _parse_pairs(v: Any) -> PairsSpec:
    """``statistics.pairs``: ``{max_cluster: m}`` with ``2 <= m <= 8``
    (default 2)."""
    path = "statistics.pairs"
    valid = (f"a mapping {{max_cluster: m}} with m an integer from "
             f"{PAIRS_MIN_CLUSTER} to {PAIRS_MAX_CLUSTER} (default {PAIRS_MIN_CLUSTER})")
    raw = _mapping(v, path, valid)
    _check_keys(raw, path, ("max_cluster",))
    if "max_cluster" not in raw:
        return PairsSpec(max_cluster=PAIRS_MIN_CLUSTER)
    m = raw["max_cluster"]
    mvalid = f"an integer from {PAIRS_MIN_CLUSTER} to {PAIRS_MAX_CLUSTER}"
    if (not isinstance(m, numbers.Integral) or isinstance(m, bool)
            or not PAIRS_MIN_CLUSTER <= int(m) <= PAIRS_MAX_CLUSTER):
        _fail(f"{path}.max_cluster", f"got {m!r} ({type(m).__name__})", mvalid)
    return PairsSpec(max_cluster=int(m))


def _parse_seed_grid(v: Any) -> Tuple[int, ...]:
    """``statistics.seed_grid``: ``{shape: [rows, columns]}`` or
    ``{shape: [levels, rows, columns]}`` with ``rows, columns >= 2`` and
    ``levels >= 1``."""
    path = "statistics.seed_grid"
    valid = "{shape: [rows, columns]} or {shape: [levels, rows, columns]}"
    raw = _mapping(v, path, valid)
    _check_keys(raw, path, ("shape",))
    sp = f"{path}.shape"
    svalid = ("two or three integers: [rows, columns] or [levels, rows, columns] with "
              "rows, columns >= 2 and levels >= 1")
    if "shape" not in raw:
        _fail(sp, "missing", svalid)
    shape = _seq(raw["shape"], sp, svalid)
    if len(shape) not in (2, 3) or not all(
            isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in shape):
        _fail(sp, f"got {raw['shape']!r}", svalid)
    dims = tuple(int(x) for x in shape)
    if len(dims) == 3:
        levels, rows, cols = dims
        if levels < 1:
            _fail(sp, f"got levels = {levels} in {list(dims)!r}; levels >= 1 required", svalid)
    else:
        rows, cols = dims
    if rows < 2 or cols < 2:
        _fail(sp, f"got {list(dims)!r}; rows and columns must be >= 2", svalid)
    return dims


def _parse_headroom(v: Any) -> Dict[str, int]:
    path = "statistics.headroom"
    raw = _mapping(v, path, "{particles: P, steps: S}, both integers >= 1")
    _check_keys(raw, path, ("particles", "steps"))
    out = {}
    for key in ("particles", "steps"):
        if key not in raw:
            _fail(f"{path}.{key}", "missing", "an integer >= 1")
        out[key] = _int(raw[key], f"{path}.{key}", 1)
    return out


def _parse_weights(v: Any) -> WeightsSpec:
    """``statistics.weights``: ``{quantum: <finite number > 0>, units: <text>}``,
    ``units`` optional; for a dynamic weight also ``property`` (a particle
    property) and ``max`` (the largest ``|value|`` it takes), both or neither,
    ``max >= quantum`` and ``rint(max / quantum) < 2**53`` (then the integer
    of every accepted value is exact)."""
    path = "statistics.weights"
    raw = _mapping(v, path, "{quantum: q, units: text}: quantum a finite number > 0, "
                            "units optional")
    _check_keys(raw, path, ("quantum", "units", "property", "max"))
    if "quantum" not in raw:
        _fail(f"{path}.quantum", "missing", "a finite number > 0")
    quantum = _positive(raw["quantum"], f"{path}.quantum")
    units = (_text(raw["units"], f"{path}.units", "a non-empty text (the unit of the weights)")
             if "units" in raw else None)
    limit = None
    if "max" in raw:
        limit = _positive(raw["max"], f"{path}.max")
        if "property" not in raw:
            raise ValueError(f"{path}.max: valid only with statistics.weights.property; a weight "
                             "from the seed file is bounded by its values")
    if "property" not in raw:
        return WeightsSpec(quantum, units)
    prop = _text(raw["property"], f"{path}.property",
                 "a non-empty text (the particle property whose value is the weight)")
    if limit is None:
        raise ValueError(f"{path}.max: required with statistics.weights.property (the largest "
                         "|value| the property takes)")
    if limit < quantum:
        _fail(f"{path}.max", f"{limit!r} is below quantum {quantum!r}", "max >= quantum")
    ratio = limit / quantum
    if not math.isfinite(ratio) or round(ratio) >= 2 ** 53:
        k = round(ratio) if math.isfinite(ratio) else ratio
        _fail(f"{path}.max", f"max / quantum rounds to {k}, which is not below 2**53",
              "a smaller max or a larger quantum")
    return WeightsSpec(quantum, units, prop, limit)


def _parse_grid(name: str, v: Any, config_dir: Path) -> GridSpec:
    path = f"statistics.grids.{name}"
    raw = _mapping(v, path, "{healpix: nside, box: [...]} or {lonlat: {lon: [...], lat: [...]}} "
                            "or {lonlat: {file: path}}")
    _check_keys(raw, path, ("healpix", "box", "lonlat"))
    if ("healpix" in raw) == ("lonlat" in raw):
        _fail(path, "a grid takes exactly one of healpix and lonlat", "healpix, lonlat")
    if "healpix" in raw:
        nside = raw["healpix"]
        if (not isinstance(nside, numbers.Integral) or isinstance(nside, bool)
                or not 1 <= int(nside) <= 2 ** 29 or int(nside) & (int(nside) - 1)):
            _fail(f"{path}.healpix", f"got {nside!r}", "a power of 2 from 1 to 2**29")
        box = _box(raw["box"], f"{path}.box") if "box" in raw else None
        return GridSpec(name, "healpix", nside=int(nside), box=box)
    if "box" in raw:
        _fail(f"{path}.box", "only a healpix grid takes a box", "healpix (with box), lonlat")
    ll_path = f"{path}.lonlat"
    ll = _mapping(raw["lonlat"], ll_path, "{lon: [start, stop, step], lat: [start, stop, step]} "
                                          "or {file: path}")
    _check_keys(ll, ll_path, ("lon", "lat", "file"))
    if "file" in ll:
        if "lon" in ll or "lat" in ll:
            _fail(ll_path, "a lonlat grid takes lon and lat, or file, not both", "lon and lat, file")
        return GridSpec(name, "lonlat", file=_path(ll["file"], f"{ll_path}.file", config_dir))
    for axis in ("lon", "lat"):
        if axis not in ll:
            _fail(f"{ll_path}.{axis}", "missing", "lon and lat, or file")
    return GridSpec(name, "lonlat", lon=_triple(ll["lon"], f"{ll_path}.lon", "lon"),
                    lat=_triple(ll["lat"], f"{ll_path}.lat", "lat"))


_BAND_COMBINES = ("side", "label", "2*label+side")


def _parse_band_label(name: str, raw: Mapping[str, Any], fields: Mapping[str, FieldSpec],
                      path: str) -> LabelsSpec:
    dp = f"{path}.derived"
    valid = "{field: name, band_km: b, combine: formula, entry_labels: name (optional)}"
    band = _mapping(raw["derived"], dp, valid)
    _check_keys(band, dp, ("field", "band_km", "combine", "entry_labels"))
    for key in ("field", "band_km", "combine"):
        if key not in band:
            _fail(f"{dp}.{key}", "missing", valid)
    fname = _ref(band["field"], f"{dp}.field", "field", fields, "statistics.fields")
    grid = fields[fname].grid
    if "grid" in raw and raw["grid"] != grid:
        _fail(f"{path}.grid", f"field {fname!r} is on grid {grid!r}", grid)
    width = _positive(band["band_km"], f"{dp}.band_km")
    combine = _text(band["combine"], f"{dp}.combine", ", ".join(_BAND_COMBINES))
    if combine not in _BAND_COMBINES:
        _fail(f"{dp}.combine", f"got {combine!r}", ", ".join(_BAND_COMBINES))
    entry_labels = band.get("entry_labels")
    if entry_labels is not None:
        entry_labels = _name(entry_labels, f"{dp}.entry_labels")
        if combine == "side":
            _fail(f"{dp}.entry_labels", "combine: side does not use entry labels",
                  "omit entry_labels, or use combine: label or 2*label+side")
    return LabelsSpec(name, grid, derived=BandLabelSpec(fname, width, combine, entry_labels))


def _parse_labels(name: str, v: Any, grids: Mapping[str, GridSpec],
                  fields: Mapping[str, FieldSpec], config_dir: Path) -> LabelsSpec:
    path = f"statistics.labels.{name}"
    forms = "{grid, file, var}, {grid, boxes: {name: [lon0, lon1, lat0, lat1]}}, {grid, polygons: path}"
    raw = _mapping(v, path, forms)
    if "derived" in raw:
        _check_keys(raw, path, ("derived", "grid"))
        return _parse_band_label(name, raw, fields, path)
    _check_keys(raw, path, ("grid", "file", "var", "boxes", "polygons"))
    if "grid" not in raw:
        _fail(f"{path}.grid", "missing", ", ".join(sorted(grids)) or "(none defined under statistics.grids)")
    grid = _ref(raw["grid"], f"{path}.grid", "grid", grids, "statistics.grids")
    present = [k for k in ("file", "boxes", "polygons") if k in raw]
    if len(present) != 1:
        _fail(path, "labels take exactly one of file, boxes and polygons", forms)
    if "var" in raw and present != ["file"]:
        _fail(f"{path}.var", "var goes with file only", forms)
    if present == ["file"]:
        if "var" not in raw:
            _fail(f"{path}.var", "missing (the label variable of the file)", "a variable name")
        return LabelsSpec(name, grid, file=_path(raw["file"], f"{path}.file", config_dir),
                          var=_text(raw["var"], f"{path}.var", "a variable name"))
    if present == ["boxes"]:
        return LabelsSpec(name, grid, boxes=_boxes(raw["boxes"], f"{path}.boxes"))
    return LabelsSpec(name, grid, polygons=_path(raw["polygons"], f"{path}.polygons", config_dir))


def _parse_age_bins(name: str, v: Any) -> AgeBinsSpec:
    path = f"statistics.age_bins.{name}"
    raw = _mapping(v, path, "{every_days: d, max_days: m}")
    _check_keys(raw, path, ("every_days", "max_days"))
    for key in ("every_days", "max_days"):
        if key not in raw:
            _fail(f"{path}.{key}", "missing", "a finite number > 0")
    every = _positive(raw["every_days"], f"{path}.every_days")
    max_days = _positive(raw["max_days"], f"{path}.max_days")
    n = whole_ratio(max_days, every)
    if n is None or n < 1:
        _fail(f"{path}.max_days", f"max_days / every_days = {max_days} / {every} is not a whole "
              f"number >= 1 (to {WHOLE_RATIO_RTOL:g} relative)",
              "max_days a whole multiple of every_days")
    return AgeBinsSpec(name, every, max_days)


def _parse_window(name: str, v: Any) -> WindowSpec:
    path = f"statistics.windows.{name}"
    forms = "{every: 1D}, {every: 1M}, {every_days: N, origin: ISO date}"
    raw = _mapping(v, path, forms)
    _check_keys(raw, path, ("every", "every_days", "origin"))
    if ("every" in raw) == ("every_days" in raw):
        _fail(path, "a window takes exactly one of every and every_days", forms)
    if "every" in raw:
        if "origin" in raw:
            _fail(f"{path}.origin", "origin goes with every_days only", forms)
        every = raw["every"]
        if not isinstance(every, str) or every not in WINDOW_EVERY:
            _fail(f"{path}.every", f"got {every!r}", ", ".join(WINDOW_EVERY))
        return WindowSpec(name, every=every)
    origin = _iso(raw["origin"], f"{path}.origin") if "origin" in raw else None
    return WindowSpec(name, every_days=_positive(raw["every_days"], f"{path}.every_days"),
                      origin=origin)


def _single_layer_check(layer: Optional[int], labels: LabelsSpec, path: str) -> None:
    if layer is not None and labels.boxes is not None and layer != 0:
        _fail(path, f"labels {labels.name!r} come from boxes and have one layer", "0")


def _parse_cohorts(v: Any, labels: Mapping[str, LabelsSpec]) -> CohortSpec:
    path = "statistics.cohorts"
    raw = _mapping(v, path, "{by: [release_time, release_depth, release_label]} plus the "
                            "optional definitions of its keys")
    _check_keys(raw, path, ("by",) + COHORT_KEYS)
    valid_by = ", ".join(COHORT_KEYS)
    if "by" not in raw:
        _fail(f"{path}.by", "missing", valid_by)
    by = _known(_seq(raw["by"], f"{path}.by", valid_by), COHORT_KEYS,
                lambda k: f"{path}.by", "cohort key")
    if not by:
        _fail(f"{path}.by", "the list is empty", valid_by)
    if len(set(by)) != len(by):
        _fail(f"{path}.by", f"a key is listed twice in {by!r}", valid_by)
    for key in COHORT_KEYS:
        if key in raw and key not in by:
            _fail(f"{path}.{key}", f"{key} is defined but not listed in {path}.by",
                  f"add {key} to {path}.by, or remove {path}.{key}")
    release_time = release_depth = release_label = None
    if "release_time" in raw:
        p = f"{path}.release_time"
        rt = _mapping(raw["release_time"], p, "{bins_days: d, origin: ISO date}")
        _check_keys(rt, p, ("bins_days", "origin"))
        if "bins_days" not in rt:
            _fail(f"{p}.bins_days", "missing", "a finite number > 0")
        release_time = ReleaseTimeSpec(
            _positive(rt["bins_days"], f"{p}.bins_days"),
            _iso(rt["origin"], f"{p}.origin") if "origin" in rt else None)
    if "release_depth" in raw:
        p = f"{path}.release_depth"
        rd = _mapping(raw["release_depth"], p, "{edges_m: [e0, e1, ...]}")
        _check_keys(rd, p, ("edges_m",))
        if "edges_m" not in rd:
            _fail(f"{p}.edges_m", "missing", _EDGES_VALID)
        release_depth = ReleaseDepthSpec(_edges(rd["edges_m"], f"{p}.edges_m"))
    if "release_label" in by:
        p = f"{path}.release_label"
        if "release_label" not in raw:
            _fail(p, "missing (release_label is in the cohort by)", "{labels: name, layer: k}")
        rl = _mapping(raw["release_label"], p, "{labels: name, layer: k}")
        _check_keys(rl, p, ("labels", "layer"))
        if "labels" not in rl:
            _fail(f"{p}.labels", "missing", ", ".join(sorted(labels)) or
                  "(none defined under statistics.labels)")
        name = _ref(rl["labels"], f"{p}.labels", "labels", labels, "statistics.labels")
        if labels[name].derived is not None:
            _fail(f"{p}.labels", "release cohorts do not support derived labels",
                  "a gridded label definition")
        layer = _int(rl["layer"], f"{p}.layer", 0) if "layer" in rl else None
        _single_layer_check(layer, labels[name], f"{p}.layer")
        release_label = ReleaseLabelSpec(name, layer)
    return CohortSpec(tuple(by), release_time, release_depth, release_label)


def _parse_inline_lines(v: Any, path: str) -> Tuple[Dict[str, Any], ...]:
    valid = "a non-empty list of {name, coords: [[lon, lat], ...], depth_range: [lo, hi], segment_ids: [...]}"
    lines = _seq(v, path, valid)
    if not lines:
        _fail(path, "the list is empty", valid)
    out = []
    seen = set()
    for j, line in enumerate(lines):
        p = f"{path}[{j}]"
        raw = _mapping(line, p, valid)
        _check_keys(raw, p, ("name", "coords", "depth_range", "segment_ids"))
        for key in ("name", "coords"):
            if key not in raw:
                _fail(f"{p}.{key}", "missing", valid)
        name = _text(raw["name"], f"{p}.name", "a line name (non-empty text)")
        if name in seen:
            _fail(f"{p}.name", f"duplicate line name {name!r}", "a name used by one line only")
        seen.add(name)
        cvalid = "at least two [lon, lat] pairs of finite numbers, -90 <= lat <= 90"
        coords = _seq(raw["coords"], f"{p}.coords", cvalid)
        if len(coords) < 2 or not all(
                isinstance(c, (list, tuple)) and len(c) == 2 and all(_is_number(x) for x in c)
                and -90.0 <= float(c[1]) <= 90.0 for c in coords):
            _fail(f"{p}.coords", f"got {raw['coords']!r}", cvalid)
        depth_range = None
        if "depth_range" in raw:
            dvalid = "[lo, hi] in metres positive down, finite, lo < hi"
            dr = raw["depth_range"]
            if (not isinstance(dr, (list, tuple)) or len(dr) != 2
                    or not all(_is_number(x) for x in dr) or not float(dr[0]) < float(dr[1])):
                _fail(f"{p}.depth_range", f"got {dr!r}", dvalid)
            depth_range = (float(dr[0]), float(dr[1]))
        segment_ids = None
        if "segment_ids" in raw:
            svalid = f"a list of {len(coords)} integers >= 0, one per vertex"
            ids = _seq(raw["segment_ids"], f"{p}.segment_ids", svalid)
            if len(ids) != len(coords) or not all(
                    isinstance(i, numbers.Integral) and not isinstance(i, bool) and i >= 0
                    for i in ids):
                _fail(f"{p}.segment_ids", f"got {raw['segment_ids']!r}", svalid)
            segment_ids = tuple(int(i) for i in ids)
        out.append({"name": name,
                    "coords": tuple((float(c[0]), float(c[1])) for c in coords),
                    "depth_range": depth_range, "segment_ids": segment_ids})
    return tuple(out)


def _count_status(raw: Mapping[str, Any], p: str, *,
                  require_alive: bool = False) -> Union[str, Tuple[str, ...]]:
    """``status`` of a ``counts`` or ``snapshots`` item (default ``alive``).

    A string of :data:`COUNT_STATUSES` as it is, or a list of distinct names
    of :data:`STATUS_LIST_NAMES` put in code order: ``[alive]`` is stored as
    ``"alive"``, ``[alive, beached]`` (in any order) as
    ``"alive_and_beached"``, any other list as a tuple of names.  Refused:
    another string, an empty list, an entry that is not a string, a name
    outside the list (``outside`` and ``not_released`` particles are never
    counted), a name listed twice, and with ``require_alive`` (``snapshots``)
    a list without ``alive``.  Whether ``expired`` and the module statuses
    are statuses of the run is checked once the modules are resolved
    (:func:`check_statuses`).
    """
    path = f"{p}.status"
    names = ", ".join(STATUS_LIST_NAMES)
    valid = (f"{', '.join(COUNT_STATUSES)}, or a list of distinct names from {names}"
             + (" that names alive" if require_alive else ""))
    status = raw.get("status", "alive")
    if isinstance(status, str):
        if status not in COUNT_STATUSES:
            _fail(path, f"got {status!r} (the strings are {', '.join(COUNT_STATUSES)}; "
                  "any other set is written as a list)", valid)
        return status
    if not isinstance(status, (list, tuple)):
        _fail(path, f"got {status!r}", valid)
    if not status:
        _fail(path, "an empty list", valid)
    seen: List[str] = []
    for entry in status:
        if not isinstance(entry, str):
            _fail(path, f"entry {entry!r} is not a status name", valid)
        if entry not in STATUS_LIST_NAMES:
            if entry in ("outside", "not_released"):
                _fail(path, f"{entry!r} is not a status a counted particle holds (outside "
                      "and not_released particles are never counted)", valid)
            _fail(path, f"{entry!r} is not a status name", valid)
        if entry in seen:
            _fail(path, f"{entry!r} is listed twice", valid)
        seen.append(entry)
    if require_alive and "alive" not in seen:
        _fail(path, f"a snapshots list without alive, {list(status)!r} (an ALIVE particle "
              "that is not counted would fall in no column)", valid)
    ordered = tuple(n for n in STATUS_LIST_NAMES if n in seen)
    if ordered == ("alive",):
        return "alive"
    if ordered == ("alive", "beached"):
        return "alive_and_beached"
    return ordered


def _ages_days(raw: Mapping[str, Any], p: str, *,
               max_ages: int = SNAPSHOT_MAX_AGES) -> Tuple[float, ...]:
    """``ages_days`` of a ``snapshots`` or ``age_moments`` item (required when
    called): 1 to ``max_ages`` finite numbers > 0, strictly increasing, as
    floats.  Whether each age is a whole number of steps needs ``dt``
    (:func:`snapshot_steps`, at run start)."""
    ap = f"{p}.ages_days"
    valid = (f"a list of 1 to {max_ages} finite numbers > 0 (days after the "
             "release), strictly increasing")
    if "ages_days" not in raw:
        _fail(ap, "missing", valid)
    ages = _seq(raw["ages_days"], ap, valid)
    if not 1 <= len(ages) <= max_ages:
        _fail(ap, f"got {len(ages)} ages", valid)
    for k, a in enumerate(ages):
        if not _is_number(a):
            _fail(ap, f"ages_days[{k}] = {a!r} is not a finite number", valid)
        if float(a) <= 0.0:
            _fail(ap, f"ages_days[{k}] = {a!r} is not > 0", valid)
    out = tuple(float(a) for a in ages)
    if any(b <= a for a, b in zip(out, out[1:])):
        _fail(ap, f"ages not strictly increasing: {list(ages)!r}", valid)
    return out


def snapshot_steps(ages_days: Sequence[float], dt: float, path: str) -> Tuple[int, ...]:
    """The steps ``n_k`` at whose end a ``snapshots`` item counts age ``k``.

    ``n_k = ages_days[k] * 86400 / dt`` must be a whole number of steps
    ``>= 1`` by the rule of the age bins (:func:`whole_ratio`, to
    :data:`WHOLE_RATIO_RTOL` relative), and the steps strictly increasing.

    Parameters
    ----------
    ages_days : sequence of float
        The item's ages in days (parsed: finite, > 0, strictly increasing).
    dt : float
        The run's time step in seconds.
    path : str
        The dotted path of the item, for the messages (``statistics.items[2]``).

    Returns
    -------
    tuple of int
        ``(n_0, n_1, ...)`` with ``1 <= n_0 < n_1 < ...``.

    Raises
    ------
    ValueError
        ``{path}.ages_days[k]``: an age that is not a whole number of steps
        ``>= 1`` (the message gives the ratio, ``dt`` and the nearest
        whole-step ages below and above in days; below one step, the smallest
        valid age), or two ages that resolve to the same step; ``{path}``: a
        ``dt`` that is not a finite number > 0.
    """
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0.0):
        _fail(path, f"dt = {dt!r} s is not a finite number > 0", "numerics.dt > 0")
    out: List[int] = []
    for k, age in enumerate(ages_days):
        a = float(age)
        ap = f"{path}.ages_days[{k}]"
        n = whole_ratio(a * 86400.0, dt)
        if n is None or n < 1:
            ratio = a * 86400.0 / dt
            problem = (f"{a!r} days is {ratio:.12g} steps of dt = {dt!r} s, not a whole number "
                       f"of steps >= 1 (to {WHOLE_RATIO_RTOL:g} relative)")
            below = math.floor(ratio)
            if below < 1:
                _fail(ap, problem, f"an age >= 1 step ({dt / 86400.0!r} days)")
            _fail(ap, problem, f"a whole number of steps; the nearest are "
                  f"{below * dt / 86400.0!r}, {(below + 1) * dt / 86400.0!r} days")
        if out and n <= out[-1]:
            _fail(ap, f"{a!r} days and ages_days[{k - 1}] = {float(ages_days[k - 1])!r} days "
                  f"both resolve to step {n} (dt = {dt!r} s)",
                  "ages that are at least one step apart")
        out.append(int(n))
    return tuple(out)


def _variables_text(variables: Sequence[str]) -> str:
    return ", ".join(variables) or "none listed"


def _parse_variables(v: Any) -> Tuple[str, ...]:
    """``statistics.variables``: scalar names of the dataset, each once.  A
    name becomes part of array and column names (``sum_<a>__<b>``,
    ``prop_<name>``), so it is a name of letters, digits and single
    underscores, and not the name of a built-in quantity."""
    path = "statistics.variables"
    names = _seq(v, path, "a list of scalar variable names of the dataset")
    reserved = BUILTIN_QUANTITIES + DISPLACEMENT_QUANTITIES + PAIR_QUANTITIES
    out: List[str] = []
    for k, name in enumerate(names):
        p = f"{path}[{k}]"
        _name(name, p)
        if name in reserved:
            _fail(p, f"{name!r} is the name of a built-in quantity",
                  "a scalar variable name other than " + ", ".join(reserved))
        if name in out:
            _fail(p, f"{name!r} is listed twice (also {path}[{out.index(name)}])",
                  "each name once")
        out.append(name)
    return tuple(out)


def _parse_derived(v: Any, variables: Sequence[str],
                   fields: Mapping[str, Any]) -> Dict[str, Dict[str, str]]:
    """``statistics.derived``: ``{<name>: {formula, theta, salinity}}``, at
    most :data:`DERIVED_MAX` derived scalars.  A name is not that of a
    built-in quantity, of ``statistics.variables`` or of
    ``statistics.fields``; ``formula`` is one of :data:`DERIVED_FORMULAS`;
    ``theta`` and ``salinity`` are two different names of
    ``statistics.variables``."""
    path = "statistics.derived"
    valid = ("a mapping of names to {formula: sigma2_teos10, theta: name, salinity: name}, "
             f"at most {DERIVED_MAX} entries")
    raw = _mapping(v, path, valid)
    if len(raw) > DERIVED_MAX:
        _fail(path, f"got {len(raw)} derived scalars", valid)
    reserved = BUILTIN_QUANTITIES + DISPLACEMENT_QUANTITIES + PAIR_QUANTITIES
    evalid = "{formula: sigma2_teos10, theta: name, salinity: name}"
    vvalid = f"a name of statistics.variables ({_variables_text(variables)})"
    out: Dict[str, Dict[str, str]] = {}
    for name, entry in raw.items():
        p = f"{path}.{name}"
        _name(name, p)
        if name in reserved or name in variables or name in fields:
            _fail(p, f"derived name {name} is taken (a built-in quantity, a name of "
                     "statistics.variables or of statistics.fields)",
                  "a name other than " + ", ".join(tuple(reserved) + tuple(variables)
                                                   + tuple(fields)))
        e = _mapping(entry, p, evalid)
        _check_keys(e, p, ("formula", "theta", "salinity"))
        for key in ("formula", "theta", "salinity"):
            if key not in e:
                _fail(f"{p}.{key}", "missing", evalid)
        formula = e["formula"]
        if not isinstance(formula, str) or formula not in DERIVED_FORMULAS:
            _fail(f"{p}.formula", f"derived formula {formula} is not known",
                  ", ".join(DERIVED_FORMULAS))
        for key in ("theta", "salinity"):
            if not isinstance(e[key], str) or e[key] not in variables:
                _fail(f"{p}.{key}", f"derived.{name}.{key} {e[key]} is not in "
                                    "statistics.variables", vvalid)
        if e["salinity"] == e["theta"]:
            _fail(f"{p}.salinity", f"derived.{name}.salinity must differ from theta "
                                   f"({e['theta']})",
                  "a name of statistics.variables other than the theta name")
        out[name] = {"formula": formula, "theta": e["theta"], "salinity": e["salinity"]}
    return out


#: The bounds of a change of a quantity: prefix -> the built-in quantities it takes
#: besides the scalars of statistics.variables and statistics.derived.
_CHANGE_BOUNDS: Dict[str, Tuple[str, ...]] = {"change_": PROPERTY_QUANTITIES + ("z",),
                                              "delta_": ("z",)}


def _change_parent(name: Any, scalars: Sequence[str]) -> Optional[str]:
    """``<p>`` of a bound name ``change_<p>`` or ``delta_<p>`` whose ``<p>`` it
    takes (see :data:`_CHANGE_BOUNDS`), else None."""
    if not isinstance(name, str):
        return None
    for prefix, builtin in _CHANGE_BOUNDS.items():
        if name.startswith(prefix):
            parent = name[len(prefix):]
            if parent in builtin or parent in scalars:
                return parent
    return None


def _parse_quantities(v: Any, variables: Sequence[str],
                      field_quantities: Sequence[str] = ()) -> Dict[str, QuantitySpec]:
    """``statistics.quantities``: ``{<name>: {quantum, max}}`` for ``u``,
    ``v``, ``w``, ``z``, ``u_eddy``, ``v_eddy`` (``max`` only: their quantum
    is that of ``u``, ``v``), ``dx``, ``dy``, ``separation``, the names of
    ``statistics.variables`` (and of ``statistics.derived``, which the caller
    passes with them) and the fields used as ``across`` or ``along`` by an
    ``age_moments`` item; an entry sets ``quantum``, ``max`` or both.
    ``age`` takes no entry.  The bounds ``change_<p>`` (``p`` one of ``u``,
    ``v``, ``w``, ``z`` or a scalar) and ``delta_<n>`` (``n`` ``z`` or a
    scalar) take ``max`` only: their quantum follows ``p``, which must be a
    quantity with quantum and max (a scalar's entry sets both)."""
    path = "statistics.quantities"
    raw = _mapping(v, path, "a mapping of quantity names to {quantum: q, max: m}")
    builtin = (tuple(q for q in BUILTIN_QUANTITIES if q != "age")
               + DISPLACEMENT_QUANTITIES + PAIR_QUANTITIES)
    allowed = builtin + tuple(variables) + tuple(field_quantities)
    names_valid = (", ".join(builtin)
                   + f", the names of statistics.variables ({_variables_text(variables)})")
    if field_quantities:
        names_valid += f", the age_moments fields ({', '.join(field_quantities)})"
    out: Dict[str, QuantitySpec] = {}
    for name, entry in raw.items():
        p = f"{path}.{name}"
        if name == "age":
            _fail(p, "age is exact: quantum 1, max the scope's steps", "no entry for age")
        parent = None if name in allowed else _change_parent(name, variables)
        if parent is None and (not isinstance(name, str) or name not in allowed):
            _fail(p, f"unknown quantity {name!r}", names_valid)
        e = _mapping(entry, p, "{quantum: q, max: m}, each a finite number > 0, either or both")
        _check_keys(e, p, ("quantum", "max"))
        if not e:
            _fail(p, "the entry sets neither quantum nor max", "{quantum: q}, {max: m} or both")
        if name in ("u_eddy", "v_eddy") and "quantum" in e:
            comp = name[0]
            _fail(f"{p}.quantum", f"the quantum of {name} is locked to the quantum of {comp}",
                  f"max only; the quantum is set under {path}.{comp}")
        if parent is not None and "quantum" in e:
            _fail(f"{p}.quantum", f"quantum of {name} follows {parent}",
                  f"max only; the quantum is set under {path}.{parent}")
        quantum = _positive(e["quantum"], f"{p}.quantum") if "quantum" in e else None
        bound = _positive(e["max"], f"{p}.max") if "max" in e else None
        out[name] = QuantitySpec(quantum, bound)
    for name in out:
        parent = None if name in allowed else _change_parent(name, variables)
        if parent is None or parent not in variables:
            continue
        spec = out.get(parent)
        if spec is None or spec.quantum is None or spec.max is None:
            _fail(f"{path}.{name}", f"{name} follows {parent}, which is not a quantity with "
                                    "quantum and max",
                  f"{path}: {{{parent}: {{quantum: q, max: m}}}} with both keys")
    return out


def _parse_groups(v: Any, config_dir: Path) -> GroupsSpec:
    """``statistics.groups``: ``{file: path, var: name}``."""
    path = "statistics.groups"
    valid = "{file: path, var: name}"
    raw = _mapping(v, path, valid)
    _check_keys(raw, path, ("file", "var"))
    for key in ("file", "var"):
        if key not in raw:
            _fail(f"{path}.{key}", "missing", valid)
    return GroupsSpec(file=_path(raw["file"], f"{path}.file", config_dir),
                      var=_text(raw["var"], f"{path}.var", "a variable name"))


def _parse_fields(raw: Mapping[str, Any], grids: Mapping[str, GridSpec],
                  config_dir: Path) -> Dict[str, FieldSpec]:
    out: Dict[str, FieldSpec] = {}
    valid = "{grid: name, file: path, var: name}"
    for name, v in _named(raw, "fields", valid).items():
        p = f"statistics.fields.{name}"
        e = _mapping(v, p, valid)
        _check_keys(e, p, ("grid", "file", "var"))
        for key in ("grid", "file", "var"):
            if key not in e:
                _fail(f"{p}.{key}", "missing", valid)
        out[name] = FieldSpec(name, _ref(e["grid"], f"{p}.grid", "grid", grids, "statistics.grids"),
                              _path(e["file"], f"{p}.file", config_dir),
                              _text(e["var"], f"{p}.var", "a variable name"))
    return out


def _parse_references(raw: Mapping[str, Any], grids: Mapping[str, GridSpec],
                      depth_bins: Mapping[str, Any],
                      config_dir: Path) -> Dict[str, ReferenceSpec]:
    out: Dict[str, ReferenceSpec] = {}
    valid = "{grid: name, depth_bins: name (3-D runs), file: path, u: name, v: name}"
    for name, v in _named(raw, "references", valid).items():
        p = f"statistics.references.{name}"
        e = _mapping(v, p, valid)
        _check_keys(e, p, ("grid", "depth_bins", "file", "u", "v"))
        for key in ("grid", "file", "u", "v"):
            if key not in e:
                _fail(f"{p}.{key}", "missing", valid)
        layers = (_ref(e["depth_bins"], f"{p}.depth_bins", "depth bins", depth_bins,
                       "statistics.depth_bins") if "depth_bins" in e else None)
        out[name] = ReferenceSpec(
            name, _ref(e["grid"], f"{p}.grid", "grid", grids, "statistics.grids"), layers,
            _path(e["file"], f"{p}.file", config_dir),
            _text(e["u"], f"{p}.u", "a variable name (the eastward component)"),
            _text(e["v"], f"{p}.v", "a variable name (the northward component)"))
    return out


def _log_properties(v: Any, path: str, variables: Sequence[str]) -> Tuple[str, ...]:
    """``log_properties``: names of ``u``, ``v``, ``w`` and
    ``statistics.variables``, each once (may be empty)."""
    allowed = PROPERTY_QUANTITIES + tuple(variables)
    valid = (f"a list of names from {', '.join(PROPERTY_QUANTITIES)} and statistics.variables "
             f"({_variables_text(variables)}), each once")
    out: List[str] = []
    for name in _seq(v, path, valid):
        if not isinstance(name, str) or name not in allowed:
            _fail(path, f"unknown property {name!r}", valid)
        if name in out:
            _fail(path, f"{name!r} is listed twice", valid)
        out.append(name)
    return tuple(out)


def _increasing_numbers(v: Any, path: str, what: str, valid: str, *, n_min: int,
                        n_max: Optional[int] = None, minimum: Optional[float] = None,
                        strict_min: bool = False) -> Tuple[float, ...]:
    """A list of ``n_min`` to ``n_max`` finite numbers (each ``>= minimum``, or
    ``> minimum`` when ``strict_min`` is true), strictly increasing, as
    floats."""
    vals = _seq(v, path, valid)
    if len(vals) < n_min:
        _fail(path, "the list is empty" if not vals else f"got {len(vals)} {what}", valid)
    if n_max is not None and len(vals) > n_max:
        _fail(path, f"got {len(vals)} {what}; at most {n_max}", valid)
    for k, x in enumerate(vals):
        if not _is_number(x) or (
                minimum is not None and (float(x) <= minimum if strict_min
                                         else float(x) < minimum)):
            _fail(path, f"{what}[{k}] = {x!r} is not in range", valid)
    out = tuple(float(x) for x in vals)
    if any(b <= a for a, b in zip(out, out[1:])):
        _fail(path, f"{what} not strictly increasing: {list(vals)!r}", valid)
    return out


def _parse_holds(v: Any, path: str) -> Tuple[Dict[str, Any], ...]:
    """``holds`` of a ``field_events`` item, the defaults filled in."""
    valid = (f"a list of 1 to {FIELD_EVENTS_MAX_HOLDS} entries {{offset: D >= 0, days: T >= 0, "
             "hold: side | offset | home, candidate: first | any, log: true | false}")
    entries = _seq(v, path, valid)
    if not entries:
        _fail(path, "the list is empty", valid)
    if len(entries) > FIELD_EVENTS_MAX_HOLDS:
        _fail(path, f"got {len(entries)} holds; at most {FIELD_EVENTS_MAX_HOLDS}", valid)
    out: List[Dict[str, Any]] = []
    for k, entry in enumerate(entries):
        p = f"{path}[{k}]"
        e = _mapping(entry, p, valid)
        _check_keys(e, p, ("offset", "days", "hold", "candidate", "log"))
        for key in ("offset", "days"):
            if key not in e:
                _fail(f"{p}.{key}", "missing", "a finite number >= 0")
        offset = _nonnegative(e["offset"], f"{p}.offset")
        days = _nonnegative(e["days"], f"{p}.days")
        rule = e.get("hold", "side")
        if not isinstance(rule, str) or rule not in HOLD_RULES:
            _fail(f"{p}.hold", f"got {rule!r}", ", ".join(HOLD_RULES))
        candidate = e.get("candidate", "first")
        if not isinstance(candidate, str) or candidate not in HOLD_CANDIDATES:
            _fail(f"{p}.candidate", f"got {candidate!r}", ", ".join(HOLD_CANDIDATES))
        log = _bool(e.get("log", True), f"{p}.log")
        if rule == "offset" and offset == 0.0:
            _fail(p, "hold: offset needs offset > 0 (with offset 0 the return is the next "
                     "crossing of the level)", "offset > 0 with hold: offset, or hold: side")
        if candidate == "any" and rule == "home":
            _fail(p, "hold home does not take candidate: any (it counts the decisions of "
                     "hold: side)", "hold: home with candidate: first")
        if candidate == "any" and rule == "side":
            _fail(p, "candidate: any needs hold: offset (with hold: side it equals candidate: "
                     "first)", "hold: offset with candidate: any, or candidate: first")
        key4 = (offset, days, rule, candidate)
        for j, prev in enumerate(out):
            if (prev["offset"], prev["days"], prev["hold"], prev["candidate"]) == key4:
                _fail(p, f"the hold is equal to holds[{j}] in offset, days, hold and candidate",
                      "holds that differ in offset, days, hold or candidate")
        out.append({"offset": offset, "days": days, "hold": rule, "candidate": candidate,
                    "log": log})
    return tuple(out)


def _parse_stream(v: Any, path: str, holds: Sequence[Mapping[str, Any]]) -> Any:
    """``stream`` of a ``field_events`` item: ``False`` or ``{offsets,
    sample, seed}`` (``true``: the offsets of the holds, every particle)."""
    valid = "false, true or {offsets: [D, ...], sample: p, seed: s}"
    default_offsets = tuple(sorted({float(h["offset"]) for h in holds}))
    if v is False:
        return False
    if v is True:
        return {"offsets": default_offsets, "sample": 1.0, "seed": None}
    e = _mapping(v, path, valid)
    _check_keys(e, path, ("offsets", "sample", "seed"))
    offsets = default_offsets
    if "offsets" in e:
        offsets = _increasing_numbers(
            e["offsets"], f"{path}.offsets", "offsets",
            "a list of finite numbers >= 0, strictly increasing", n_min=0, minimum=0.0)
    sample = e.get("sample", 1.0)
    if not _is_number(sample) or not 0.0 < float(sample) <= 1.0:
        _fail(f"{path}.sample", f"got {sample!r}", "a number with 0 < sample <= 1")
    sample = float(sample)
    if sample < 1.0 and "seed" not in e:
        _fail(f"{path}.seed", "missing: sample below 1 needs seed (the sample is a hash of "
                              "the particle and the seed)", "an integer >= 0")
    if sample == 1.0 and "seed" in e:
        _fail(f"{path}.seed", "seed goes with sample below 1 only (sample 1 keeps every "
                              "particle)", "sample < 1 with seed, or no seed")
    seed = _int(e["seed"], f"{path}.seed", 0) if "seed" in e else None
    return {"offsets": offsets, "sample": sample, "seed": seed}


def delta_parent(name: Any, scalars: Sequence[str]) -> Optional[str]:
    """``<n>`` of a ``sums`` quantity ``delta_<n>`` (``n`` ``z`` or a name of
    ``scalars``) that is not itself a name of ``scalars``, else None."""
    if not isinstance(name, str) or name in scalars or not name.startswith("delta_"):
        return None
    parent = name[len("delta_"):]
    return parent if parent == "z" or parent in scalars else None


def _sums_options(raw: Mapping[str, Any], p: str, variables: Sequence[str],
                  references: Mapping[str, Any]) -> Dict[str, Any]:
    """The options of a ``sums`` item (``weighted`` is added by the caller).

    ``quantities`` are names of the built-in quantities and of ``variables``
    (the caller passes the derived scalars with them), or only ``delta_<n>``
    quantities (``n`` ``z`` or such a scalar): the per-step change of ``n``."""
    qp = f"{p}.quantities"
    allowed = BUILTIN_QUANTITIES + tuple(variables)
    qvalid = (f"a list of 1 to {SUMS_MAX_QUANTITIES} names from {', '.join(BUILTIN_QUANTITIES)} "
              f"and statistics.variables ({_variables_text(variables)}), each once")
    if "quantities" not in raw:
        _fail(qp, "missing", qvalid)
    qs = _seq(raw["quantities"], qp, qvalid)
    if not 1 <= len(qs) <= SUMS_MAX_QUANTITIES:
        _fail(qp, f"got {len(qs)} quantities", qvalid)
    for k, q in enumerate(qs):
        if (not isinstance(q, str) or q not in allowed) and delta_parent(q, variables) is None:
            _fail(qp, f"unknown quantity {q!r}", qvalid)
        if q in qs[:k]:
            _fail(qp, f"{q!r} is listed twice", qvalid)
    deltas = [q for q in qs if delta_parent(q, variables) is not None]
    if deltas and len(deltas) != len(qs):
        plain = next(q for q in qs if q not in deltas)
        _fail(qp, f"delta and plain quantities in one sums item ({deltas[0]!r} and {plain!r}): "
                  "a delta counts the steps from ALIVE to ALIVE only",
              "a sums item of delta_<name> quantities only, and another for the plain ones")
    pp = f"{p}.products"
    pvalid = ("a list of pairs [a, b] of names listed in quantities (a square is [a, a]), "
              "each pair once")
    products: List[Tuple[str, str]] = []
    seen: Dict[Tuple[str, str], int] = {}
    for k, pair in enumerate(_seq(raw.get("products", []), pp, pvalid)):
        pk = f"{pp}[{k}]"
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            _fail(pk, f"got {pair!r}", pvalid)
        for name in pair:
            if not isinstance(name, str) or name not in qs:
                _fail(pk, f"{name!r} is not in quantities", f"names of {qp}: {', '.join(qs)}")
        key = tuple(sorted(pair))
        if key in seen:
            _fail(pk, f"the pair {list(pair)!r} is listed twice (also products[{seen[key]}], "
                      "in either order)", pvalid)
        seen[key] = k
        products.append((pair[0], pair[1]))
    rp = f"{p}.reference"
    eddy = [q for q in qs if q in ("u_eddy", "v_eddy")]
    if eddy and "reference" not in raw:
        _fail(rp, f"{eddy[0]} needs reference (the mean velocity the eddy velocity is taken "
                  "against)", ", ".join(sorted(references))
              or "(none defined under statistics.references)")
    if "reference" in raw and not eddy:
        _fail(rp, "reference is given but neither u_eddy nor v_eddy is in quantities",
              "add u_eddy or v_eddy to quantities, or remove reference")
    reference = (_ref(raw["reference"], rp, "reference", references, "statistics.references")
                 if "reference" in raw else None)
    return {
        "every_steps": _int(raw.get("every_steps", 1), f"{p}.every_steps", 1),
        "every_steps_origin": (_iso(raw["every_steps_origin"], f"{p}.every_steps_origin")
                               if "every_steps_origin" in raw else None),
        "min_follow_up_days": (_nonnegative(raw["min_follow_up_days"], f"{p}.min_follow_up_days")
                               if "min_follow_up_days" in raw else None),
        "quantities": tuple(qs),
        "products": tuple(products),
        "reference": reference,
    }


def _level_field(raw: Mapping[str, Any], p: str, fields: Mapping[str, FieldSpec],
                 grids: Mapping[str, GridSpec]) -> Tuple[str, Tuple[float, ...]]:
    """``(field, levels)`` of a ``field_events`` or ``field_excursions`` item:
    a field on a lon-lat grid and 1 to :data:`FIELD_EVENTS_MAX_LEVELS`
    strictly increasing levels (default ``[0.0]``)."""
    fp = f"{p}.field"
    if "field" not in raw:
        _fail(fp, "missing", ", ".join(sorted(fields)) or "(none defined under statistics.fields)")
    fname = _ref(raw["field"], fp, "field", fields, "statistics.fields")
    grid = grids[fields[fname].grid]
    if grid.kind != "lonlat":
        _fail(fp, f"field {fname!r} is on the {grid.kind} grid {grid.name!r}: a field on pixels "
                  "steps from pixel to pixel, so its level crossings would follow the pixel edges",
              "a field on a lon-lat grid (regrid the field to a lon-lat grid)")
    levels = _increasing_numbers(
        raw.get("levels", [0.0]), f"{p}.levels", "levels",
        f"1 to {FIELD_EVENTS_MAX_LEVELS} finite numbers, strictly increasing, in the field's units",
        n_min=1, n_max=FIELD_EVENTS_MAX_LEVELS)
    return fname, levels


def _numbers_or_fail(v: Any, path: str, problem: str, valid: str, *, n_min: int, n_max: int,
                     minimum: float, strict_min: bool) -> Tuple[float, ...]:
    """A list of ``n_min`` to ``n_max`` finite numbers, each ``> minimum``
    (``strict_min``) or ``>= minimum``, strictly increasing; else refused
    with ``problem``."""
    vals = v if isinstance(v, (list, tuple)) else None
    ok = vals is not None and n_min <= len(vals) <= n_max and all(
        _is_number(x) and (float(x) > minimum if strict_min else float(x) >= minimum)
        for x in vals)
    if ok:
        out = tuple(float(x) for x in vals)
        ok = all(b > a for a, b in zip(out, out[1:]))
    if not ok:
        _fail(path, f"{problem} (got {v!r})", valid)
    return out


def _field_excursions_options(raw: Mapping[str, Any], p: str, by: Sequence[str],
                              fields: Mapping[str, FieldSpec],
                              grids: Mapping[str, GridSpec]) -> Dict[str, Any]:
    """The options of a ``field_excursions`` item (``weighted`` is added by the caller)."""
    fname, levels = _level_field(raw, p, fields, grids)
    op = f"{p}.offsets"
    ovalid = (f"1 to {FIELD_EXCURSIONS_MAX_OFFSETS} finite numbers > 0, strictly increasing, in "
              "the field's units")
    if "offsets" not in raw:
        _fail(op, "missing", ovalid)
    offsets = _numbers_or_fail(raw["offsets"], op, "offsets must be increasing numbers > 0",
                               ovalid, n_min=1, n_max=FIELD_EXCURSIONS_MAX_OFFSETS,
                               minimum=0.0, strict_min=True)
    dp = f"{p}.duration_edges_days"
    dvalid = (f"2 to {FIELD_EXCURSIONS_MAX_DURATION_EDGES} finite numbers >= 0, strictly "
              "increasing, in days")
    if "duration_edges_days" not in raw:
        _fail(dp, "missing", dvalid)
    edges = _numbers_or_fail(raw["duration_edges_days"], dp,
                             "duration_edges_days must be at least two increasing numbers >= 0",
                             dvalid, n_min=2, n_max=FIELD_EXCURSIONS_MAX_DURATION_EDGES,
                             minimum=0.0, strict_min=False)
    label_per_entry = _bool(raw.get("label_per_entry", False), f"{p}.label_per_entry")
    if label_per_entry and "label" not in by:
        _fail(f"{p}.label_per_entry",
              "label_per_entry: true needs 'label' in by (and labels)",
              "by with 'label' and labels, or label_per_entry: false")
    return {"field": fname, "levels": levels, "offsets": offsets, "duration_edges_days": edges,
            "label_per_entry": label_per_entry}


def _field_events_options(raw: Mapping[str, Any], p: str, by: Sequence[str],
                          variables: Sequence[str], fields: Mapping[str, FieldSpec],
                          grids: Mapping[str, GridSpec]) -> Dict[str, Any]:
    """The options of a ``field_events`` item (``weighted`` is added by the caller)."""
    fname, levels = _level_field(raw, p, fields, grids)
    holds = _parse_holds(raw["holds"], f"{p}.holds") if "holds" in raw else ()
    stream = _parse_stream(raw.get("stream", False), f"{p}.stream", holds)
    if not holds and stream is False:
        _fail(p, "a field_events item needs at least one of holds, stream",
              "holds: [{offset: D, days: T}], stream: true")
    log = _bool(raw.get("log", False), f"{p}.log")
    weighted = _bool(raw.get("weighted", False), f"{p}.weighted")
    label_per_entry = _bool(raw.get("label_per_entry", False), f"{p}.label_per_entry")
    if not holds:
        for key, used in (("by", bool(by)), ("log", log), ("weighted", weighted),
                          ("label_per_entry", label_per_entry)):
            if used:
                _fail(f"{p}.{key}", f"{key} needs holds: without holds the item counts no event "
                                    "and writes only the stream", f"holds, or remove {key}")
    if label_per_entry and "label" not in by:
        _fail(f"{p}.label_per_entry",
              "label_per_entry: true needs 'label' in by (and labels)",
              "by with 'label' and labels, or label_per_entry: false")
    cp = f"{p}.change_sums"
    cs_raw = raw.get("change_sums", False)
    if cs_raw is not True and cs_raw is not False and not isinstance(cs_raw, Mapping):
        _fail(cp, f"got {cs_raw!r}", "true, false or {by: [...], products: [[a, b], ...]}")
    if cs_raw is not False and not holds:
        _fail(cp, "change_sums needs holds: it sums the changes of the confirmed events",
              "holds, or remove change_sums")
    props: Tuple[str, ...] = ()
    if "log_properties" in raw:
        if not log and stream is False and cs_raw is False:
            _fail(f"{p}.log_properties", "log_properties needs log: true or stream (the "
                                         "properties are columns of the rows)",
                  "log: true, stream: true, or remove log_properties")
        props = _log_properties(raw["log_properties"], f"{p}.log_properties", variables)
    out = {
        "field": fname,
        "levels": levels,
        "holds": holds,
        "log": log,
        "log_properties": props,
        "pending_capacity": _positive(raw.get("pending_capacity", 1.0), f"{p}.pending_capacity"),
        "stream": stream,
        "label_per_entry": label_per_entry,
    }
    # the added keys enter the options only when set, so the text of an item
    # without them stays what it was
    if _bool(raw.get("log_instants", False), f"{p}.log_instants"):
        if not (log and any(h["log"] for h in holds)):
            _fail(f"{p}.log_instants", "log_instants needs log: true and a logged hold (the "
                                       "instants are columns of the hold rows)",
                  "log: true, or remove log_instants")
        out["log_instants"] = True
    if cs_raw is not False:
        out["change_sums"] = _change_sums(cs_raw, cp, by, props)
    # every interval may confirm one event per hold: without the hold dim the
    # arrays of several holds would add the same crossings once per hold
    if len(holds) > 1:
        name = raw.get("name")
        for key, keys in (("by", by),
                          ("change_sums.by", out["change_sums"]["by"]
                           if "change_sums" in out else ("hold",))):
            if "hold" not in keys:
                _fail(f"{p}.{key}",
                      f"field_events item {name!r} has {len(holds)} holds and no 'hold' in "
                      f"{key}: the counts of every hold would be added into one array (each "
                      "interval counts once per hold)", f"add `hold` to `{key}`")
    return out


def _change_sums(v: Any, p: str, by: Sequence[str], props: Sequence[str]) -> Dict[str, Any]:
    """``change_sums`` of a ``field_events`` item: ``{"by", "products"}``.

    ``true`` or a mapping ``{by, products}``.  ``by`` (default: the item's
    ``by``) is a subset of the item's ``by``, kept in the item's order;
    ``products`` are pairs of names of ``log_properties`` and ``z``, each pair
    once in either order, kept as given; omitted: ``None`` (the item resolves
    it to the square of every property, which includes ``z`` only in a 3-D
    run).  Whether ``z`` exists is decided with the run's mode
    (``collection._config_refusals``)."""
    e: Mapping[str, Any] = {} if v is True else v
    _check_keys(e, p, ("by", "products"))
    cs_by: Tuple[str, ...] = tuple(by)
    if "by" in e:
        bp = f"{p}.by"
        bvalid = "a subset of the item's by (" + (", ".join(by) or "empty") + ")"
        listed = _seq(e["by"], bp, bvalid)
        for k in listed:
            if not isinstance(k, str) or k not in by:
                _fail(bp, f"change_sums.by key {k} is not in the item's by", bvalid)
        if len(set(listed)) != len(listed):
            _fail(bp, f"a key is listed twice in {listed!r}", bvalid)
        cs_by = tuple(k for k in by if k in listed)
    products: Optional[Tuple[Tuple[str, str], ...]] = None
    if "products" in e:
        pp = f"{p}.products"
        names = tuple(props) + ("z",)
        pvalid = ("a list of pairs [a, b] of names of log_properties (" + (", ".join(props)
                  or "none listed") + ") and z (a square is [a, a]), each pair once")
        seen: Dict[Tuple[str, str], int] = {}
        pairs: List[Tuple[str, str]] = []
        for k, pair in enumerate(_seq(e["products"], pp, pvalid)):
            pk = f"{pp}[{k}]"
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                _fail(pk, f"got {pair!r}", pvalid)
            for name in pair:
                if not isinstance(name, str) or name not in names:
                    _fail(pk, f"{name!r} is not a property of change_sums", pvalid)
            key = tuple(sorted(pair))
            if key in seen:
                _fail(pk, f"the pair {list(pair)!r} is listed twice (also products[{seen[key]}], "
                          "in either order)", pvalid)
            seen[key] = k
            pairs.append((pair[0], pair[1]))
        products = tuple(pairs)
    return {"by": cs_by, "products": products}


def _event_log_properties(raw: Mapping[str, Any], p: str, log: bool,
                          variables: Sequence[str]) -> Tuple[str, ...]:
    """``log_properties`` of a ``crossings``, ``horizon_crossings`` or
    ``regions`` item (the caller adds it to the options only when the key is
    given)."""
    if not log:
        _fail(f"{p}.log_properties", "log_properties needs log: true (the properties are "
                                     "columns of the event rows)",
              "log: true, or remove log_properties")
    return _log_properties(raw["log_properties"], f"{p}.log_properties", variables)


def _regions_options(raw: Mapping[str, Any], p: str, labels: Mapping[str, LabelsSpec],
                     age_bins: Mapping[str, AgeBinsSpec],
                     variables: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    """``(labels_name, options)`` of a ``regions`` item (``weighted`` is added
    by the caller)."""
    lp = f"{p}.labels"
    lvalid = ", ".join(sorted(labels)) or "(none defined under statistics.labels)"
    if "labels" not in raw:
        _fail(lp, "missing", lvalid)
    lname = _ref(raw["labels"], lp, "labels", labels, "statistics.labels")

    sp = f"{p}.source_labels"
    svalid = "a labels name or {labels: name, layer: k}"
    if "source_labels" not in raw:
        source_labels: Dict[str, Any] = {"labels": lname, "layer": 0}
    else:
        sv = raw["source_labels"]
        if isinstance(sv, str):
            sname = _ref(sv, sp, "labels", labels, "statistics.labels")
            source_labels = {"labels": sname, "layer": None}
        elif isinstance(sv, dict):
            _check_keys(sv, sp, ("labels", "layer"))
            if "labels" not in sv:
                _fail(f"{sp}.labels", "missing", lvalid)
            sname = _ref(sv["labels"], f"{sp}.labels", "labels", labels, "statistics.labels")
            layer = _int(sv["layer"], f"{sp}.layer", 0) if "layer" in sv else None
            _single_layer_check(layer, labels[sname], f"{sp}.layer")
            source_labels = {"labels": sname, "layer": layer}
        else:
            _fail(sp, f"got {sv!r} ({type(sv).__name__})", svalid)

    duration_bins = (_ref(raw["duration_bins"], f"{p}.duration_bins", "age bins", age_bins,
                          "statistics.age_bins") if "duration_bins" in raw else None)
    first_entries = _bool(raw.get("first_entries", True), f"{p}.first_entries")
    first_entry_ages_days: Optional[Tuple[float, float]] = None
    if "first_entry_ages_days" in raw:
        fp = f"{p}.first_entry_ages_days"
        if not first_entries:
            _fail(fp, "first_entry_ages_days needs first_entries: true",
                  "first_entries: true, or remove first_entry_ages_days")
        fe = raw["first_entry_ages_days"]
        fvalid = "[lo, hi] in days with 0 <= lo < hi"
        if (not isinstance(fe, (list, tuple)) or len(fe) != 2
                or not all(_is_number(x) for x in fe)
                or not (0.0 <= float(fe[0]) < float(fe[1]))):
            _fail(fp, f"got {fe!r}", fvalid)
        first_entry_ages_days = (float(fe[0]), float(fe[1]))

    per_particle = _bool(raw.get("per_particle", False), f"{p}.per_particle")
    log = _bool(raw.get("log", False), f"{p}.log")
    options: Dict[str, Any] = {
        "source_labels": source_labels,
        "duration_bins": duration_bins,
        "first_entries": first_entries,
        "first_entry_ages_days": first_entry_ages_days,
        "per_particle": per_particle,
        "log": log,
    }
    if "log_properties" in raw:
        options["log_properties"] = _event_log_properties(raw, p, log, variables)
    return lname, options


def _age_moments_options(raw: Mapping[str, Any], p: str, by: Sequence[str],
                         defs: Dict[str, Mapping[str, Any]],
                         variables: Sequence[str]) -> Dict[str, Any]:
    """The options of an ``age_moments`` item (``weighted`` is added by the
    caller)."""
    if ("ages_days" in raw) == ("age_bins" in raw):
        _fail(p, "an age_moments item takes exactly one of ages_days, age_bins",
              "ages_days: [d1, d2, ...], or age_bins: <name>")
    if "ages_days" in raw:
        ages = _ages_days(raw, p, max_ages=AGE_MOMENTS_MAX_AGES)
        age_bins_name: Optional[str] = None
    else:
        age_bins_name = _ref(raw["age_bins"], f"{p}.age_bins", "age bins",
                             defs["statistics.age_bins"], "statistics.age_bins")
        ab: AgeBinsSpec = defs["statistics.age_bins"][age_bins_name]
        n = whole_ratio(ab.max_days, ab.every_days)
        if n is None or not 1 <= n <= AGE_MOMENTS_MAX_AGES:
            _fail(f"{p}.age_bins",
                  f"age_bins {age_bins_name!r} has {n} bins (1 to {AGE_MOMENTS_MAX_AGES} "
                  "ages allowed)", f"age_bins with 1 to {AGE_MOMENTS_MAX_AGES} bins")
        ages = tuple(ab.every_days * (k + 1) for k in range(n))

    displacement = _bool(raw.get("displacement", False), f"{p}.displacement")
    velocity = _bool(raw.get("velocity", False), f"{p}.velocity")
    davis = _bool(raw.get("davis", False), f"{p}.davis")

    fields = defs["statistics.fields"]
    grids = defs["statistics.grids"]
    reserved = (set(BUILTIN_QUANTITIES) | set(DISPLACEMENT_QUANTITIES)
                | set(PAIR_QUANTITIES) | set(variables))

    def _field_opt(key: str) -> Optional[str]:
        if key not in raw:
            return None
        fp = f"{p}.{key}"
        fname = _ref(raw[key], fp, "field", fields, "statistics.fields")
        grid = grids[fields[fname].grid]
        if grid.kind != "lonlat":
            _fail(fp, f"field {fname!r} is on the {grid.kind} grid {grid.name!r}: a field on "
                      "pixels steps from pixel to pixel, so its level crossings would follow "
                      "the pixel edges",
                  "a field on a lon-lat grid (regrid the field to a lon-lat grid)")
        if fname in reserved:
            _fail(fp, "the field name is also a quantity", "another field name")
        return fname

    across = _field_opt("across")
    if "along" in raw and across is None:
        _fail(f"{p}.along", "along needs across", "set across, or remove along")
    along = _field_opt("along")

    if davis and not (displacement and velocity):
        _fail(f"{p}.davis", "davis needs displacement and velocity",
              "displacement: true and velocity: true, or davis: false")
    if "reference" in raw:
        if not velocity:
            _fail(f"{p}.reference", "reference needs velocity: true",
                  "velocity: true, or remove reference")
        reference: Optional[str] = _ref(raw["reference"], f"{p}.reference", "reference",
                                        defs["statistics.references"], "statistics.references")
    else:
        reference = None

    if not (displacement or across is not None or velocity):
        _fail(p, "an age_moments item needs at least one of displacement, across, velocity",
              "displacement: true, across: <field>, velocity: true")
    if "field_index" in by and across is None:
        _fail(f"{p}.by", "field_index needs across", "set across, or remove field_index from by")

    return {
        "ages_days": ages,
        "age_bins": age_bins_name,
        "displacement": displacement,
        "across": across,
        "along": along,
        "velocity": velocity,
        "reference": reference,
        "davis": davis,
    }


def _check_along_path_extrema_names(extrema: Sequence[str], ep: str,
                                    field_names: Iterable[str]) -> None:
    """Refuse ``along_path.extrema`` names that conflict with built-in extrema
    or collide in the generated ``min_<q>`` / ``min_n_<q>`` table columns."""
    field_set = set(field_names)
    for k, name in enumerate(extrema):
        if name in ALONG_PATH_EXTREMA_BUILTINS and name in field_set:
            _fail(f"{ep}[{k}]", f"{name!r} is both a built-in quantity and a field",
                  "rename the field")
    name_set = set(extrema)
    for name in extrema:
        prefixed = f"n_{name}"
        if prefixed in name_set:
            _fail(ep, f"{name!r} and {prefixed!r} collide in the column names "
                      f"min_{prefixed} / max_{prefixed}",
                  "rename one of them, or put them in two along_path items")


def _along_path_options(raw: Mapping[str, Any], p: str,
                        defs: Dict[str, Mapping[str, Any]],
                        variables: Sequence[str]) -> Dict[str, Any]:
    """The options of an ``along_path`` item (``weighted`` is set to False
    by the caller)."""
    path_length = _bool(raw.get("path_length", False), f"{p}.path_length")
    fields = defs["statistics.fields"]
    var_set = set(variables)
    field_set = set(fields)

    extrema: Tuple[str, ...] = ()
    if "extrema" in raw:
        ep = f"{p}.extrema"
        valid = (f"a list of 1 to {ALONG_PATH_MAX_EXTREMA} distinct names from "
                 f"{', '.join(ALONG_PATH_EXTREMA_BUILTINS)}, statistics.variables "
                 f"({_variables_text(variables)}) and statistics.fields "
                 f"({', '.join(sorted(fields)) or 'none defined'})")
        es = _seq(raw["extrema"], ep, valid)
        if not 1 <= len(es) <= ALONG_PATH_MAX_EXTREMA:
            _fail(ep, f"got {len(es)} extrema", valid)
        seen: Dict[str, int] = {}
        out: List[str] = []
        for k, name in enumerate(es):
            ek = f"{ep}[{k}]"
            if not isinstance(name, str):
                _fail(ek, f"unknown extremum {name!r}", valid)
            if name in var_set and name in field_set:
                _fail(ek, f"{name!r} is both a variable and a field",
                      "a name defined as either a variable or a field, not both")
            if name not in ALONG_PATH_EXTREMA_BUILTINS and name not in var_set and name not in field_set:
                _fail(ek, f"unknown extremum {name!r}", valid)
            if name in seen:
                _fail(ek, f"{name!r} is listed twice (also {ep}[{seen[name]}])", "each name once")
            seen[name] = k
            out.append(name)
        extrema = tuple(out)
        _check_along_path_extrema_names(extrema, ep, field_set)

    exposure: Optional[Dict[str, Any]] = None
    if "exposure" in raw:
        xp = f"{p}.exposure"
        xvalid = "{labels: name, layer: k (optional), decay_per_day: [d0, ...]}"
        ex = _mapping(raw["exposure"], xp, xvalid)
        _check_keys(ex, xp, ("labels", "layer", "decay_per_day"))
        labels = defs["statistics.labels"]
        if "labels" not in ex:
            _fail(f"{xp}.labels", "missing",
                  ", ".join(sorted(labels)) or "(none defined under statistics.labels)")
        lname = _ref(ex["labels"], f"{xp}.labels", "labels", labels, "statistics.labels")
        layer = _int(ex["layer"], f"{xp}.layer", 0) if "layer" in ex else None
        _single_layer_check(layer, labels[lname], f"{xp}.layer")
        dvalid = (f"a list of 1 to {ALONG_PATH_MAX_DECAYS} finite numbers >= 0, "
                  "strictly increasing")
        if "decay_per_day" not in ex:
            _fail(f"{xp}.decay_per_day", "missing", dvalid)
        decays = _increasing_numbers(
            ex["decay_per_day"], f"{xp}.decay_per_day", "decay_per_day", dvalid,
            n_min=1, n_max=ALONG_PATH_MAX_DECAYS, minimum=0.0)
        exposure = {"labels": lname, "layer": layer, "decay_per_day": decays}

    surface_contact: Optional[Dict[str, Any]] = None
    if "surface_contact" in raw:
        sp = f"{p}.surface_contact"
        svalid = "{depth: z0 >= 0} or {mld: variable}"
        sc = _mapping(raw["surface_contact"], sp, svalid)
        _check_keys(sc, sp, ("depth", "mld"))
        if ("depth" in sc) == ("mld" in sc):
            _fail(sp, "surface_contact takes exactly one of depth and mld", svalid)
        if "depth" in sc:
            surface_contact = {"depth": _nonnegative(sc["depth"], f"{sp}.depth")}
        else:
            mld = sc["mld"]
            mvalid = f"a name of statistics.variables ({_variables_text(variables)})"
            if not isinstance(mld, str) or mld not in var_set:
                _fail(f"{sp}.mld", f"unknown variable {mld!r} (not in statistics.variables)", mvalid)
            surface_contact = {"mld": mld}

    if not (path_length or extrema or exposure is not None or surface_contact is not None):
        _fail(p, "an along_path item needs at least one of path_length, extrema, exposure, "
                 "surface_contact",
              "path_length: true, extrema: [...], exposure: {...}, surface_contact: {...}")

    return {
        "path_length": path_length,
        "extrema": extrema,
        "exposure": exposure,
        "surface_contact": surface_contact,
    }


def _face_transports_options(raw: Mapping[str, Any], p: str,
                             defs: Mapping[str, Mapping[str, Any]],
                             variables: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    """The grid and the options of a ``face_transports`` item.

    ``grid`` names a lon-lat grid of ``statistics.grids`` (the pixels of a
    HEALPix grid have no faces along coordinate lines); ``faces`` is a
    non-empty list of :data:`FACE_FAMILIES` without repeats (default
    ``[east, north]``), stored in the order of :data:`FACE_FAMILIES`;
    ``vertical`` is absent (None) or a mapping with exactly one of
    ``depth_bins`` (a name of ``statistics.depth_bins``) and ``variable`` (a
    name of ``statistics.variables``, with ``edges``: at least two finite,
    strictly increasing numbers); ``down`` needs ``vertical.depth_bins``.
    """
    grids = defs["statistics.grids"]
    lonlat = {n: g for n, g in grids.items() if g.kind == "lonlat"}
    ll_names = ", ".join(sorted(lonlat)) or "(no lon-lat grid defined under statistics.grids)"
    gp = f"{p}.grid"
    if "grid" not in raw:
        _fail(gp, "missing (the lon-lat grid whose faces are counted)", ll_names)
    g = raw["grid"]
    if isinstance(g, str) and g in grids and grids[g].kind != "lonlat":
        _fail(gp, "face_transports needs a lon-lat grid: the pixels of a HEALPix grid have no "
                  "faces along coordinate lines", ll_names)
    grid = _ref(g, gp, "grid", lonlat, "statistics.grids")

    fp = f"{p}.faces"
    fvalid = ", ".join(FACE_FAMILIES) + " (a non-empty list, each family once)"
    if "faces" in raw:
        listed = _seq(raw["faces"], fp, fvalid)
        if not listed:
            _fail(fp, "the list is empty", fvalid)
        listed = _known(listed, FACE_FAMILIES, lambda k: fp, "face family")
        if len(set(listed)) != len(listed):
            _fail(fp, f"a family is listed twice in {listed!r}", fvalid)
        faces = tuple(f for f in FACE_FAMILIES if f in listed)
    else:
        faces = ("east", "north")

    vp = f"{p}.vertical"
    vvalid = ("{depth_bins: name}, or {variable: name, edges: [e0, e1, ...]} with the name "
              "listed under statistics.variables or statistics.derived")
    vertical: Optional[Dict[str, Any]] = None
    if "vertical" in raw:
        vraw = _mapping(raw["vertical"], vp, vvalid)
        _check_keys(vraw, vp, ("depth_bins", "variable", "edges"))
        if ("depth_bins" in vraw) == ("variable" in vraw):
            _fail(vp, "vertical takes exactly one of depth_bins and variable", vvalid)
        if "depth_bins" in vraw:
            if "edges" in vraw:
                _fail(vp, "edges go with variable only: depth bins bring their own edges",
                      "{depth_bins: name} without edges, or {variable: name, edges: [...]}")
            vertical = {"depth_bins": _ref(vraw["depth_bins"], f"{vp}.depth_bins",
                                           "depth bins", defs["statistics.depth_bins"],
                                           "statistics.depth_bins")}
        else:
            name = vraw["variable"]
            if not isinstance(name, str) or name not in variables:
                _fail(f"{vp}.variable",
                      f"{name!r} is not a name of statistics.variables or "
                      f"statistics.derived ({_variables_text(variables)})",
                      "a scalar name listed under statistics.variables or "
                      "statistics.derived")
            ep = f"{vp}.edges"
            if "edges" not in vraw:
                _fail(ep, "missing (the bin edges of the variable)", _EDGES_VALID)
            edges = _increasing_numbers(vraw["edges"], ep, "edges", _EDGES_VALID, n_min=2)
            vertical = {"variable": name, "edges": edges}
    if "down" in faces and (vertical is None or "depth_bins" not in vertical):
        _fail(fp, "down needs vertical.depth_bins (the depth edges whose faces are counted)",
              "vertical: {depth_bins: name} beside down, or faces without down")
    return grid, {"faces": faces, "vertical": vertical}


def _pair_separation_options(raw: Mapping[str, Any], p: str) -> Dict[str, Any]:
    """The options of a ``pair_separation`` item."""
    moments = _bool(raw.get("moments", False), f"{p}.moments")
    log = _bool(raw.get("log", False), f"{p}.log")
    ages_days = _ages_days(raw, p) if "ages_days" in raw else ()

    sep_valid = (f"a list of {PAIR_SEPARATION_MIN_EDGES} to {PAIR_SEPARATION_MAX_EDGES} "
                 "finite numbers >= 0, strictly increasing")
    separation_bins_km = (
        _increasing_numbers(raw["separation_bins_km"], f"{p}.separation_bins_km",
                            "edges", sep_valid, n_min=PAIR_SEPARATION_MIN_EDGES,
                            n_max=PAIR_SEPARATION_MAX_EDGES, minimum=0.0)
        if "separation_bins_km" in raw else None)

    scale_valid = (f"a list of {PAIR_SEPARATION_MIN_SCALES} to {PAIR_SEPARATION_MAX_SCALES} "
                   "finite numbers > 0, strictly increasing")
    scales_km = (
        _increasing_numbers(raw["scales_km"], f"{p}.scales_km", "scales", scale_valid,
                            n_min=PAIR_SEPARATION_MIN_SCALES,
                            n_max=PAIR_SEPARATION_MAX_SCALES, minimum=0.0, strict_min=True)
        if "scales_km" in raw else None)

    tau_bins_days: Optional[Tuple[float, ...]] = None
    if "tau_bins_days" in raw:
        if scales_km is None:
            _fail(f"{p}.tau_bins_days", "tau_bins_days needs scales_km",
                  "set scales_km, or remove tau_bins_days")
        tau_valid = (f"a list of {PAIR_SEPARATION_MIN_EDGES} to {PAIR_SEPARATION_MAX_EDGES} "
                     "finite numbers >= 0, strictly increasing")
        tau_bins_days = _increasing_numbers(
            raw["tau_bins_days"], f"{p}.tau_bins_days", "edges", tau_valid,
            n_min=PAIR_SEPARATION_MIN_EDGES, n_max=PAIR_SEPARATION_MAX_EDGES, minimum=0.0)

    if log and scales_km is None:
        _fail(f"{p}.log", "log: true needs scales_km", "set scales_km, or log: false")

    has_age = separation_bins_km is not None or moments
    if not (has_age or scales_km is not None):
        _fail(p, "a pair_separation item needs at least one of separation_bins_km, "
                 "moments, scales_km",
              "separation_bins_km: [...], moments: true, scales_km: [...]")
    if has_age and not ages_days:
        _fail(f"{p}.ages_days", "missing (needed by separation_bins_km and moments)",
              f"a list of 1 to {SNAPSHOT_MAX_AGES} finite numbers > 0, strictly increasing")
    if ages_days and not has_age:
        _fail(f"{p}.ages_days", "ages_days needs separation_bins_km or moments",
              "set separation_bins_km or moments: true, or remove ages_days")

    return {
        "ages_days": ages_days,
        "separation_bins_km": separation_bins_km,
        "moments": moments,
        "scales_km": scales_km,
        "tau_bins_days": tau_bins_days,
        "log": log,
    }


def _parse_item(i: int, v: Any, defs: Dict[str, Mapping[str, Any]],
                cohorts: Optional[CohortSpec], groups: Optional[GroupsSpec],
                classes: Optional[ClassesSpec], config_dir: Path,
                variables: Sequence[str] = (),
                pairs: Optional[PairsSpec] = None) -> ItemSpec:
    p = f"statistics.items[{i}]"
    raw = _mapping(v, p, "a mapping with name, type, by and the references its by keys need")
    types = ", ".join(ITEM_TYPES)
    if "type" not in raw:
        _fail(f"{p}.type", "missing", types)
    typ = raw["type"]
    if not isinstance(typ, str) or typ not in ITEM_TYPES:
        _fail(f"{p}.type", f"unknown item type {typ!r}", types)
    _check_keys(raw, p, _ITEM_KEYS[typ])
    if typ == "pair_separation" and pairs is None:
        _fail(f"{p}.type", "pair_separation needs statistics.pairs",
              f"statistics.pairs: {{max_cluster: m}} ({PAIRS_MIN_CLUSTER} to "
              f"{PAIRS_MAX_CLUSTER}, default {PAIRS_MIN_CLUSTER})")
    if "name" not in raw:
        _fail(f"{p}.name", "missing", _NAME_VALID)
    name = _name(raw["name"], f"{p}.name")

    if typ == "along_path":
        by: List[str] = []
    else:
        valid_by = list(BY_KEYS[typ])
        if "by" not in raw and typ not in ("field_events", "regions", "age_moments",
                                           "pair_separation", "face_transports",
                                           "field_excursions"):
            _fail(f"{p}.by", "missing", ", ".join(valid_by))
        by = _known(_seq(raw.get("by", []), f"{p}.by", "a list of " + ", ".join(valid_by)),
                    valid_by, lambda k: f"{p}.by", "by key", f" for a {typ} item")
        if len(set(by)) != len(by):
            _fail(f"{p}.by", f"a key is listed twice in {by!r}", ", ".join(valid_by))
        if typ == "budget" and "window" not in by:
            _fail(f"{p}.by", "a budget item is by window", ", ".join(valid_by))
        if "cohort" in by and cohorts is None:
            _fail(f"{p}.by", "by: cohort needs statistics.cohorts",
                  "statistics.cohorts: {by: [release_time, release_depth, release_label]}")
        if "class" in by and classes is None:
            _fail(f"{p}.by", "by: class needs statistics.classes",
                  "statistics.classes: {count: K, seed: s}")
        if "group" in by and groups is None:
            _fail(f"{p}.by", "by: group needs statistics.groups",
                  "statistics.groups: {file: path, var: name}")

    # references: a by key that needs a definition requires its reference, and a
    # reference whose key is not in by would be ignored (refused)
    ref_pairs = ([] if typ == "age_moments"
                 else [("depth", "depth_bins", "depth bins", "statistics.depth_bins"),
                       ("window", "window", "window", "statistics.windows"),
                       ("age", "age_bins", "age bins", "statistics.age_bins")])
    if typ in ("counts", "failures", "snapshots", "sums"):
        if "grid" in raw and "labels" in raw:
            _fail(p, "an item takes grid or labels, not both",
                  "grid (with by: cell), labels (with by: label)")
        if "cell" in by and "label" in by:
            _fail(f"{p}.by", "cell and label cannot both split one item",
                  "cell (with grid), label (with labels)")
        ref_pairs = [("cell", "grid", "grid", "statistics.grids"),
                     ("label", "labels", "labels", "statistics.labels")] + ref_pairs
    elif typ in ("field_events", "field_excursions"):
        ref_pairs = [("label", "labels", "labels", "statistics.labels")] + ref_pairs
    refs: Dict[str, Optional[str]] = {}
    for by_key, ref_key, what, section in ref_pairs:
        if ref_key not in _ITEM_KEYS[typ]:
            continue
        defined = defs[section]
        names = ", ".join(sorted(defined)) or f"(none defined under {section})"
        if by_key in by and ref_key not in raw:
            _fail(f"{p}.{ref_key}", f"by: {by_key} needs {ref_key}", names)
        if ref_key in raw and by_key not in by:
            _fail(f"{p}.{ref_key}", f"{ref_key} is given but {by_key!r} is not in by",
                  f"add {by_key} to by, or remove {ref_key}")
        refs[ref_key] = (_ref(raw[ref_key], f"{p}.{ref_key}", what, defined, section)
                         if ref_key in raw else None)

    lname = refs.get("labels")
    if (lname is not None and defs["statistics.labels"][lname].derived is not None
            and typ in ("field_events", "sums", "field_excursions")):
        _fail(f"{p}.labels", f"{typ} does not support derived labels",
              "a gridded label definition")

    options: Dict[str, Any]
    if typ == "counts":
        options = {
            "status": _count_status(raw, p),
            "every_steps": _int(raw.get("every_steps", 1), f"{p}.every_steps", 1),
            "every_steps_origin": (_iso(raw["every_steps_origin"], f"{p}.every_steps_origin")
                                   if "every_steps_origin" in raw else None),
            "min_follow_up_days": (_nonnegative(raw["min_follow_up_days"],
                                                f"{p}.min_follow_up_days")
                                   if "min_follow_up_days" in raw else None),
        }
    elif typ == "failures":
        options = {}
    elif typ == "snapshots":
        options = {"status": _count_status(raw, p, require_alive=True),
                   "ages_days": _ages_days(raw, p)}
        if "per_particle" in raw:
            options["per_particle"] = _bool(raw["per_particle"], f"{p}.per_particle")
    elif typ == "crossings":
        lp = f"{p}.lines"
        lvalid = "{file: path.geojson}, {inline: [{name, coords, depth_range, segment_ids}]}"
        if "lines" not in raw:
            _fail(lp, "missing", lvalid)
        lines = _mapping(raw["lines"], lp, lvalid)
        _check_keys(lines, lp, ("file", "inline"))
        if ("file" in lines) == ("inline" in lines):
            _fail(lp, "lines take exactly one of file and inline", lvalid)
        if "file" in lines:
            line_spec: Dict[str, Any] = {"file": _path(lines["file"], f"{lp}.file", config_dir)}
        else:
            line_spec = {"inline": _parse_inline_lines(lines["inline"], f"{lp}.inline")}
        options = {
            "lines": line_spec,
            "max_piece_km": _positive(raw.get("max_piece_km", 5.0), f"{p}.max_piece_km"),
            "per_particle": _bool(raw.get("per_particle", False), f"{p}.per_particle"),
            "log": _bool(raw.get("log", False), f"{p}.log"),
        }
        if "log_properties" in raw:
            options["log_properties"] = _event_log_properties(raw, p, options["log"], variables)
        if "first_of_set" in raw:
            options["first_of_set"] = _bool(raw["first_of_set"], f"{p}.first_of_set")
    elif typ == "sums":
        options = _sums_options(raw, p, variables, defs["statistics.references"])
    elif typ == "field_events":
        options = _field_events_options(raw, p, by, variables, defs["statistics.fields"],
                                        defs["statistics.grids"])
    elif typ == "field_excursions":
        options = _field_excursions_options(raw, p, by, defs["statistics.fields"],
                                            defs["statistics.grids"])
    elif typ == "regions":
        refs["labels"], options = _regions_options(
            raw, p, defs["statistics.labels"], defs["statistics.age_bins"], variables)
    elif typ == "age_moments":
        options = _age_moments_options(raw, p, by, defs, variables)
    elif typ == "budget":
        options = {
            "every_steps": _int(raw.get("every_steps", 1), f"{p}.every_steps", 1),
            "every_steps_origin": (_iso(raw["every_steps_origin"], f"{p}.every_steps_origin")
                                   if "every_steps_origin" in raw else None),
        }
    elif typ == "along_path":
        options = _along_path_options(raw, p, defs, variables)
    elif typ == "pair_separation":
        options = _pair_separation_options(raw, p)
    elif typ == "face_transports":
        refs["grid"], options = _face_transports_options(raw, p, defs, variables)
    else:  # horizon_crossings
        if "depth" not in raw:
            _fail(f"{p}.depth", "missing (the horizon depth in metres, positive down)",
                  "a finite number > 0")
        area = None
        ap = f"{p}.area"
        avalid = "{labels: name, layer: k}, {boxes: {name: [lon0, lon1, lat0, lat1]}}"
        if "area" in raw:
            a = _mapping(raw["area"], ap, avalid)
            _check_keys(a, ap, ("labels", "layer", "boxes"))
            if ("labels" in a) == ("boxes" in a):
                _fail(ap, "an area takes exactly one of labels and boxes", avalid)
            if "boxes" in a:
                if "layer" in a:
                    _fail(f"{ap}.layer", "layer goes with labels only", avalid)
                area = {"boxes": _boxes(a["boxes"], f"{ap}.boxes")}
            else:
                lname = _ref(a["labels"], f"{ap}.labels", "labels", defs["statistics.labels"],
                             "statistics.labels")
                if defs["statistics.labels"][lname].derived is not None:
                    _fail(f"{ap}.labels", "horizon areas do not support derived labels",
                          "a gridded label definition")
                layer = _int(a["layer"], f"{ap}.layer", 0) if "layer" in a else None
                _single_layer_check(layer, defs["statistics.labels"][lname], f"{ap}.layer")
                area = {"labels": lname, "layer": layer}
        elif "label" in by:
            _fail(ap, "by: label needs area", avalid)
        options = {"depth": _positive(raw["depth"], f"{p}.depth"), "area": area}
        if "log" in raw:
            options["log"] = _bool(raw["log"], f"{p}.log")
        if "log_properties" in raw:
            options["log_properties"] = _event_log_properties(
                raw, p, options.get("log", False), variables)
    if typ != "pair_separation":
        options["weighted"] = _bool(raw.get("weighted", False), f"{p}.weighted")

    return ItemSpec(name=name, type=typ, by=tuple(by), grid=refs.get("grid"),
                    labels=refs.get("labels"), depth_bins=refs.get("depth_bins"),
                    window=refs.get("window"), age_bins=refs.get("age_bins"),
                    options=options)


def _named(raw: Mapping[str, Any], key: str, what: str) -> Dict[str, Any]:
    """The mapping of names under ``statistics.<key>`` (empty when absent)."""
    if key not in raw:
        return {}
    section = _mapping(raw[key], f"statistics.{key}", f"a mapping of names to {what}")
    for name in section:
        _name(name, f"statistics.{key}.{name}")
    return section


def parse_statistics(raw: object, config_dir: Path) -> StatisticsConfig:
    """Parse and strictly validate the ``statistics:`` section.

    Parameters
    ----------
    raw : object
        The section as YAML loaded it.
    config_dir : pathlib.Path
        Directory of the config file; relative paths resolve against it.

    Returns
    -------
    StatisticsConfig

    Raises
    ------
    ValueError
        For an empty section, an unknown key or one not available in this
        version, a wrong type or value, a missing or unknown reference, a
        duplicate item name, a destination that does not end in ``.zarr``, an
        item with ``weighted: true`` without ``statistics.weights`` and
        ``statistics.weights`` without such an item, a scalar of
        ``statistics.variables`` summed by a ``sums`` item without both its
        ``quantum`` and ``max`` under ``statistics.quantities``.  The text
        starts with the dotted path of the key and ends with ``valid: <list>``.
    """
    config_dir = Path(config_dir)
    top = ", ".join(_TOP_KEYS)
    if raw is None or (isinstance(raw, dict) and not raw):
        _fail("statistics", "the section is empty",
              f"a mapping with at least one item under statistics.items (keys: {top})")
    raw = _mapping(raw, "statistics", f"a mapping (keys: {top})")
    _check_keys(raw, "statistics", _TOP_KEYS)

    items_valid = "a non-empty list of items, each with name, type and by"
    if "items" not in raw:
        _fail("statistics.items", "missing", items_valid)
    items_raw = _seq(raw["items"], "statistics.items", items_valid)
    if not items_raw:
        _fail("statistics.items", "the list is empty", items_valid)

    output_path = None
    if "output_path" in raw:
        output_path = _path(raw["output_path"], "statistics.output_path", config_dir)
        if Path(output_path).suffix != ".zarr":
            _fail("statistics.output_path", f"got {raw['output_path']!r}", _ZARR_VALID)
    max_memory_gb = (_positive(raw["max_memory_gb"], "statistics.max_memory_gb")
                     if "max_memory_gb" in raw else 8.0)
    job = _int(raw["job"], "statistics.job", 0) if "job" in raw else 0
    trajectories = (_parse_trajectories(raw["trajectories"]) if "trajectories" in raw
                    else TrajectorySelection("all", None))
    headroom = _parse_headroom(raw["headroom"]) if "headroom" in raw else None
    weights = _parse_weights(raw["weights"]) if "weights" in raw else None

    grids = {n: _parse_grid(n, g, config_dir)
             for n, g in _named(raw, "grids", "grids").items()}
    fields = _parse_fields(raw, grids, config_dir)
    labels = {n: _parse_labels(n, s, grids, fields, config_dir)
              for n, s in _named(raw, "labels", "labels").items()}
    for label in labels.values():
        band = label.derived
        if band is None or band.entry_labels is None:
            continue
        path = f"statistics.labels.{label.name}.derived.entry_labels"
        source = labels[_ref(band.entry_labels, path, "labels", labels, "statistics.labels")]
        if source.derived is not None or source.grid != label.grid:
            _fail(path, f"{source.name!r} must be a gridded label on grid {label.grid!r}",
                  "a gridded label definition on the field grid")
    depth_bins = {n: _edges(e, f"statistics.depth_bins.{n}")
                  for n, e in _named(raw, "depth_bins", "lists of edges").items()}
    age_bins = {n: _parse_age_bins(n, a)
                for n, a in _named(raw, "age_bins", "age bins").items()}
    windows = {n: _parse_window(n, w)
               for n, w in _named(raw, "windows", "windows").items()}
    cohorts = _parse_cohorts(raw["cohorts"], labels) if "cohorts" in raw else None
    groups = _parse_groups(raw["groups"], config_dir) if "groups" in raw else None
    classes = _parse_classes(raw["classes"]) if "classes" in raw else None
    end_record = (_bool(raw["end_record"], "statistics.end_record")
                  if "end_record" in raw else None)
    seed_grid = _parse_seed_grid(raw["seed_grid"]) if "seed_grid" in raw else None
    pairs = _parse_pairs(raw["pairs"]) if "pairs" in raw else None
    variables = _parse_variables(raw["variables"]) if "variables" in raw else ()
    beyond_max = None
    if "beyond_max" in raw:
        beyond_max = raw["beyond_max"]
        if not isinstance(beyond_max, str) or beyond_max not in BEYOND_MAX:
            _fail("statistics.beyond_max", f"got {beyond_max!r}", ", ".join(BEYOND_MAX))
    references = _parse_references(raw, grids, depth_bins, config_dir)
    derived = _parse_derived(raw["derived"], variables, fields) if "derived" in raw else {}
    # a derived scalar is taken wherever a scalar of statistics.variables is; it
    # is never read from the dataset (the read set stays statistics.variables)
    scalars = variables + tuple(derived)

    defs: Dict[str, Mapping[str, Any]] = {
        "statistics.grids": grids, "statistics.labels": labels,
        "statistics.depth_bins": depth_bins, "statistics.age_bins": age_bins,
        "statistics.windows": windows, "statistics.fields": fields,
        "statistics.references": references,
    }
    items: List[ItemSpec] = []
    first: Dict[str, int] = {}
    for i, item_raw in enumerate(items_raw):
        item = _parse_item(i, item_raw, defs, cohorts, groups, classes, config_dir, scalars,
                           pairs)
        if item.name in first:
            _fail(f"statistics.items[{i}].name",
                  f"duplicate item name {item.name!r} (also statistics.items[{first[item.name]}])",
                  "a name used by one item only")
        first[item.name] = i
        items.append(item)

    field_quantities: List[str] = []
    for it in items:
        if it.type == "age_moments":
            for key in ("across", "along"):
                fname = it.options[key]
                if fname is not None and fname not in field_quantities:
                    field_quantities.append(fname)
    quantities = (_parse_quantities(raw["quantities"], scalars, field_quantities)
                  if "quantities" in raw else {})

    # weights and weighted items go together: a weighted item without weights has
    # nothing to add, and weights without a weighted item would be ignored
    weighted = [i for i, it in enumerate(items) if it.options.get("weighted", False)]
    if weighted and weights is None:
        _fail(f"statistics.items[{weighted[0]}].weighted",
              "weighted: true needs statistics.weights",
              "statistics.weights: {quantum: q, units: text}, or weighted: false")
    if weights is not None and not weighted:
        _fail("statistics.weights", "no item has weighted: true",
              "weighted: true on an item, or remove statistics.weights")
    # an item that adds a particle's weight when an interval closes has no single
    # weight to add when the weight changes during the interval
    if weights is not None and weights.property is not None:
        for i in weighted:
            if items[i].type in INTERVAL_ITEMS:
                _fail(f"statistics.items[{i}] ({items[i].type})",
                      "weighted: true with a weight that changes during the run "
                      "(statistics.weights.property) is not defined for an item that books an "
                      "interval at its end",
                      "weighted: false, or a weight from the seed file (statistics.weights "
                      "without property)")

    # a scalar or field enters fixed-point sums only with both its quantum and max
    for i, it in enumerate(items):
        if it.type == "sums":
            for q in it.options["quantities"]:
                spec = quantities.get(q)
                if q in scalars and (spec is None or spec.quantum is None or spec.max is None):
                    _fail(f"statistics.quantities.{q}",
                          f"{q} enters the fixed-point sums of statistics.items[{i}], which need "
                          "its quantum and max",
                          f"statistics.quantities: {{{q}: {{quantum: q, max: m}}}} with both keys")
                base = delta_parent(q, scalars)
                spec = quantities.get(base) if base is not None else None
                if base in scalars and (spec is None or spec.quantum is None or spec.max is None):
                    _fail(f"statistics.quantities.{base}",
                          f"{q} enters the fixed-point sums of statistics.items[{i}], which need "
                          f"the quantum and max of {base}",
                          f"statistics.quantities: {{{base}: {{quantum: q, max: m}}}} with both "
                          "keys")
        elif it.type == "field_events" and it.options.get("change_sums"):
            for prop in it.options["log_properties"]:
                spec = quantities.get(prop)
                if prop in scalars and (spec is None or spec.quantum is None or spec.max is None):
                    _fail(f"statistics.items[{i}].change_sums",
                          f"change_sums property {prop} is not a quantity with quantum and max",
                          f"statistics.quantities: {{{prop}: {{quantum: q, max: m}}}} with both "
                          "keys, or a log_properties list without it")
        elif it.type == "age_moments":
            for key in ("across", "along"):
                fname = it.options[key]
                if fname is None:
                    continue
                spec = quantities.get(fname)
                if spec is None or spec.quantum is None or spec.max is None:
                    _fail(f"statistics.quantities.{fname}",
                          f"{fname} enters the fixed-point sums of statistics.items[{i}], which "
                          "need its quantum and max",
                          f"statistics.quantities: {{{fname}: {{quantum: q, max: m}}}} with both keys")

    return StatisticsConfig(
        output_path=output_path, max_memory_gb=max_memory_gb, job=job,
        trajectories=trajectories, grids=grids, labels=labels, depth_bins=depth_bins,
        age_bins=age_bins, headroom=headroom, windows=windows, cohorts=cohorts,
        items=tuple(items), weights=weights, variables=variables, quantities=quantities,
        beyond_max=beyond_max, fields=fields, references=references, groups=groups,
        classes=classes, end_record=end_record, seed_grid=seed_grid, pairs=pairs,
        derived=derived)


def check_label_per_entry(n_layers: int, n_entries: int, label_name: str, field_name: str,
                          path: str) -> None:
    """Refuse ``label_per_entry: true`` when the label layers do not match the field entries.

    Parameters
    ----------
    n_layers : int
        Number of layers of ``labels``.
    n_entries : int
        Number of entries of ``field``.
    label_name, field_name : str
        Names of the label and field definitions.
    path : str
        Dotted item path (``statistics.items[i]``).

    Raises
    ------
    ValueError
        ``n_layers != n_entries`` (names both numbers).
    """
    nl, ne = int(n_layers), int(n_entries)
    if nl != ne:
        l_word = "layer" if nl == 1 else "layers"
        e_word = "entry" if ne == 1 else "entries"
        _fail(f"{path}.label_per_entry",
              f"labels {label_name!r} has {nl} {l_word}, but field {field_name!r} has {ne} "
              f"{e_word}",
              f"a label definition with {ne} layers (one per field entry), or "
              "label_per_entry: false")


def band_label_size(label: LabelsSpec, n_entries: int, *,
                    source_layers: Optional[int] = None,
                    source_count: Optional[int] = None) -> Optional[int]:
    """Validate a band label's layer count and size its int32 label axis.

    The label axis can be unknown in metadata when it depends on file values.
    """
    band = label.derived
    path = f"statistics.labels.{label.name}.derived"
    if source_layers is not None and source_layers != n_entries:
        word = "layer" if source_layers == 1 else "layers"
        entries = "entry" if n_entries == 1 else "entries"
        _fail(f"{path}.entry_labels",
              f"labels {band.entry_labels!r} has {source_layers} {word}, "
              f"but field {band.field!r} has {n_entries} {entries}",
              "one label layer per field entry")
    if band.combine == "side":
        return 2
    size = n_entries if band.entry_labels is None else source_count
    if size is None:
        return None
    if band.combine == "2*label+side":
        size *= 2
    if size > 2**31 - 1:
        _fail(path, f"the derived label count is {size}", "a count that fits in int32")
    return size


def check_along_across(n_along: int, n_across: int, along_name: str, across_name: str,
                       item_name: str) -> None:
    """Refuse an ``age_moments`` item whose ``along`` and ``across`` fields differ in entries.

    Parameters
    ----------
    n_along, n_across : int
        Number of field entries in ``along`` and ``across``.
    along_name, across_name : str
        Configured names of the two fields.
    item_name : str
        Name of the ``age_moments`` item.

    Raises
    ------
    ValueError
        ``n_along != n_across`` (names both fields and entry counts).
    """
    m, n = int(n_along), int(n_across)
    if m != n:
        raise ValueError(
            f"statistics item {item_name!r}: along: the field {along_name!r} has "
            f"{m} entries, the across field {across_name!r} has {n} entries; "
            "valid: two fields with the same field dim")


def store_format(stats: StatisticsConfig) -> int:
    """The ``kelp_statistics_format`` of the stores of a parsed section.

    2 when the section sets one of ``variables``, ``quantities``,
    ``beyond_max``, ``fields``, ``references``, ``groups``, ``classes``,
    ``end_record``, ``seed_grid``, ``pairs``, ``derived``, sets
    ``trajectories`` to a hash sample, has an item of type ``sums``,
    ``field_events``, ``regions``, ``age_moments``, ``budget``,
    ``along_path``, ``pair_separation``, ``face_transports`` or
    ``field_excursions``, an item with ``group`` or ``class`` in ``by``, a
    ``crossings`` item with ``log_properties`` or ``first_of_set`` (``true``
    or ``false``: the key is set), a ``horizon_crossings`` item with ``log`` or
    ``log_properties``, or a ``snapshots`` item with ``per_particle``; else
    :data:`STATISTICS_FORMAT` (1), so a section without these keys writes the
    stores it always wrote.

    Parameters
    ----------
    stats : StatisticsConfig
        The parsed section.

    Returns
    -------
    int
        1 or 2.
    """
    if (stats.variables or stats.quantities or stats.beyond_max is not None or stats.fields
            or stats.references or stats.groups is not None
            or stats.classes is not None or stats.end_record is not None
            or stats.seed_grid is not None or stats.pairs is not None
            or stats.trajectories.kind == "sample" or stats.derived):
        return 2
    for it in stats.items:
        if it.type in ("sums", "field_events", "regions", "age_moments",
                       "budget", "along_path", "pair_separation", "face_transports",
                       "field_excursions"):
            return 2
        if "group" in it.by or "class" in it.by:
            return 2
        if it.type == "crossings" and ("log_properties" in it.options
                                       or "first_of_set" in it.options):
            return 2
        if it.type == "horizon_crossings" and ("log" in it.options
                                               or "log_properties" in it.options):
            return 2
        if it.type == "snapshots" and "per_particle" in it.options:
            return 2
    return STATISTICS_FORMAT


def added_read_vars(config) -> List[str]:
    """The names of ``statistics.variables`` the run does not read already.

    A run reads ``mode.sample_vars`` and, with beaching enabled, the
    ``beaching.dry_mask_var``; the statistics add the names of
    ``statistics.variables`` that are not among them, in their listed order.

    Parameters
    ----------
    config : AppConfig
        The run configuration (``statistics`` may be None).

    Returns
    -------
    list of str
        Empty without a statistics section or without ``variables``.
    """
    stats = getattr(config, "statistics", None)
    if stats is None or not stats.variables:
        return []
    read = list(getattr(config.mode, "sample_vars", None) or [])
    beach = getattr(config.numerics, "beaching", None)
    if beach is not None and beach.enabled and beach.dry_mask_var:
        read.append(beach.dry_mask_var)
    return [name for name in stats.variables if name not in read]


# ---------------------------------------------------------------------------
# Destinations
# ---------------------------------------------------------------------------

def resolve_destination(stats: StatisticsConfig, trajectory_path: Optional[str],
                        realization: int, num_runs: int) -> str:
    """The statistics store of one realization.

    ``statistics.output_path`` when set (with ``num_runs > 1`` its stem gets
    ``_r<realization>``, like the trajectory files); else
    ``<trajectory stem>_stats.zarr`` beside the trajectory file.

    Parameters
    ----------
    stats : StatisticsConfig
    trajectory_path : str or None
        This realization's own trajectory file as the run forms it: with
        ``num_runs > 1`` it already carries its ``_r<realization>`` suffix, so the
        default store inherits it (``out_r1.nc`` -> ``out_r1_stats.zarr``).
    realization : int
        0-based realization index.
    num_runs : int
        Number of realizations of the run.

    Raises
    ------
    ValueError
        Without ``statistics.output_path`` and without a trajectory path.
    """
    if num_runs < 1 or not 0 <= realization < num_runs:
        raise ValueError(f"resolve_destination: realization {realization} of num_runs "
                         f"{num_runs}; valid: 0 <= realization < num_runs")
    if stats.output_path:
        p = Path(stats.output_path)
        dest = str(p.with_stem(f"{p.stem}_r{realization}")) if num_runs > 1 else str(p)
    else:
        if not trajectory_path:
            _fail("statistics.output_path",
                  "required when the run has no trajectory output path (data.output_path or "
                  "the output argument)", _ZARR_VALID)
        t = Path(trajectory_path)
        dest = str(t.with_name(f"{t.stem}_stats.zarr"))
    if Path(dest).suffix != ".zarr":
        _fail("statistics.output_path", f"got {dest!r}", _ZARR_VALID)
    return dest


def _is_zarr_dir(path: str) -> bool:
    # the trajectory writer writes Zarr for a .zarr suffix in any case
    return Path(path).suffix.lower() == ".zarr"


def check_destinations(stats: StatisticsConfig, trajectory_paths: Sequence[Optional[str]], *,
                       checkpointing: bool) -> List[Destinations]:
    """Build and check the files of every realization.

    Parameters
    ----------
    stats : StatisticsConfig
    trajectory_paths : sequence of str or None
        One entry per realization: the trajectory file as the run resolved it
        (a command-line override included, the ``_r<N>`` suffix of a
        multi-realization run included), ``None`` without one.
    checkpointing : bool
        Whether the run writes checkpoints (then each realization has a
        standalone statistics restart file ``<store without .zarr>_restart.nc``).

    Returns
    -------
    list of Destinations
        One per realization; ``trajectory`` is ``None`` under
        ``trajectories: none`` or without a path.

    Raises
    ------
    ValueError
        When two of the paths of all realizations together are the same path,
        or a path lies inside another one (inside a ``.zarr`` destination,
        which the run replaces, or below a trajectory file).  Paths are
        compared as the file system resolves them (``os.path.realpath``: a
        symbolic link in any existing part of a path is followed), so a
        destination named through a linked directory is the destination it
        reaches; the message names both paths as given and what each is.
    """
    paths = list(trajectory_paths)
    n = len(paths)
    if n < 1:
        raise ValueError("check_destinations: no realization; valid: one trajectory path "
                         "(or None) per realization")
    out: List[Destinations] = []
    entries: List[Tuple[str, str, str]] = []           # (resolved, as given, what)

    def add(p: str, what: str) -> None:
        entries.append((os.path.realpath(p), p, what))

    for i, tp in enumerate(paths):
        store = resolve_destination(stats, tp, i, n)
        restart = store[: -len(".zarr")] + "_restart.nc" if checkpointing else None
        trajectory = tp if (tp and stats.trajectories.kind != "none") else None
        out.append(Destinations(trajectory=trajectory, store=store, restart=restart))
        tag = f"realization {i} " if n > 1 else ""
        if trajectory is not None:
            add(trajectory, f"{tag}trajectory file")
        add(store, f"{tag}statistics store")
        if restart is not None:
            add(restart, f"{tag}statistics restart file")

    valid = ("distinct paths for every trajectory file, statistics store and statistics "
             "restart file of every realization, none inside another one (set "
             "statistics.output_path or the trajectory output path)")

    def resolved(rp: str, given: str) -> str:
        return "" if rp == os.path.normpath(os.path.abspath(given)) else f" (resolves to {rp!r})"

    for a in range(len(entries)):
        for b in range(a + 1, len(entries)):
            na, pa, wa = entries[a]
            nb, pb, wb = entries[b]
            if na == nb:
                _fail("statistics.output_path",
                      f"the {wa} {pa!r} and the {wb} {pb!r} are the same path"
                      f"{resolved(na, pa) or resolved(nb, pb)}", valid)
            for (ni, pi, wi), (no, po, wo) in (((na, pa, wa), (nb, pb, wb)),
                                               ((nb, pb, wb), (na, pa, wa))):
                if ni.startswith(no.rstrip(os.sep) + os.sep):
                    what = ("which the run replaces" if _is_zarr_dir(no)
                            else "a file the run writes")
                    _fail("statistics.output_path",
                          f"the {wi} {pi!r}{resolved(ni, pi)} lies inside the {wo} "
                          f"{po!r}{resolved(no, po)}, {what}", valid)
    return out


# ---------------------------------------------------------------------------
# Memory estimate (staged) and the ``kelp info`` lines
# ---------------------------------------------------------------------------

#: Bytes of one particle's pre-step state the loop keeps for the statistics
#: (``prev_state``: lon, lat, z, status ...), listed for honesty.
_PREV_STATE_BYTES = 32
#: Bytes per particle of the rotation scratch (two geographic positions).
_ROTATION_SCRATCH_BYTES = 48
#: Bytes per particle of a ``snapshots`` item's pass over every particle in a
#: step (``items.Snapshots.update``): the age in steps (int64), the index of the
#: age (int64), the steps of those indices (int64) and their match (bool).
_SNAPSHOT_SCRATCH_BYTES = 8 + 8 + 8 + 1
#: Bytes per particle of a weighted item's step scratch (the gathered int64
#: ``q_p`` of the contributing particles) and of the run's ``q_p`` itself.
_WEIGHT_BYTES = 8
#: Bytes per particle of the per-particle int32 group index (``statistics.groups``).
_GROUP_BYTES = 4
#: Bytes per particle of the per-particle uint8 hash class (``statistics.classes``).
_CLASS_BYTES = 1
#: Bytes per piece of a line set (coordinates, ids, the turns beside the
#: coordinates, hash entries), measured on a meridian.
_PIECE_BYTES = 116
#: Default rows of an event stream before it writes a part (the store's flush size).
_FLUSH_ROWS = 1_000_000


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for x in shape:                 # Python integers: no wrap
        out *= int(x)
    return out


def _lonlat_sizes(spec: GridSpec) -> Tuple[int, int, bool]:
    """``(nlon, nlat, full_turn)`` of a lon-lat grid as the run builds it.

    The grid is built from its edges (only its coordinates are read), so the
    full turn is the run's own classification of the generated edges,
    :attr:`~kelp.statistics.grids.LonLatGrid.full_turn`, never one of the
    configured ``stop``.
    """
    from .grids import build_grid
    grid = build_grid(spec)
    return int(grid.nlon), int(grid.nlat), bool(grid.full_turn)


def item_bins(primary: Any, shapes: Mapping[str, Tuple[Sequence[str], Sequence[int]]]
              ) -> Tuple[int, str]:
    """The bins of an item for the run's summary and ``kelp info``.

    Parameters
    ----------
    primary : str, tuple of str or None
        The item's ``primary_array``: one array name, or a tuple of names
        whose elements together are the bins (a ``face_transports`` item: its
        listed face families; ``outside`` and the weight twins are not bins).
    shapes : mapping
        ``name -> (dims, shape)`` of the item's dense arrays.

    Returns
    -------
    (int, str)
        The bins, and for a tuple of more than one array the counts per array
        as text, `` (east 259200, north 260640)``; else ``""``.  An array name
        not among ``shapes`` counts the elements of every array.
    """
    if isinstance(primary, tuple):
        counts = [(a, _prod(shapes[a][1])) for a in primary]
        total = sum(c for _a, c in counts)
        parts = (" (" + ", ".join(f"{a} {c}" for a, c in counts) + ")"
                 if len(counts) > 1 else "")
        return total, parts
    if primary in shapes:
        return _prod(shapes[primary][1]), ""
    return sum(_prod(s) for _d, s in shapes.values()), ""


def memory_estimate(stats: StatisticsConfig, *, n_particles: int,
                    shapes: Mapping[str, Mapping[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]],
                    n_generations: int, inputs_bytes: int,
                    state_bytes: Optional[Mapping[str, int]] = None,
                    row_bytes: Optional[Mapping[str, int]] = None, rotated: bool = False,
                    flush_rows: int = _FLUSH_ROWS,
                    scratch_bytes: Optional[Mapping[str, int]] = None,
                    sampler_bytes: int = 0,
                    variable_bytes: int = 0,
                    set_state_bytes: int = 0,
                    class_bytes: int = 0,
                    pair_bytes: int = 0) -> List[Tuple[str, int]]:
    """The memory of one realization's statistics, part by part.

    Parameters
    ----------
    stats : StatisticsConfig
    n_particles : int
        The realization's particles ``P``.
    shapes : mapping
        Item name -> dense array name -> ``(dims, shape)`` (``Statistic.shapes``).
    n_generations : int
        Generations the store will write (checkpoints plus the final one).
    inputs_bytes : int
        The decoded inputs, shared by every realization.
    state_bytes : mapping, optional
        Item name -> its per-particle state (``Statistic.state_bytes(P)``).
    row_bytes : mapping, optional
        Item name -> bytes of one event row (items that log rows only).
    rotated : bool
        Rotated mesh: the geographic conversion of both positions per step.
    flush_rows : int
        Rows an event stream buffers before it writes a part.
    scratch_bytes : mapping, optional
        Item name -> transient scratch bytes (``Statistic.scratch_bytes(P)``),
        joined into ``scratch`` and never checkpointed.
    sampler_bytes : int
        Endpoint sampler scratch (``8 * n_quantities * P * 2``); listed as
        ``"sampler scratch"`` only when non-zero.
    variable_bytes : int
        Resident snapshots added by ``statistics.variables`` (``2 *`` one
        snapshot per added scalar); listed as ``"resident snapshots"`` only
        when non-zero.
    set_state_bytes : int
        Set-level checkpointed per-particle state (the end record:
        ``SetRecords.state_bytes``); joins ``"particle state"`` and
        ``"checkpoint copies"``.
    class_bytes : int
        Per-particle hash-class array (``1 * P`` when ``statistics.classes``
        is set); joins ``"particle state"`` only (never checkpointed).
    pair_bytes : int
        The pair index of ``statistics.pairs`` (the arrays ``a`` and ``b``,
        ``16 *`` the number of pairs; formed again by every leg, never
        checkpointed); listed as ``"pair index"`` only when non-zero.

    Returns
    -------
    list of (str, int)
        In this order: ``inputs``; ``<item>.<array>`` for every dense array
        (``product(shape) * 8``; a weighted item's twins are listed in
        ``shapes``); ``scratch`` (``P * 48`` when rotated, plus
        ``P * (8 + 4 * k)`` per item, ``k`` its number of ``by`` keys times
        its label layers, plus ``P * 25`` per ``snapshots`` item (its pass over
        every particle), ``P * 8`` per item with ``weighted: true`` (the
        gathered ``q_p``) and any item ``scratch_bytes``); ``prev_state``
        (``P * 32``, already held by the loop); ``event buffers``
        (``flush_rows`` rows per stream); ``particle state`` (the items' state,
        set-level checkpointed state, the release steps ``8 * P``, with cohorts
        ``4 * P``, with ``statistics.weights`` the ``q_p``, ``8 * P``, with
        ``statistics.groups`` the per-particle group index, ``4 * P``, and with
        ``statistics.classes`` the per-particle class array, ``1 * P``);
        ``checkpoint copies`` (one copy of the particle state without the
        ``q_p``, the group index and the class array, which are formed again by
        every leg and never written to a checkpoint, and one of the dense
        snapshot);
        ``sampler scratch`` (when non-zero); ``resident snapshots`` (when
        non-zero); ``pair index`` (when non-zero); ``parallel partials`` (fixed ceiling across threads when
        any item can allocate per-thread partial buffers).  Then ``total``, the sum of every entry
        before it, and ``write volume`` = the dense snapshot times
        ``n_generations`` (bytes written, not memory).
    """
    p = int(n_particles)
    state_bytes = dict(state_bytes or {})
    row_bytes = dict(row_bytes or {})
    scratch_bytes = dict(scratch_bytes or {})
    parts: List[Tuple[str, int]] = [("inputs", int(inputs_bytes))]
    snapshot = 0
    by_name = {it.name: it for it in stats.items}
    scratch = _ROTATION_SCRATCH_BYTES * p if rotated else 0
    for name, arrays in shapes.items():
        layers = 1
        for arr, (dims, shape) in arrays.items():
            b = _prod(shape) * 8
            snapshot += b
            parts.append((f"{name}.{arr}", b))
            if "layer" in dims:
                layers = max(layers, int(shape[list(dims).index("layer")]))
        it = by_name.get(name)
        k = (len(it.by) if it is not None else 1) * layers
        scratch += p * (8 + 4 * k)
        if it is not None and it.type == "snapshots":
            scratch += _SNAPSHOT_SCRATCH_BYTES * p
        if it is not None and it.options.get("weighted", False):
            scratch += _WEIGHT_BYTES * p
    scratch += sum(int(v) for v in scratch_bytes.values())
    parts.append(("scratch", scratch))
    parts.append(("prev_state", _PREV_STATE_BYTES * p))
    parts.append(("event buffers", int(flush_rows) * sum(int(v) for v in row_bytes.values())))
    checkpointed = (sum(int(v) for v in state_bytes.values()) + int(set_state_bytes) + 8 * p
                    + (4 * p if stats.cohorts is not None else 0))
    q_bytes = _WEIGHT_BYTES * p if stats.weights is not None else 0
    g_bytes = _GROUP_BYTES * p if stats.groups is not None else 0
    c_bytes = (int(class_bytes) if int(class_bytes)
               else (_CLASS_BYTES * p if stats.classes is not None else 0))
    parts.append(("particle state", checkpointed + q_bytes + g_bytes + c_bytes))
    parts.append(("checkpoint copies", checkpointed + snapshot))
    if int(sampler_bytes):
        parts.append(("sampler scratch", int(sampler_bytes)))
    if int(variable_bytes):
        parts.append(("resident snapshots", int(variable_bytes)))
    if int(pair_bytes):
        parts.append(("pair index", int(pair_bytes)))
    from .base import PARTIAL_MAX_TOTAL_BYTES, _SCATTER_PARALLEL_MIN_N
    has_direct_partials = any(it.type in ("sums", "age_moments") for it in stats.items)
    if stats.items and (p >= _SCATTER_PARALLEL_MIN_N or (p > 0 and has_direct_partials)):
        parts.append(("parallel partials", int(PARTIAL_MAX_TOTAL_BYTES)))
    parts.append(("total", sum(v for _, v in parts)))
    parts.append(("write volume", snapshot * max(int(n_generations), 0)))
    return parts


def format_bytes(n: int) -> str:
    """``n`` bytes in B, KiB, MiB or GiB (one decimal place above 1 KiB)."""
    n = int(n)
    for unit, size in (("GiB", 2 ** 30), ("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{n} B"


def _wrap180(x: float) -> float:
    """The arithmetic of ``grids.wrap180`` on one float."""
    r = math.fmod(x, 360.0)
    return r - 360.0 * (r > 180.0) + 360.0 * (r <= -180.0)


def _line_counts(spec: Mapping[str, Any], max_piece_km: float,
                 polylines: Optional[List[Dict[str, Any]]] = None) -> Tuple[int, int, int]:
    """``(n_lines, n_segments, n_pieces)`` of a crossings item's lines, without
    building the line set (the densifying rule of ``lines.build_line_set``,
    ``lines.edge_piece_count``); a line of one edge round the whole Earth is refused as there.
    ``polylines``: the lines of ``spec`` where they are loaded already."""
    from .lines import edge_piece_count, load_lines, refuse_whole_turns

    n_pieces = n_segments = 0
    if polylines is None:
        polylines = load_lines(dict(spec))
    for line in polylines:
        coords = line["coords"]
        refuse_whole_turns(line["name"], coords)
        nv = len(coords)
        ids = line.get("segment_ids")
        n_segments = max(n_segments, (int(max(ids)) if ids is not None else nv - 2) + 1)
        for e in range(nv - 1):
            xa, ya = float(coords[e][0]), float(coords[e][1])
            xb, yb = float(coords[e + 1][0]), float(coords[e + 1][1])
            n_pieces += edge_piece_count(_wrap180(xb - xa), ya, yb, float(max_piece_km))
    return len(polylines), n_segments, n_pieces


def _healpix_box_cells(nside: int, box: Sequence[float]) -> int:
    """About how many NEST pixels have their centre in ``box`` (equal-area pixels:
    the box's share of the sphere)."""
    lon0, lon1, lat0, lat1 = (float(v) for v in box)
    width = ((lon1 - lon0) % 360.0) or 360.0
    frac = (width / 360.0) * (math.sin(math.radians(lat1)) - math.sin(math.radians(lat0))) / 2.0
    return max(1, int(math.ceil(12 * nside * nside * frac)))


@dataclass
class _InputsMeta:
    """What the inputs' metadata say, before any of them is decoded."""
    cells: Dict[str, Tuple[int, bool]] = field(default_factory=dict)    # grid -> (n, exact)
    lonlat: Dict[str, Tuple[int, int, bool]] = field(default_factory=dict)  # (nlon, nlat, full turn)
    layers: Dict[str, int] = field(default_factory=dict)                # labels -> layers
    n_labels: Dict[str, Optional[int]] = field(default_factory=dict)    # None: in the file
    names: Dict[str, Optional[List[str]]] = field(default_factory=dict)
    lines: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    fields: Dict[str, Tuple[int, str, str]] = field(default_factory=dict)    # entries, kind, grid
    references: Dict[str, int] = field(default_factory=dict)                 # -> layers
    field_info: Dict[str, Tuple[Tuple[int, ...], str, int]] = field(default_factory=dict)
    reference_info: Dict[str, Tuple[Tuple[int, ...], int]] = field(default_factory=dict)
    parts: List[Tuple[str, int]] = field(default_factory=list)
    short_way: Optional[str] = None     # what lines.short_way_text tells about the section lines


def _check_grid(spec: GridSpec) -> Any:
    """The grid a field or reference file is checked against without decoding
    anything large: a lon-lat grid is built; a HEALPix grid is described by its
    name and ``nside`` (the file holds all ``12 * nside**2`` pixels, with or
    without a box, so the box is not resolved here)."""
    if spec.kind == "healpix":
        from types import SimpleNamespace
        npix = 12 * int(spec.nside) ** 2
        return SimpleNamespace(kind="healpix", name=spec.name, nside=int(spec.nside),
                               n_cells=npix, box=None)
    from .grids import build_grid
    return build_grid(spec)


def _inputs_meta(stats: StatisticsConfig) -> _InputsMeta:
    """Stage 1 of the memory estimate: the decoded inputs from metadata only.

    A grid's cells from its definition (a lon-lat file: the lengths of its
    coordinates; a HEALPix box: the box's share of the pixels, plus the
    pixel lookup ``12 * nside**2 * 4``); labels ``layers * cells * 4`` (the
    layers of a label file from its metadata; boxes and polygons: one); line
    pieces ``116 * n_pieces`` after densifying; a field ``entries * cells *``
    the bytes of its decoded float type; a reference ``2 * layers * cells *
    4`` (two int32 components).  The dims and coordinates of a field or
    reference file are checked as its loader checks them.  No label, field
    or reference value is read.
    """
    meta = _InputsMeta()
    for name, g in stats.grids.items():
        nbytes = 0
        if g.kind == "healpix":
            npix = 12 * int(g.nside) ** 2
            if g.box is None:
                meta.cells[name] = (npix, True)
            else:
                n = _healpix_box_cells(int(g.nside), g.box)
                meta.cells[name] = (n, False)
                nbytes = 4 * npix + 8 * n
        else:
            if g.file is not None:
                import xarray as xr
                with xr.open_dataset(g.file, decode_times=False, mask_and_scale=False) as ds:
                    nlon, nlat = int(ds["lon"].size), int(ds["lat"].size)
            else:
                nlon = int(round((g.lon[1] - g.lon[0]) / g.lon[2]))
                nlat = int(round((g.lat[1] - g.lat[0]) / g.lat[2]))
            meta.cells[name] = (nlon * nlat, True)
            meta.lonlat[name] = _lonlat_sizes(g)
            nbytes = 8 * (nlon + nlat + 2)
        meta.parts.append((f"grids.{name}", nbytes))
    for name, s in stats.labels.items():
        if s.derived is not None:
            continue
        layers, n_labels, names = 1, None, None
        if s.file is not None:
            import xarray as xr
            with xr.open_dataset(s.file, decode_times=False, mask_and_scale=False) as ds:
                if s.var in ds.variables and "layer" in ds[s.var].dims:
                    layers = int(ds[s.var].sizes["layer"])
        elif s.boxes is not None:
            names = [n for n, _ in s.boxes]
            n_labels = len(names)
        else:
            with open(s.polygons) as fh:
                feats = json.load(fh).get("features") or []
            names = [str((f.get("properties") or {}).get("name")) for f in feats]
            n_labels = len(names)
        meta.layers[name], meta.n_labels[name], meta.names[name] = layers, n_labels, names
        cells = meta.cells[s.grid][0]
        meta.parts.append((f"labels.{name}", 4 * layers * cells))
    crossings = [it for it in stats.items if it.type == "crossings"]
    if crossings:
        from .lines import load_lines, short_way_text

        lines_of = {it.name: load_lines(dict(it.options["lines"])) for it in crossings}
        for it in crossings:
            counts = _line_counts(it.options["lines"], float(it.options["max_piece_km"]), lines_of[it.name])
            meta.lines[it.name] = counts
            meta.parts.append((f"lines.{it.name}", _PIECE_BYTES * counts[2]))
        meta.short_way = short_way_text(lines_of)
    if stats.fields or stats.references:
        from .fields import field_shape, reference_shape
        from .grids import DepthBins

        checked: Dict[str, Any] = {}

        def grid_of(name: str) -> Any:
            if name not in checked:
                checked[name] = _check_grid(stats.grids[name])
            return checked[name]

        for name, f in stats.fields.items():
            g = grid_of(f.grid)
            n_entries, gshape, dtype = field_shape(f, g)
            meta.fields[name] = (n_entries, g.kind, f.grid)
            nbytes = n_entries * meta.cells[f.grid][0] * dtype.itemsize
            fshape = ((n_entries,) + tuple(gshape) if g.kind == "lonlat"
                      else (n_entries, meta.cells[f.grid][0]))
            meta.field_info[name] = (fshape, str(dtype), nbytes)
            meta.parts.append((f"fields.{name}", nbytes))
        for name, r in stats.references.items():
            g = grid_of(r.grid)
            bins = (None if r.depth_bins is None
                    else DepthBins(r.depth_bins, stats.depth_bins[r.depth_bins]))
            n_layers, gshape = reference_shape(r, g, bins)
            meta.references[name] = n_layers
            nbytes = 2 * 4 * n_layers * meta.cells[r.grid][0]
            rshape = ((2, n_layers) + tuple(gshape) if g.kind == "lonlat"
                      else (2, n_layers, meta.cells[r.grid][0]))
            meta.reference_info[name] = (rshape, nbytes)
            meta.parts.append((f"references.{name}", nbytes))
    for name, spec in stats.labels.items():
        band = spec.derived
        if band is not None:
            entries = meta.fields[band.field][0]
            meta.layers[name] = entries
            meta.names[name] = None
            meta.n_labels[name] = band_label_size(
                spec, entries, source_layers=meta.layers.get(band.entry_labels),
                source_count=meta.n_labels.get(band.entry_labels),
            )
    return meta


def inputs_estimate(stats: StatisticsConfig) -> List[Tuple[str, int]]:
    """Stage 1 of the memory estimate: ``(input, bytes)`` of every decoded input,
    from metadata only (see :func:`_inputs_meta`); no label, field or reference
    value is read."""
    return list(_inputs_meta(stats).parts)


def _info_steps(config, ds) -> Tuple[Optional[int], Optional[float]]:
    """``(n_steps, dt)`` of a configured run as ``run_tracking`` resolves them
    (``None`` when unknown).

    The step: ``numerics.dt``, else the run's auto-detection from the time
    axis by the run's own helpers (the time averaging with its midpoint shift,
    ``numerics.file_dt``, the median record spacing).  The step count: with
    ``time.start_date`` by :func:`~kelp.core.config.resolve_n_steps`
    (``time.duration_days`` before ``time.n_steps``), else by
    :func:`~kelp.core.config.resolve_time_params` (``time.n_steps``, else
    ``time.end_time_idx - time.start_time_idx``)."""
    from ..core.config import resolve_n_steps, resolve_time_params

    dt = config.numerics.dt
    if dt is None:
        try:
            from ..readers import (declared_window, extract_time_info, resolved_time_averaging,
                                   run_auto_dt, run_record_axis)
            time_avg, _assumed = resolved_time_averaging(config)
            times, file_dt = extract_time_info(ds) if ds is not None else (None, None)
            n_time = int(ds.sizes["time"]) if ds is not None else 0
            times, file_dt = run_record_axis(times, file_dt, n_time,
                                             time_averaging=time_avg,
                                             file_dt=config.numerics.file_dt,
                                             window=None if ds is None else declared_window(ds))
            dt = run_auto_dt(file_dt, times)
        except Exception:          # the run refuses it; info leaves the step unknown
            dt = None
    t = config.time
    try:
        if t.start_date is not None:
            if t.duration_days is not None and not dt:
                return None, dt
            return int(resolve_n_steps(t, dt)), dt
        return int(resolve_time_params(t)[1]), dt
    except ValueError:             # neither a step count nor an end: the run refuses it
        return None, dt


def _info_cohorts(config, stats: StatisticsConfig, dt: float, ds=None) -> Tuple[int, bool]:
    """``(number of cohorts, exact)`` from the seed file (an upper bound when
    release bins have an ISO origin: one cohort per release step then).  With
    ``time.release_dates`` the pulses are placed at the dates, resolved against
    the run clock's start on ``ds`` (:func:`kelp.readers.info_release_offsets`)."""
    from ..core.release import build_release_state, read_seeds_with_release
    from .clock import StatsClock, cohort_table

    lon, lat, z, sec = read_seeds_with_release(config.data.inicloud)
    offsets = None
    if config.time.release_dates is not None:
        from ..readers import info_release_offsets
        offsets = info_release_offsets(config, ds, dt=dt)
    st = build_release_state(lon, lat, z, sec, n_pulses=config.time.n_pulses,
                             pulse_interval=config.time.pulse_interval, dt=dt, start_step_i=0,
                             release_offsets=offsets)
    spec, exact = stats.cohorts, True
    if spec.release_time is not None and spec.release_time.origin is not None:
        spec = CohortSpec(spec.by, None, spec.release_depth, spec.release_label)
        exact = False
    direction = 1 if config.mode.time_dir >= 0 else -1
    clock = StatsClock(t_g0=0.0, dt=float(dt), direction=direction, units=None, calendar=None)
    release_step = (st.release_step if st.release_step is not None
                    else [0] * st.n_particles)
    _index, table = cohort_table(release_step, st.z, None, spec, clock)
    n = len(next(iter(table.values()))) if table else 0
    return n, exact


def _info_weights(config, spec: WeightsSpec) -> str:
    """The ``weights:`` line of ``kelp info`` (without the leading indent).

    With a seed file at ``data.inicloud``: its fifth column read, tiled by
    ``time.n_pulses`` and resolved as the run resolves it (the refusals of
    ``read_seed_weights`` and ``resolve_weights`` propagate), and the line of
    the run's summary; without the file: the quantum and the units, the
    column known at run start."""
    import os

    path = config.data.inicloud
    if not path or not os.path.isfile(path):
        units = "" if spec.units is None else f" {spec.units}"
        return (f"weights: quantum {float(spec.quantum)!r}{units}; the weight column is known "
                "at run start")
    return _info_resolved_weights(config, spec).summary_line()


def _info_dynamic_weights(config, spec: WeightsSpec, properties) -> List[str]:
    """The two ``weights:`` lines of ``kelp info`` for a dynamic weight.

    The summary line of the run (property, quantum, ``max``) and the values
    the particles start with, checked as the run checks them before any
    output (:func:`~kelp.statistics.weights.check_start_values`): the weight
    column of the seed file when the property declares
    ``initial_from="seed_weight"`` and the file has one, else the property's
    initial value.  ``properties`` are the properties of the run's modules
    (:func:`check_weights_property` has accepted the name)."""
    import numpy as np

    from .weights import DynamicWeights, check_start_values

    prop = next(p for p in properties if p.name == spec.property)
    path = config.data.inicloud
    here = bool(path) and os.path.isfile(path)
    offset, column = 0, None
    if here:
        from ..core.release import read_particle_offset, read_seed_weights_optional
        cfg_off = config.data.particle_offset
        offset = int(cfg_off if cfg_off is not None else (read_particle_offset(path) or 0))
        if prop.initial_from == "seed_weight":
            column = read_seed_weights_optional(path)
    values = (np.float64(prop.initial) if column is None else
              np.tile(column, int(config.time.n_pulses)))
    check_start_values(spec, values, particle_offset=offset, where="at the start of the run")
    if column is not None:
        start = (f"from the seed file's weight column, {column.size} values from "
                 f"{float(column.min()):.15g} to {float(column.max()):.15g} (all within max)")
    else:
        start = f"the property's initial value {float(prop.initial):.15g}"
        if prop.initial_from is None:
            start += " on every particle (a module may set its own at the release)"
        elif here:
            start += " on every particle (the seed file has no weight column)"
        else:
            start += " (no seed file to read)"
    return ["    " + DynamicWeights.from_spec(spec, 0).summary_line(),
            "      start values: " + start]


def _info_resolved_weights(config, spec: WeightsSpec):
    """The particle weights of the seed file ``data.inicloud`` (its fifth
    column tiled by ``time.n_pulses``) resolved as the run resolves them, or
    ``None`` without the file."""
    import os

    import numpy as np

    path = config.data.inicloud
    if not path or not os.path.isfile(path):
        return None
    from ..core.release import read_seed_weights
    from .weights import resolve_weights

    w = np.tile(read_seed_weights(path), int(config.time.n_pulses))
    return resolve_weights(spec, w, n_particles=w.size)


#: The epoch of the stand-in clock of ``kelp info``'s headroom check when the
#: dataset is not given or its time axis carries none: whole-second edges.
_INFO_EPOCH = ("seconds since 2000-01-01 00:00:00", "proleptic_gregorian")


def _info_headroom(config, stats: StatisticsConfig, items: Sequence[Tuple[str, Any]], ds, *,
                   n_steps: Optional[int], dt: Optional[float], three_d: bool) -> None:
    """Refuse in ``kelp info`` what the run's int64 headroom check refuses.

    The bound of the run's preflight (``base.check_headroom``) with the run's
    inputs as far as ``kelp info`` knows them: the scope
    (``statistics.headroom``, else the full particle range of the seed file
    ``data.inicloud`` (times ``time.n_pulses``) and the planned steps), the
    run's particles and planned steps, the quantities resolved on the
    scope's steps (a section of store format 2 only), the weight term
    ``max(1, max |q_p|)`` of the seed file's weights (1 without the file;
    ``max(1, rint(max / quantum))`` for a dynamic weight, no column read) and
    every item's ``accumulators_for``.  The step bounds of windows and age
    bins come from a clock at ``t_g0 = 0`` on the dataset's calendar epoch
    (whole-second edges): the smallest bound a run can have, so what this
    check refuses the run refuses too.  Nothing is checked when the scope or
    the step length is not known (no ``statistics.headroom`` and no seed
    file or no planned steps; no ``dt``): the run checks it at its start.
    Without the seed file the run's particle count is not known and only the
    steps of the run are checked against the declared scope.

    Raises
    ------
    ValueError
        The run's message (:func:`kelp.statistics.base.check_headroom`).
    """
    import numpy as np

    from .base import check_headroom
    from .clock import StatsClock

    if not dt:
        return
    seeds = getattr(config.data, "inicloud", "") or ""
    n_run: Optional[int] = None
    offset = 0
    if seeds and os.path.isfile(seeds):
        from ..core.release import read_particle_offset, read_seeds_with_release
        lon, _lat, _z, _sec = read_seeds_with_release(seeds)
        n_run = int(np.asarray(lon).size) * int(config.time.n_pulses)
        header = read_particle_offset(seeds)
        cfg_off = config.data.particle_offset
        offset = int(cfg_off if cfg_off is not None else (header or 0))
    if stats.headroom:
        scope = {"particles": int(stats.headroom["particles"]),
                 "steps": int(stats.headroom["steps"])}
    else:
        if n_run is None or n_steps is None:
            return
        from .collection import _expected_particles
        ep = _expected_particles(config, offset, n_run)
        scope = {"particles": (ep[1] - ep[0]) if ep is not None else n_run,
                 "steps": int(n_steps)}
    epoch = None
    if ds is not None:
        from ..readers import time_axis_epoch
        epoch = time_axis_epoch(ds)
    units, calendar = epoch if epoch is not None else _INFO_EPOCH
    direction = 1 if float(getattr(config.mode, "time_dir", 1) or 1) >= 0 else -1
    clock = StatsClock(t_g0=0.0, dt=float(dt), direction=direction, units=units,
                       calendar=calendar)
    quantities: Mapping[str, Any] = {}
    if store_format(stats) == 2:
        from .quantities import resolve_quantities
        quantities = resolve_quantities(stats, scope_steps=scope["steps"], three_d=three_d)
    weight_term = 1
    if stats.weights is not None and stats.weights.property is not None:
        from .weights import DynamicWeights
        weight_term = DynamicWeights.from_spec(stats.weights, 0).max_term
    elif stats.weights is not None:
        pw = _info_resolved_weights(config, stats.weights)
        if pw is not None:
            weight_term = int(pw.max_term)
    accs = [(name, acc) for name, item in items
            for acc in item.accumulators_for(weight_term, clock, scope["steps"], quantities)]
    check_headroom(accs,
                   run_particles=scope["particles"] if n_run is None else n_run,
                   run_steps=scope["steps"] if n_steps is None else int(n_steps),
                   scope_particles=scope["particles"], scope_steps=scope["steps"],
                   quantities=quantities)


def _pair_item_body(options: Mapping[str, Any], *, bins: str, n_pairs: Optional[int],
                   quantum: Optional[float], units: Optional[str] = "m") -> str:
    """The body of the item line of a ``pair_separation`` item (after the
    ``"<name> (pair_separation, by [...]): "`` head), shared by the run
    summary and ``kelp info``.

    Parameters
    ----------
    options : mapping
        The item's options.
    bins : str
        ``"<bins> bins (<bytes>)"``, or the text of unknown bins.
    n_pairs : int or None
        The number of pairs when known (the run; ``kelp info`` with the seed
        file), else ``None`` (the total reads ``needs the pair count``).
    quantum : float or None
        The quantum of ``separation`` (named only with ``moments: true``).
    units : str or None
        Its units.

    Returns
    -------
    str
        ``"<A> ages x <S> separation bins, moments, <K> scales x <T> exit-time
        bins, <bins>, state 28 B per pair (<total>), rows 39 B; quantum
        separation <q> m"``; the parts of keys that are not set are left out.
    """
    def _n(k: int, word: str) -> str:
        return f"{k} {word}{'s' if k != 1 else ''}"

    parts: List[str] = []
    ages = options.get("ages_days") or ()
    if ages:
        txt = _n(len(ages), "age")
        sep = options.get("separation_bins_km")
        if sep is not None:
            txt += " x " + _n(len(sep) - 1, "separation bin")
        parts.append(txt)
    if options.get("moments", False):
        parts.append("moments")
    scales = options.get("scales_km")
    if scales is not None:
        txt = _n(len(scales), "scale")
        tau = options.get("tau_bins_days")
        if tau is not None:
            txt += " x " + _n(len(tau) - 1, "exit-time bin")
        parts.append(txt)
    parts.append(bins)
    total = "needs the pair count" if n_pairs is None else format_bytes(28 * int(n_pairs))
    parts.append(f"state 28 B per pair ({total})")
    if options.get("log", False):
        parts.append("rows 39 B")
    body = ", ".join(parts)
    if options.get("moments", False) and quantum is not None:
        body += f"; quantum separation {float(quantum)!r}" + (f" {units}" if units else "")
    return body


def _info_pairs(config, spec: PairsSpec):
    """The ``pairs:`` line of ``kelp info`` (without the leading indent) and
    the resolved or unknown :class:`~kelp.statistics.pairs.ParticlePairs`.

    With a seed file at ``data.inicloud``: checks the shard manifest rule,
    reads its sixth column, tiles it by ``time.n_pulses`` and resolves it as
    the run resolves it (every refusal propagates), returning
    ``(summary_line, pairs)``.  Without the file: returns the ``known at run
    start`` line and ``empty_pairs(spec)``.
    """
    import os

    import numpy as np

    from .pairs import empty_pairs, resolve_pairs

    path = getattr(config.data, "inicloud", "") or ""
    if not path or not os.path.isfile(path):
        return (f"pairs: max_cluster {int(spec.max_cluster)}; the cluster column is known "
                "at run start"), empty_pairs(spec)
    from ..core.release import read_particle_offset, read_seed_pairs
    from .collection import _shard_keeps_pairs

    raw_ids = read_seed_pairs(path)
    n_pulses = int(config.time.n_pulses)
    ids = np.tile(raw_ids, n_pulses)
    header = read_particle_offset(path)
    cfg_off = config.data.particle_offset
    offset = int(cfg_off if cfg_off is not None else (header or 0))
    _shard_keeps_pairs(config, offset, int(ids.size))
    pp = resolve_pairs(spec, ids, n_particles=int(ids.size), n_pulses=n_pulses,
                       particle_offset=offset)
    return pp.summary_line(), pp


def declared_of(config) -> Optional["DeclaredCodes"]:
    """The declared codes of the config's modules; None without a modules section (the registry not imported)."""
    if not getattr(config, "modules", None):
        return None
    from ..engine.registry import resolve_config
    return resolve_config(config).declared


def properties_of(config) -> Optional[Tuple["PropertySpec", ...]]:
    """The per-particle properties of the config's modules (``ResolvedModules.properties``);
    None without a modules section (the registry not imported)."""
    if not getattr(config, "modules", None):
        return None
    from ..engine.registry import resolve_config
    return resolve_config(config).properties


def property_modules_of(config) -> Optional[Mapping[str, str]]:
    """Property name -> the module that declares it (``ResolvedModules.property_modules``); None
    without a modules section (the registry not imported)."""
    if not getattr(config, "modules", None):
        return None
    from ..engine.registry import resolve_config
    return resolve_config(config).property_modules


def primary_mask_of(config) -> Optional[Tuple[str, str, float]]:
    """``(module, variable, floor)`` of the masked primary velocity of the
    config's modules (``ResolvedModules.primary_mask``, pure ice); None
    without one or without a modules section (the registry not imported)."""
    if not getattr(config, "modules", None):
        return None
    from ..engine.registry import resolve_config
    return resolve_config(config).primary_mask


def primary_scalars_of(config) -> Tuple[str, ...]:
    """The variables of the run's own output its modules read once per step
    (``ResolvedModules.primary_scalars``); ``()`` without a modules section
    (the registry not imported)."""
    if not getattr(config, "modules", None):
        return ()
    from ..engine.registry import resolve_config
    return tuple(resolve_config(config).primary_scalars)


#: The reason codes every run declares (``engine.status.declared_codes``).
BASE_REASONS: Tuple[int, ...] = (0, 1, 2, 3, 4)


def run_reasons(declared) -> Tuple[int, ...]:
    """The run's declared reason codes, sorted: ``declared.reasons`` (the
    ``DeclaredCodes`` of the run's modules), :data:`BASE_REASONS` for None.

    The ``reason`` coordinate of a ``failures`` item and the ``flag_values``
    of the trajectory store's ``failure_reason``; a run whose modules declare
    no reason beyond 0-4 gets :data:`BASE_REASONS`.  Imports nothing from
    ``kelp.engine``."""
    if declared is None:
        return BASE_REASONS
    return tuple(sorted({int(r) for r in declared.reasons}))


def status_names(option) -> Tuple[str, ...]:
    """The names of a stored ``status`` option of a ``counts`` or ``snapshots`` item.

    ``"alive"`` -> ``("alive",)``, ``"alive_and_beached"`` -> ``("alive",
    "beached")``, a tuple or list of names -> the names (in code order, as
    the parser stores them).
    """
    if isinstance(option, str):
        if option == "alive":
            return ("alive",)
        if option == "alive_and_beached":
            return ("alive", "beached")
        raise ValueError(f"status {option!r}; valid: {', '.join(COUNT_STATUSES)}, or a list "
                         f"of names from {', '.join(STATUS_LIST_NAMES)}")
    return tuple(str(n) for n in option)


def status_codes(option) -> Tuple[int, ...]:
    """The :class:`~kelp.core.particles.ParticleStatus` codes of
    :func:`status_names` of ``option``, in code order."""
    from ..core.particles import ParticleStatus
    return tuple(sorted(int(ParticleStatus[n.upper()]) for n in status_names(option)))


def module_statuses(declared) -> Tuple[int, ...]:
    """The codes of :data:`~kelp.core.particles.MODULE_STATUSES` (6-8) in
    ``declared.statuses``, sorted; ``()`` for None.  Imports nothing from
    ``kelp.engine``."""
    if declared is None:
        return ()
    from ..core.particles import MODULE_STATUSES
    return tuple(sorted({int(s) for s in declared.statuses if int(s) in MODULE_STATUSES}))


def alive_only_lines(stats, declared: Sequence[int]) -> List[str]:
    """The line of the run log and of ``kelp info`` that names the items without the
    particles a module of the run brings to the sea surface or to the bed.

    ``declared`` are the module status codes of the run (:func:`module_statuses`).
    Named are the ``counts`` and ``snapshots`` items whose ``status`` holds neither
    ``surfaced`` nor ``settled`` while the run declares one of them, with the key that
    includes them, and the ``sums`` items, which read alive particles only.  Empty
    without such a status or such an item.
    """
    from ..core.particles import ParticleStatus, status_to_string
    held = [status_to_string(c) for c in declared
            if c in (int(ParticleStatus.SURFACED), int(ParticleStatus.SETTLED))]
    if not held:
        return []
    keyed = [it.name for it in stats.items if it.type in ("counts", "snapshots")
             and not set(held) & set(status_names(it.options.get("status", "alive")))]
    sums = [it.name for it in stats.items if it.type == "sums"]
    parts = []
    if keyed:
        parts.append(f"{', '.join(keyed)} (status: [{', '.join(['alive'] + held)}] includes them)")
    if sums:
        parts.append(f"{', '.join(sums)} (sums: alive particles only, no such key)")
    if not parts:
        return []
    return [f"    without the {' and '.join(held)} particles: " + "; ".join(parts)]


def _quoted_names(names: Sequence[str]) -> str:
    """``'settled' is`` / ``'surfaced', 'retired' are``."""
    return ", ".join(repr(n) for n in names) + (" is" if len(names) == 1 else " are")


def check_weights_property(stats, properties: Optional[Tuple["PropertySpec", ...]], *,
                           property_modules: Optional[Mapping[str, str]] = None) -> None:
    """Refuse a ``statistics.weights.property`` the run cannot weight with.

    The property must be one of the run's modules', ``float64``, of scope
    ``record`` and kept in the restart.  A property set back at every step
    (``PropertySpec.reset``) holds the amount of one step: a weighted item
    that samples only some steps (``every_steps`` above 1) would leave out the
    amounts between and is refused.  Pure (nothing is read, ``kelp.engine``
    is not imported) and a no-op without ``statistics.weights.property``.

    Parameters
    ----------
    stats : StatisticsConfig
        The run's ``statistics:`` section.
    properties : tuple of PropertySpec or None
        The properties of the run's modules (``ResolvedModules.properties``);
        None for a run without modules.
    property_modules : mapping, optional
        Property name -> its module (``ResolvedModules.property_modules``), for
        the list of valid names; without it the names are listed alone.

    Raises
    ------
    ValueError
        The message names the property and lists the valid ones by module.
    """
    if stats.weights is None or stats.weights.property is None:
        return
    name = stats.weights.property
    path = "statistics.weights.property"
    unknown = f"{name!r} is not a property of the run's modules"
    valid = "a float64 property of a configured module"
    none = "the run's modules have none"
    if properties is None:
        _fail(path, unknown, f"{valid} (the run has no modules section)")

    def fits(p) -> bool:
        return p.dtype == "float64" and p.scope == "record" and bool(p.restart)

    spec = next((p for p in properties if p.name == name), None)
    if spec is None:
        owners = property_modules or {}
        by_module: Dict[str, List[str]] = {}
        for p in properties:
            if fits(p):
                by_module.setdefault(owners.get(p.name, ""), []).append(p.name)
        names = "; ".join((f"{m}: " if m else "") + ", ".join(ps)
                          for m, ps in sorted(by_module.items()))
        _fail(path, unknown, f"{valid} ({names or none})")
    if not fits(spec):
        _fail(path, f"{name!r} is a {spec.dtype} property (scope {spec.scope}, restart "
                    f"{spec.restart})",
              "a float64 property of scope record kept in the restart")
    if spec.reset:
        for item in stats.items:
            n = item.options.get("every_steps", 1)
            if item.options.get("weighted", False) and n > 1:
                _fail(f"statistics.items.{item.name}",
                      f"every_steps: {n} with the weight {name!r}, the amount of one step, would "
                      "leave out the steps between", "every_steps: 1")


def check_statuses(stats, *, declared, expiry, primary_mask=None,
                   velocity_writers: Sequence[str] = (),
                   lock_writer: Optional[str] = None,
                   properties: Optional[Tuple["PropertySpec", ...]] = None,
                   property_modules: Optional[Mapping[str, str]] = None) -> None:
    """Refuse what the statistics section cannot hold next to the run's statuses.

    One pass over ``stats.items`` in order; the first offending item is
    refused:

    1. an item type of :data:`UNHANDLED_MODULE_STATUS_ITEMS` in a run whose
       modules declare a module status (SURFACED, SETTLED or RETIRED): these
       items read the statuses 1-5 only in this version of KELP;
    2. a ``counts`` or ``snapshots`` status set naming a status the run
       cannot hold: ``expired`` without ``time.max_age_days``, ``surfaced``,
       ``settled`` or ``retired`` when the modules do not declare it.

    Then, with ``primary_mask`` (pure ice), :func:`check_pure_ice`; then, with
    ``velocity_writers`` (``ResolvedModules.velocity_writers``: the modules
    whose kernels add to the particle's horizontal velocity or lock it to the
    ice velocity), every consumer of the horizontal velocity sample
    (:func:`horizontal_velocity_uses`), with the lock's text when
    ``lock_writer`` is set.  Last, :func:`check_weights_property`.

    Every section of a run without modules and without these names passes.
    The check is pure: nothing is read and ``kelp.engine`` is not imported.

    Parameters
    ----------
    stats : StatisticsConfig
        The run's ``statistics:`` section.
    declared : DeclaredCodes or None
        The codes the run's modules declare (``ResolvedModules.declared``);
        None for a run without modules.
    expiry : bool
        Whether the run sets ``time.max_age_days`` (a maximum particle age).
    primary_mask : tuple or None
        ``ResolvedModules.primary_mask`` of the run (None: no masked primary
        velocity).
    velocity_writers : sequence of str
        ``ResolvedModules.velocity_writers`` of the run (empty: no velocity
        terms).
    lock_writer : str or None
        ``ResolvedModules.lock_writer`` of the run (None: no velocity lock):
        the refusal of the velocity consumers says that the run locks
        particles to the ice velocity.
    properties : tuple of PropertySpec or None
        ``ResolvedModules.properties`` of the run (None: no modules): the
        property a dynamic statistics weight reads must be one of them.
    property_modules : mapping or None
        ``ResolvedModules.property_modules`` of the run (the refusal of the
        weights property lists the valid names by module).

    Raises
    ------
    ValueError
        The message names the item, the rule and the valid choices.
    """
    from ..core.particles import status_to_string
    held = module_statuses(declared)
    held_names = [status_to_string(c) for c in held]
    allowed = ["alive", "beached"] + (["expired"] if expiry else []) + held_names
    for i, it in enumerate(stats.items):
        if held and it.type in UNHANDLED_MODULE_STATUS_ITEMS:
            raise ValueError(
                f"statistics.items[{i}]: item type {it.type} does not handle the statuses "
                f"{', '.join(held_names)} of this run's modules in this version; valid: a run "
                "whose modules declare none of these statuses, or the section without this "
                "item")
        if it.type not in ("counts", "snapshots"):
            continue
        bad = [n for n in status_names(it.options.get("status", "alive")) if n not in allowed]
        if not bad:
            continue
        why = []
        if "expired" in bad:
            why.append("(expired needs time.max_age_days)")
        if any(n in ("surfaced", "settled", "retired") for n in bad):
            why.append("(surfaced, settled and retired need modules that declare them)")
        raise ValueError(
            f"statistics.items[{i}].status: {_quoted_names(bad)} not a status of this run; "
            f"valid: {', '.join(allowed)} " + " ".join(why))
    if primary_mask is not None:
        check_pure_ice(stats, primary_mask)
    if velocity_writers:
        check_velocity_terms(stats, velocity_writers, lock_writer=lock_writer)
    check_weights_property(stats, properties, property_modules=property_modules)


#: The quantities that interpolate the primary velocity without a concentration mask.
PRIMARY_VELOCITY_NAMES: Tuple[str, ...] = ("u", "v", "u_eddy", "v_eddy")
_PURE_ICE_TEXT = ("u and v are the unmasked primary velocity, not the pure-ice velocity the "
                  "run moves with; not available with pure ice in this version")


def _primary_velocity_name(name) -> bool:
    """``u``, ``v``, ``u_eddy``, ``v_eddy`` and their ``delta_`` / ``change_`` forms."""
    if not isinstance(name, str):
        return False
    for prefix in ("delta_", "change_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name in PRIMARY_VELOCITY_NAMES


def check_pure_ice(stats, primary_mask) -> None:
    """Refuse the statistics that read the primary velocity without the mask.

    A run with a masked primary velocity (pure ice, ``primary_mask``) moves
    with the masked ice velocity, while these statistics interpolate the
    primary velocity on every node: ``sums`` quantities ``u``, ``v``,
    ``u_eddy``, ``v_eddy`` (and their ``delta_`` / ``change_`` forms),
    ``u`` and ``v`` in ``log_properties`` (``crossings``,
    ``horizon_crossings``, ``regions``, ``field_events`` and its change
    sums) and in ``along_path`` ``extrema``, ``age_moments`` with
    ``velocity`` or ``davis``, and ``statistics.references``.  The first
    offending entry is refused; the check is pure (nothing read, nothing of
    ``kelp.engine`` imported).

    Raises
    ------
    ValueError
        ``<path>: <name>: u and v are the unmasked primary velocity, ...``,
        naming the item (or reference) and the key.
    """
    if primary_mask is None:
        return
    valid = f"valid: the section without it (modules.{primary_mask[0]} masks the velocity)"
    for i, it in enumerate(stats.items):
        p = f"statistics.items[{i}]"
        for key in ("quantities", "log_properties", "extrema"):
            names = it.options.get(key) or ()
            if key == "quantities" and it.type != "sums":
                continue
            bad = [n for n in names if _primary_velocity_name(n)]
            if bad:
                raise ValueError(f"{p}.{key}: {bad[0]}: {_PURE_ICE_TEXT}; {valid}")
        if it.type == "age_moments":
            for key in ("velocity", "davis"):
                if it.options.get(key, False):
                    raise ValueError(f"{p}.{key}: {_PURE_ICE_TEXT}; {valid}")
    for name in sorted(stats.references):
        raise ValueError(f"statistics.references.{name}: {_PURE_ICE_TEXT}; {valid}")


def _velocity_uses(stats) -> List[Tuple[str, str]]:
    """``(key path, name)`` of every consumer of the horizontal velocity sample, in
    configuration order (:func:`horizontal_velocity_uses`)."""
    out: List[Tuple[str, str]] = []
    for i, it in enumerate(stats.items):
        p = f"statistics.items[{i}]"
        keys = (("quantities",) if it.type == "sums" else ()) + ("log_properties",)
        for key in keys:
            bad = [n for n in (it.options.get(key) or ()) if _primary_velocity_name(n)]
            if bad:
                out.append((f"{p}.{key}", bad[0]))
        if it.type == "field_events" and it.options.get("change_sums"):
            bad = [n for n in (it.options.get("log_properties") or ())
                   if _primary_velocity_name(n)]
            if bad:
                out.append((f"{p}.change_sums", bad[0]))
        if it.type == "along_path":
            bad = [n for n in (it.options.get("extrema") or ()) if _primary_velocity_name(n)]
            if bad:
                out.append((f"{p}.extrema", bad[0]))
        if it.type == "age_moments":
            for key in ("velocity", "davis"):
                if it.options.get(key, False):
                    out.append((f"{p}.{key}", "u and v"))
    for name in stats.references:
        out.append((f"statistics.references.{name}", "u and v"))
    for name in ("change_u", "change_v"):
        if name in stats.quantities:
            out.append((f"statistics.quantities.{name}", name[len("change_"):]))
    return out


#: The sentence of a refused horizontal-velocity consumer in a run with a velocity lock
#: (``item`` the consumer: ``u``, ``v``, ``u and v``, ...).
LOCK_VELOCITY_TEXT = ("the run locks particles to the ice velocity, so {item} would report "
                      "another velocity than the run's")


def horizontal_velocity_uses(stats) -> Tuple[str, ...]:
    """Every key path of ``stats`` that consumes the horizontal velocity sample, in
    configuration order (the items in order, then ``statistics.references``, then the
    bounds ``statistics.quantities.change_u`` / ``change_v``).

    The statistics sampler interpolates the primary velocity, not the velocity
    that moved the particle, so in a run with velocity terms these are refused
    (:func:`check_velocity_terms`): a ``sums`` item's quantities ``u``, ``v``,
    ``u_eddy``, ``v_eddy``, ``log_properties``
    naming ``u`` or ``v`` (``crossings``, ``horizon_crossings``,
    ``field_events``, ``regions``), a ``field_events`` item's ``change_sums``
    of ``u`` or ``v``, ``along_path`` ``extrema`` naming ``u`` or ``v``,
    ``age_moments`` with ``velocity`` or ``davis``, every
    ``statistics.references`` entry, and the bounds ``change_u``,
    ``change_v``.  ``w`` is not among them (velocity terms are horizontal).
    Pure: nothing is read, nothing of ``kelp.engine`` imported."""
    return tuple(path for path, _name in _velocity_uses(stats))


def check_velocity_terms(stats, velocity_writers: Sequence[str], *,
                         lock_writer: Optional[str] = None) -> None:
    """Refuse the statistics of :func:`horizontal_velocity_uses` in a run with velocity
    terms or a velocity lock (``velocity_writers``, the modules that write them; nothing is
    refused when empty).

    Raises
    ------
    ValueError
        ``<path>: <u|v> is the primary velocity sample, not the particle's velocity,
        in a run with velocity terms (modules: <writers>); remove u and v here[; <n> more
        uses: <paths>]`` naming the first use and the count and paths of the others; with
        ``lock_writer`` (a module with a ``velocity_lock`` kernel): ``<path>: the run locks
        particles to the ice velocity, so <u|v> would report another velocity than the
        run's (modules: <writers>); remove u and v here[; ...]``.
    """
    if not velocity_writers:
        return
    uses = _velocity_uses(stats)
    if not uses:
        return
    path, name = uses[0]
    writers = ", ".join(velocity_writers)
    if lock_writer is not None:
        text = (f"{path}: {LOCK_VELOCITY_TEXT.format(item=name)} (modules: {writers}); "
                "remove u and v here")
    else:
        verb = "are" if " and " in name else "is"
        text = (f"{path}: {name} {verb} the primary velocity sample, not the particle's "
                f"velocity, in a run with velocity terms (modules: {writers}); remove u "
                "and v here")
    rest = [p for p, _n in uses[1:]]
    if rest:
        text += (f"; {len(rest)} more use{'s' if len(rest) > 1 else ''}: "
                 + ", ".join(rest))
    raise ValueError(text)


def lock_writer_of(config) -> Optional[str]:
    """``ResolvedModules.lock_writer`` of the config's modules (the module with a
    ``velocity_lock`` kernel); None without a modules section (the registry not imported)
    or without a lock."""
    if not getattr(config, "modules", None):
        return None
    from ..engine.registry import resolve_config
    resolved = resolve_config(config)
    return getattr(resolved, "lock_writer", None) if resolved is not None else None


def velocity_writers_of(config) -> Tuple[str, ...]:
    """``ResolvedModules.velocity_writers`` of the config's modules; ``()`` without a
    modules section (the registry not imported)."""
    if not getattr(config, "modules", None):
        return ()
    from ..engine.registry import resolve_config
    resolved = resolve_config(config)
    return tuple(resolved.velocity_writers) if resolved is not None else ()


def info_lines(config, ds, mesh=None) -> List[str]:
    """The ``kelp info`` summary of the ``statistics:`` section.

    The item lines and the stage-1 estimate (the decoded inputs, from
    metadata) always; the bins and accumulator bytes of an item only when
    every axis length is known without decoded data: the planned steps as
    the run resolves them (``duration_days`` with ``start_date`` before
    ``n_steps``; the step length from ``numerics.dt`` or detected from the
    time axis by the run's own rule), release
    cohorts from the seed file, labels from ``boxes`` or ``polygons``.  An
    item with a label axis from a label file, or cohorts by
    ``release_label``, gets ``bins: known at run start``.  An item is built
    on a stand-in of the decoded inputs: grids, labels, depth and age bins,
    line counts, and the fields (``n_entries``, ``kind``, ``grid``) and
    references (``grid``, ``depth_bins``, ``n_layers``) from their files'
    metadata.  No label, field or reference value is read, and nothing of
    the tracking loop is imported.

    A ``snapshots``, ``age_moments`` or ``pair_separation`` item's ages
    (including the upper edges of ``age_bins`` on ``age_moments``) are
    checked against ``numerics.dt``
    (:func:`snapshot_steps`) when the configuration sets it; without it the
    item line ends with "ages: whole-step check known at run start" (a
    ``dt`` detected from the time axis is never used for this check).

    With ``statistics.weights`` a ``weights:`` line follows the item lines:
    when the seed file ``data.inicloud`` exists, its fifth column is read and
    resolved as the run does (tiled by ``time.n_pulses``) and the line is the
    one of the run's summary (quantum, units, ``max |q_p|``, the largest
    relative rounding error); otherwise it names the quantum and the units
    and says the weight column is known at run start.  A dynamic weight
    (``statistics.weights.property``) gives two lines instead: the property,
    the quantum and ``max``, and the values the particles start with (the
    weight column when the property starts from it, else its initial value).
    With ``statistics.groups`` a ``groups:`` line reports the file and the number
    of groups from the ``group_values`` attribute (or that the groups are
    known at run start without it).  Each derived scalar of
    ``statistics.derived`` gets one ``derived:`` line (:func:`derived_line`,
    with the configuration's ``data.ts_convention``); without
    ``statistics.derived`` there is none.

    Raises
    ------
    ValueError
        What the configuration and the dataset's time axis decide alone, as
        ``kelp run`` refuses it (``collection._config_refusals``): ``depth``
        in ``by``, a horizon item, ``release_depth``, ``w`` or ``z`` as a
        sampled quantity or ``w`` as a row property, or a reference with
        ``depth_bins`` in a 2-D run; ``w`` sampled on a sigma mesh (the
        FESOM-C reader ``mesh.type: fesomc``); a reference without
        ``depth_bins`` in a 3-D run; a reference when the ``i_max`` of ``u``
        or ``v`` is ``2**31 - 1`` or more; an ``age_moments`` item with
        ``velocity: true`` when the ``i_max`` of ``u``/``v`` (or
        ``u_eddy``/``v_eddy`` with a reference) is ``2**31 - 1`` or more; a
        crossings, horizon, field_events,
        regions, age_moments, along_path, pair_separation, face_transports or
        field_excursions item with a periodic window; ``change_sums`` without ``log_properties``, ``z`` in
        ``change_sums.products`` or ``delta_z`` in a 2-D run; a
        ``field_excursions`` item with ``label`` in ``by`` on a label set of
        more than one layer without ``label_per_entry: true``;
        a ``face_transports`` item with ``down`` or ``vertical.depth_bins``
        in a 2-D run; a calendar window
        on a time axis without calendar epoch; the ages of a ``snapshots`` or
        ``age_moments`` (or ``pair_separation``) item that are not whole,
        distinct steps of ``numerics.dt``; an ``age_moments`` item whose ``along`` and
        ``across`` fields have different entry counts; a ``regions`` item
        whose ``source_labels.layer`` is missing or out of range; a
        ``field_events`` item whose levels and offsets produce more than
        32766 distinct level-set values or whose ``label_per_entry: true``
        layer count disagrees with its field entries; the
        refusals of the weight column (a row without a fifth column, a
        weight that is not finite) and of ``resolve_weights``; for a dynamic
        weight a property the modules do not declare as float64
        (:func:`check_weights_property`) and a start value beyond ``max``; the integer
        headroom check of the run (:func:`base.check_headroom`) when the
        scope and the step length are known; an item type that does not
        handle the module statuses (6-8) the modules declare, and a status
        set naming a status the run cannot hold (:func:`check_statuses`).
    """
    from types import SimpleNamespace

    import numpy as np

    from .clock import AgeBins

    from .collection import _check_seed_grid, _config_refusals, _expected_particles

    stats: StatisticsConfig = config.statistics
    # the statuses the run's modules declare (a config built in Python skips load_config)
    run_declared = declared_of(config)
    run_properties = properties_of(config)
    run_expiry = getattr(config.time, "max_age_days", None) is not None
    _config_refusals(stats, config.mode, config.numerics, ds, mesh=mesh,
                     mesh_type=getattr(config.mesh, "type", None),
                     declared=run_declared, expiry=run_expiry,
                     primary_mask=primary_mask_of(config),
                     velocity_writers=velocity_writers_of(config),
                     lock_writer=lock_writer_of(config), properties=run_properties,
                     property_modules=property_modules_of(config))
    declared_codes = module_statuses(run_declared)
    # the reasons the run declares: the reason dim of failures as in the run
    reason_codes = run_reasons(run_declared)
    seed_grid_line: Optional[str] = None
    if stats.seed_grid is not None:
        shape_str = " x ".join(str(d) for d in stats.seed_grid)
        seed_path = getattr(config.data, "inicloud", "") or ""
        if seed_path and os.path.isfile(seed_path):
            from ..core.release import read_particle_offset, read_seeds_with_release
            lon, _lat, _z, _sec = read_seeds_with_release(seed_path)
            n_pulses = int(config.time.n_pulses)
            n_particles = int(lon.size) * n_pulses
            header = read_particle_offset(seed_path)
            cfg_off = config.data.particle_offset
            offset = int(cfg_off if cfg_off is not None else (header or 0))
            expected = _expected_particles(config, offset, n_particles)
            _check_seed_grid(stats.seed_grid, expected, n_pulses)
            seed_grid_line = f"    seed lattice: {shape_str} per pulse"
        else:
            seed_grid_line = f"    seed lattice: {shape_str} per pulse (checked at run start)"
    pairs_line: Optional[str] = None
    pairs_obj = None
    if stats.pairs is not None:
        pairs_line, pairs_obj = _info_pairs(config, stats.pairs)
    meta = _inputs_meta(stats)
    try:
        store = resolve_destination(stats, config.data.output_path or None, 0,
                                    max(int(config.time.num_runs), 1))
    except ValueError:
        store = "(none: set statistics.output_path or data.output_path)"
    cap = float(stats.max_memory_gb) * 2 ** 30
    inputs = sum(v for _, v in meta.parts)
    n = len(stats.items)
    out = [f"  Statistics:        {n} item{'s' if n != 1 else ''}, store {store}, "
           f"trajectories={stats.trajectories.kind}, cap {stats.max_memory_gb:g} GiB "
           f"({int(cap)} B)"]
    detail = ", ".join(f"{k} {format_bytes(v)}" for k, v in meta.parts)
    out.append(f"    inputs (from metadata): {format_bytes(inputs)} ({inputs} B)"
               + (f": {detail}" if detail else ""))
    if meta.short_way is not None:
        out.append(f"    warning: {meta.short_way}")
    for fname, (fshape, fdtype, fnbytes) in meta.field_info.items():
        dims_str = " x ".join(str(d) for d in fshape)
        exact_b = f" ({fnbytes} B)" if fnbytes >= 2 ** 10 else ""
        out.append(f"    input fields.{fname}: {dims_str} {fdtype}, "
                   f"{format_bytes(fnbytes)}{exact_b}")
    out.extend("    " + line for line in derived_label_lines(stats))
    for rname, (rshape, rnbytes) in meta.reference_info.items():
        dims_str = " x ".join(str(d) for d in rshape)
        exact_b = f" ({rnbytes} B)" if rnbytes >= 2 ** 10 else ""
        out.append(f"    input references.{rname}: {dims_str} int32, "
                   f"{format_bytes(rnbytes)}{exact_b}")
    n_steps, dt = _info_steps(config, ds)
    cohorts: Optional[Tuple[int, bool]] = None
    if stats.cohorts is not None and "release_label" not in stats.cohorts.by and dt:
        try:
            cohorts = _info_cohorts(config, stats, float(dt), ds)
        except Exception:          # the summary only: never fail info on it
            cohorts = None

    from . import item_types as _registered_item_types  # noqa: F401  (registers the item types)
    from .base import ITEM_TYPES, PARTIAL_MAX_TOTAL_BYTES

    three_d = bool(getattr(config.mode, "Fdrift3D", False))
    from ..resume import effective_track_failure_reason
    track_reason = effective_track_failure_reason(config)
    quants = None
    if any(it.type in ("sums", "age_moments")
           or (it.type == "pair_separation" and it.options.get("moments", False))
           or (it.type == "field_events" and it.options.get("change_sums"))
           for it in stats.items):
        from .quantities import resolve_quantities
        quants = resolve_quantities(stats, scope_steps=max(int(n_steps or 1), 1),
                                    three_d=three_d)

    grids = {g: SimpleNamespace(n_cells=c) for g, (c, _e) in meta.cells.items()}
    for g, (nlon, nlat, full) in meta.lonlat.items():
        grids[g].nlon, grids[g].nlat, grids[g].full_turn = nlon, nlat, full
    labels = {name: SimpleNamespace(n_layers=meta.layers[name],
                                    n_labels=meta.n_labels[name] or 1,
                                    names=meta.names[name], grid=stats.labels[name].grid)
              for name in stats.labels}
    depth_bins = {d: SimpleNamespace(n=len(e) - 1) for d, e in stats.depth_bins.items()}
    age_bins = {a: AgeBins.from_spec(s) for a, s in stats.age_bins.items()}
    lines_stub = {i: SimpleNamespace(n_lines=c[0], n_segments=c[1], n_pieces=c[2])
                  for i, c in meta.lines.items()}
    fields_stub = {name: SimpleNamespace(name=name, n_entries=e, kind=kind, grid=g)
                   for name, (e, kind, g) in meta.fields.items()}
    refs_stub = {name: SimpleNamespace(name=name, grid=stats.references[name].grid,
                                       depth_bins=stats.references[name].depth_bins,
                                       n_layers=n)
                 for name, n in meta.references.items()}
    groups_stub: Dict[str, Any] = {}
    if stats.groups is not None:
        from .groups import groups_meta
        groups_stub = groups_meta(stats.groups)
    stub = SimpleNamespace(grids=grids, labels=labels, depth_bins=depth_bins,
                           age_bins=age_bins, line_sets=lines_stub, window_specs=stats.windows,
                           fields=fields_stub, references=refs_stub, groups=groups_stub,
                           n_classes=0 if stats.classes is None else int(stats.classes.count))

    built: List[Tuple[str, Any]] = []        # (item name, item on the stand-in inputs)
    for i, it in enumerate(stats.items):
        head = f"    item {it.name} ({it.type}, by [{', '.join(it.by)}]): "
        tail = ""
        if it.type in ("snapshots", "age_moments") or (
                it.type == "pair_separation" and it.options.get("ages_days")):
            # the ages need the run's dt: the configured one only, never a dt detected
            # from the time axis (a refusal from a guessed dt would be worse than none)
            if config.numerics.dt is not None:
                snapshot_steps(it.options["ages_days"], float(config.numerics.dt),
                               f"statistics.items[{i}]")
            else:
                tail = "; ages: whole-step check known at run start"
        if it.type == "snapshots" and it.options.get("per_particle", False):
            bp = 25 if three_d else 17
            tail += f"; positions table {bp} B per particle and age"
        if it.type == "field_events":
            from .field_events import _item_offsets, build_level_sets
            build_level_sets(it.options["levels"], _item_offsets(it.options),
                             path=f"statistics.items[{i}]")
            if it.options.get("label_per_entry", False):
                fname = it.options["field"]
                check_label_per_entry(meta.layers[it.labels], meta.fields[fname][0],
                                      it.labels, fname, f"statistics.items[{i}]")
        if it.type == "field_excursions" and "label" in it.by:
            fname = it.options["field"]
            n_layers = int(meta.layers[it.labels])
            if it.options.get("label_per_entry", False):
                check_label_per_entry(n_layers, meta.fields[fname][0],
                                      it.labels, fname, f"statistics.items[{i}]")
            elif n_layers > 1:
                raise ValueError(
                    f"statistics.items[{i}].labels: field_excursions: label set {it.labels} "
                    f"has {n_layers} layers; set label_per_entry: true or use a one-layer set")
        if it.type == "regions":
            from .grids import label_layer
            src_opt = it.options["source_labels"]
            label_layer(meta.layers[src_opt["labels"]], src_opt.get("layer"),
                        f"statistics.items[{i}].source_labels.layer")
        if it.type == "age_moments" and it.options.get("along") is not None:
            aname = it.options["across"]
            lname = it.options["along"]
            check_along_across(meta.fields[lname][0], meta.fields[aname][0],
                               lname, aname, it.name)
        if it.type == "sums":
            q_str = ", ".join(f"{q} {quants[q].quantum:g}" for q in it.options["quantities"])
            tail += f"; quanta {q_str}"
        if it.type == "age_moments":
            q_names: List[str] = []
            if it.options.get("displacement", False):
                q_names.append("dx")
                if quants["dy"].quantum != quants["dx"].quantum:
                    q_names.append("dy")
            if it.options.get("across") is not None:
                q_names.append(it.options["across"])
            if it.options.get("along") is not None:
                q_names.append(it.options["along"])
            if it.options.get("velocity", False):
                ref = it.options.get("reference") is not None
                uq, vq = ("u_eddy", "v_eddy") if ref else ("u", "v")
                q_names.append(uq)
                if quants[vq].quantum != quants[uq].quantum:
                    q_names.append(vq)
            q_str = ", ".join(f"{q} {quants[q].quantum:g}" for q in q_names)
            tail = f"; quanta {q_str}" + tail
        if it.type == "horizon_crossings" and it.options.get("log", False):
            tail += "; rows 53 B per row"
        props = it.options.get("log_properties") or ()
        if props and it.type != "field_events":
            tail += f"; row properties {', '.join(props)} (+{8 * len(props)} B per row)"
        if it.type == "crossings" and it.options.get("first_of_set", False):
            tail += "; first line reached: 21 B per particle"

        def _unknown_bins(keys) -> Optional[str]:
            """Why the bins over ``keys`` are not known to kelp info (None: known)."""
            label_txt = "bins: known at run start (the label values are not read by kelp info)"
            reason = None
            if "label" in keys:
                lname = it.labels if it.type != "horizon_crossings" else (
                    (it.options.get("area") or {}).get("labels"))
                if lname is not None and meta.n_labels.get(lname) is None:
                    reason = label_txt
            if (reason is None and "cohort" in keys and stats.cohorts is not None
                    and "release_label" in stats.cohorts.by):
                reason = label_txt
            if reason is None and "window" in keys and (n_steps is None or not dt):
                reason = "bins: known at run start (needs time.n_steps and numerics.dt)"
            if reason is None and "cohort" in keys and cohorts is None:
                reason = "bins: known at run start (needs the release cohorts)"
            if reason is None and "group" in keys and groups_stub.get("values") is None:
                reason = "bins: known at run start (no group_values attribute)"
            return reason

        exact = True
        unknown = _unknown_bins(it.by)
        if it.type == "regions":
            src_name = it.options["source_labels"]["labels"]
            if meta.n_labels.get(it.labels) is None or meta.n_labels.get(src_name) is None:
                unknown = "bins: known at run start (the label values are not read by kelp info)"
        is_table_only = getattr(ITEM_TYPES[it.type], "primary_array", "count") is None
        item = ITEM_TYPES[it.type](it, stub)
        item.expiry = run_expiry
        item.declared = declared_codes
        item.reasons = reason_codes
        item.releases_settled = run_declared is not None and run_declared.releases_settled
        if getattr(item, "needs_pairs", False) and pairs_obj is not None:
            item.bind_pairs(pairs_obj)
        built.append((it.name, item))
        if unknown is not None and not is_table_only and it.type not in (
                "field_events", "regions", "age_moments", "pair_separation",
                "field_excursions"):
            out.append(head + unknown + tail)
            continue

        if getattr(item, "primary_array", "count") is None:
            per_p = int(item.state_bytes_for(1, three_d=three_d))
            exp = it.options.get("exposure") if it.type == "along_path" else None
            if exp is not None and meta.n_labels.get(exp["labels"]) is None:
                known_p = per_p - 8 * int(item._exp_n_regions) * int(item._exp_n_decays)
                out.append(
                    f"    item {it.name} ({it.type}): table, {known_p} B per particle "
                    f"+ 8 B per region and decay (needs the label values){tail}"
                )
            else:
                out.append(
                    f"    item {it.name} ({it.type}): table, {per_p} B per particle "
                    f"(needs the particle count){tail}"
                )
            continue
        shapes = {}
        bins = nbytes = 0
        bin_parts = ""
        mark = exact_b = ""
        if unknown is None:
            windows = {}
            if it.window is not None:
                w = stats.windows[it.window]
                width = (86400.0 if w.every == "1D" else 28 * 86400.0 if w.every == "1M"
                         else float(w.every_days) * 86400.0)
                windows[it.window] = SimpleNamespace(
                    keys=np.empty(int(math.ceil(n_steps * float(dt or 0.0) / width)) + 1))
                exact = False
            table = None
            if "cohort" in it.by:
                table = {"cohort": np.empty(cohorts[0])}
                exact = exact and cohorts[1]
            if "cell" in it.by and it.grid is not None:
                exact = exact and meta.cells[it.grid][1]
            shapes = item.shapes(windows=windows, cohort_table=table,
                                 three_d=three_d, track_reason=track_reason)
            bins, bin_parts = item_bins(getattr(item, "primary_array", "count"), shapes)
            nbytes = sum(_prod(s) * 8 for _d, s in shapes.values())
            mark = "" if exact else "at most "
            if "cell" in it.by and it.grid is not None and not meta.cells[it.grid][1]:
                mark = "about "
            exact_b = f" ({nbytes} B)" if nbytes >= 2 ** 10 else ""

        if it.type == "field_events":
            n_e = int(meta.fields[it.options["field"]][0])
            n_l = len(it.options["levels"])
            n_h = len(it.options.get("holds", ()))
            n_v = int(item._ls.values.size)
            sp = item.state_bytes_per_particle()
            sp_str = f"{int(sp)}" if sp == int(sp) else f"{sp:g}"
            bins_str = (unknown if unknown is not None
                        else f"{mark}{bins} bins ({mark}{format_bytes(nbytes)})")
            cap_str = (f", pending_capacity {it.options.get('pending_capacity', 1.0):g}"
                       if n_h > 0 else "")
            instants = bool(it.options.get("log_instants", False))
            # the holds stream: 75 B fixed and 8 B per property; with log_instants
            # 72 B of instant columns and 16 B more per property; home_change (1 B)
            # whenever a home hold and the holds stream exist
            row_fixed = ((147 if instants else 75)
                         + int(bool(item._has_home) and bool(item._has_logged_hold)))
            row_prop = 24 if instants else 8
            # an item of the additions without any row stream claims no row bytes
            additions = (instants or bool(it.options.get("change_sums"))
                         or bool(item._has_home))
            rows = bool(item.streams()) or not additions
            rows_str = f", rows {row_fixed} B + {row_prop} per property" if rows else ""
            props_str = (f"; row properties {', '.join(props)} "
                         f"(+{row_prop * len(props)} B per row)" if props and rows else "")
            x_str = ""
            x_bytes = int(item.interval_state_bytes_per_particle())
            if x_bytes:
                x_keys = [k for k in ("log_instants", "change_sums") if it.options.get(k)]
                x_str = (f"; interval state {x_bytes} B per particle "
                         f"({', '.join(x_keys)})")
            change_str = ""
            if it.options.get("change_sums"):
                from .quantities import change_properties
                c_props = change_properties(it, three_d)
                c_by = it.options["change_sums"]["by"]
                c_unknown = _unknown_bins(c_by)
                if c_unknown is not None:
                    c_bins = c_unknown
                else:
                    if unknown is None:
                        c_shapes = {a: ds_ for a, ds_ in shapes.items()
                                    if a.startswith("change_")}
                        c_mark = mark
                    else:
                        # the item's bins are unknown, those of its change sums are not
                        c_exact = True
                        c_windows = {}
                        if "window" in c_by:
                            w = stats.windows[it.window]
                            width = (86400.0 if w.every == "1D" else 28 * 86400.0
                                     if w.every == "1M" else float(w.every_days) * 86400.0)
                            c_windows[it.window] = SimpleNamespace(keys=np.empty(
                                int(math.ceil(n_steps * float(dt or 0.0) / width)) + 1))
                            c_exact = False
                        c_table = None
                        if "cohort" in c_by:
                            c_table = {"cohort": np.empty(cohorts[0])}
                            c_exact = c_exact and cohorts[1]
                        c_shapes = item._change_shapes(c_windows, c_table, three_d)
                        c_mark = "" if c_exact else "at most "
                    c_n = _prod(c_shapes["change_n"][1])
                    c_b = sum(_prod(s_) * 8 for _d, s_ in c_shapes.values())
                    c_bins = f"{c_mark}{c_n} bins ({c_mark}{format_bytes(c_b)})"
                c_q = ", ".join(f"{q} {quants[f'change_{q}'].quantum:g}" for q in c_props)
                change_str = (f"; change sums of {', '.join(c_props)} by [{', '.join(c_by)}], "
                              f"{c_bins}, quanta {c_q}")
            out.append(
                head
                + f"{n_e} field{'s' if n_e != 1 else ''} x "
                + f"{n_l} level{'s' if n_l != 1 else ''}, "
                + f"{n_h} hold{'s' if n_h != 1 else ''}, "
                + f"{n_v} distinct value{'s' if n_v != 1 else ''}, "
                + f"{bins_str}, "
                + f"state {sp_str} B per particle (needs the particle count)"
                + f"{rows_str}{cap_str}{tail}{props_str}"
                + x_str + change_str
            )
        elif it.type == "field_excursions":
            n_e = int(meta.fields[it.options["field"]][0])
            n_l = len(it.options["levels"])
            n_o = len(it.options["offsets"])
            n_d = len(it.options["duration_edges_days"]) - 1
            n_c = len(item._end_causes())
            sp = int(item.state_bytes(1))
            bins_str = (unknown if unknown is not None
                        else f"{mark}{bins} bins ({mark}{format_bytes(nbytes)})")
            out.append(
                head
                + f"{n_e} field{'s' if n_e != 1 else ''} x "
                + f"{n_l} level{'s' if n_l != 1 else ''}, "
                + f"{n_o} offset{'s' if n_o != 1 else ''} ({n_o + 1} offset bins), "
                + f"{n_d} duration bin{'s' if n_d != 1 else ''}, "
                + f"{n_c} end causes, "
                + f"{bins_str}, "
                + f"state {sp} B per particle (needs the particle count){tail}"
            )
        elif it.type == "regions":
            src_name = it.options["source_labels"]["labels"]
            reg_known = (meta.n_labels.get(it.labels) is not None
                         and meta.n_labels.get(src_name) is not None)
            state_parts = ["16 B per particle and layer"]
            if it.options.get("first_entries", True):
                state_parts.append("1 B per 8 regions")
            if it.options.get("per_particle", False):
                state_parts.append("50 B per particle and region")
            state_str = " + ".join(state_parts) + " (needs the particle count)"
            rows_str = ", rows 63 B + 8 per property" if it.options.get("log", False) else ""
            if reg_known:
                n_reg = int(item._n_regions)
                n_src = int(item._n_sources)
                prefix = (f"{n_reg} region{'s' if n_reg != 1 else ''} x "
                          f"{n_src} source{'s' if n_src != 1 else ''}, ")
            else:
                prefix = ""
            bins_str = (unknown if unknown is not None
                        else f"{mark}{bins} bins ({mark}{format_bytes(nbytes)})")
            out.append(head + f"{prefix}{bins_str}, state {state_str}{rows_str}{tail}")
        elif it.type == "age_moments":
            n_ages = len(it.options["ages_days"])
            blocks: List[str] = []
            if it.options.get("displacement", False):
                blocks.append("displacement")
            if it.options.get("across") is not None:
                blocks.append("across")
            if it.options.get("along") is not None:
                blocks.append("along")
            if it.options.get("velocity", False):
                blocks.append("velocity")
            if it.options.get("davis", False):
                blocks.append("davis")
            sp = int(item.state_bytes_for(1, three_d=three_d))
            if unknown is not None:
                body = unknown
            else:
                n_arr = len(shapes)
                body = (f"{mark}{bins} bins, {n_arr} array{'s' if n_arr != 1 else ''}, "
                        f"{mark}{format_bytes(nbytes)}{exact_b}")
            out.append(
                head
                + f"{n_ages} age{'s' if n_ages != 1 else ''}, "
                + f"blocks {', '.join(blocks)}, "
                + f"{body}, "
                + f"state {sp} B per particle{tail}"
            )
        elif it.type == "pair_separation":
            q = quants.get("separation") if quants is not None else None
            body = _pair_item_body(
                it.options,
                bins=(unknown if unknown is not None
                      else f"{mark}{bins} bins ({mark}{format_bytes(nbytes)})"),
                n_pairs=int(pairs_obj.n) if pairs_obj is not None and pairs_obj.known else None,
                quantum=None if q is None else q.quantum, units=None if q is None else q.units)
            out.append(head + body + tail)
        elif it.type == "sums":
            n_arr = len(shapes)
            out.append(
                head
                + f"{mark}{bins} bins, {n_arr} array{'s' if n_arr != 1 else ''}, "
                + f"{mark}{format_bytes(nbytes)}{exact_b}{tail}"
            )
        elif it.type == "face_transports":
            body = (unknown if unknown is not None
                    else f"{mark}{bins} bins{bin_parts}, {mark}{format_bytes(nbytes)}{exact_b}")
            out.append(head + f"{item.describe()}, {body}{tail}")
        else:
            out.append(head + f"{mark}{bins} bins, {mark}{format_bytes(nbytes)}{exact_b}{tail}")
    _info_headroom(config, stats, built, ds, n_steps=n_steps, dt=dt, three_d=three_d)
    if stats.weights is not None and stats.weights.property is not None:
        out.extend(_info_dynamic_weights(config, stats.weights, run_properties))
    elif stats.weights is not None:
        out.append("    " + _info_weights(config, stats.weights))
    if pairs_line is not None:
        out.append("    " + pairs_line)
    if stats.groups is not None:
        gvals = groups_stub.get("values")
        if gvals is not None:
            ng = int(len(gvals))
            out.append(f"    groups: {stats.groups.file}, {ng} group{'s' if ng != 1 else ''}")
        else:
            out.append(f"    groups: {stats.groups.file}, groups known at run start "
                       "(no group_values attribute)")
    if stats.classes is not None:
        out.append(f"    classes: {int(stats.classes.count)} (seed {int(stats.classes.seed)})")
    if stats.end_record:
        out.append(f"    end record: {38 if track_reason else 37} B per particle")
    if stats.variables:
        out.append(f"    variables: {', '.join(stats.variables)} "
                   "(resident snapshots: known at run start)")
    ts_convention = getattr(getattr(config, "data", None), "ts_convention", "eos80")
    for dname, dspec in stats.derived.items():
        theta, salinity = str(dspec["theta"]), str(dspec["salinity"])
        t_units = None
        if ds is not None:
            try:
                t_units = (getattr(ds[theta], "attrs", None) or {}).get("units")
            except (KeyError, TypeError, ValueError):
                t_units = None
        out.append("    " + derived_line(dname, theta, salinity, t_units, ts_convention))
    if seed_grid_line is not None:
        out.append(seed_grid_line)
    if stats.items:
        out.append(
            f"    parallel partials: up to {format_bytes(PARTIAL_MAX_TOTAL_BYTES)} "
            f"({PARTIAL_MAX_TOTAL_BYTES} B, shared across threads)"
        )
    if n_steps is None:
        out.append("    peak memory: printed by the run (needs time.n_steps)")
    else:
        out.append("    peak memory: printed by the run (with the per-particle state and the "
                   "buffers of every realization)")
    out.extend(alive_only_lines(stats, declared_codes))
    return out


__all__ = [
    "STATISTICS_FORMAT",
    "BY_KEYS",
    "ITEM_TYPES",
    "FACE_FAMILIES",
    "COHORT_KEYS",
    "SNAPSHOT_MAX_AGES",
    "AGE_MOMENTS_MAX_AGES",
    "BUILTIN_QUANTITIES",
    "DISPLACEMENT_QUANTITIES",
    "PAIR_QUANTITIES",
    "PROPERTY_QUANTITIES",
    "BEYOND_MAX",
    "GridSpec",
    "LabelsSpec",
    "WindowSpec",
    "AgeBinsSpec",
    "ReleaseTimeSpec",
    "ReleaseDepthSpec",
    "ReleaseLabelSpec",
    "CohortSpec",
    "WeightsSpec",
    "QuantitySpec",
    "FieldSpec",
    "ReferenceSpec",
    "GroupsSpec",
    "ClassesSpec",
    "PairsSpec",
    "ItemSpec",
    "TrajectorySelection",
    "StatisticsConfig",
    "Destinations",
    "parse_statistics",
    "check_label_per_entry",
    "check_along_across",
    "store_format",
    "added_read_vars",
    "snapshot_steps",
    "resolve_destination",
    "check_destinations",
    "memory_estimate",
    "inputs_estimate",
    "format_bytes",
    "info_lines",
    "horizontal_velocity_uses",
    "check_velocity_terms",
]
