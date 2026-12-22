"""The statistics store: a Zarr v3 directory of immutable parts.

Layout::

    <store>.zarr/
      zarr.json                         root group; attributes written once, at creation
      rows/<stream>/p<seq:08d>/<column> one 1-D array per column, one chunk; never rewritten
                                        (``<stream>``: the item name for its unnamed
                                        stream, ``<item>__<name>`` for a named one)
      gen_<N:06d>/dense/<item>/<array>  the dense snapshot of generation N with the
                                        coordinate arrays of the item
      gen_<N:06d>/tables/<item>/<array> the end-of-store tables of N (``_set``: the
                                        particle indices and the cohorts)
      gen_<N:06d>/record/zarr.json      the generation record: a group whose
                                        attributes are the record

Nothing is ever written over: a generation writes a new ``gen_<N>`` tree, a
row part a new ``p<seq>`` group.  :meth:`StatisticsStore.commit_generation`
writes, in this order, the buffered rows (each buffer becomes one new part),
the dense snapshot, the tables and the record; the record is written to a
temporary file, synced and renamed into place.  A generation is complete when
its record file exists, parses and holds its own number; readers use a store
only through one complete generation, and row parts that its record does not
list are ignored.  :meth:`StatisticsStore.retire_generation` removes the
record of an older generation first, then its tree.
:meth:`StatisticsStore.reopen` continues a store from one complete
generation: every other generation and every row part it does not list are
removed, and the streams continue from its parts.

Row parts are sorted by the canonical key ``(particle, *subkey, g, ordinal)``
(a jobs-merged store: by job first, each part holding the rows of one job);
the subkey of a stream is zero, one or more columns.
:func:`iter_canonical_rows` merges the parts of a generation in that order,
one particle range at a time, in memory bounded by its ``chunk_rows``
(:func:`merge_sorted_parts`).

The root attribute ``kelp_statistics_format`` is 1 or 2
(:data:`SUPPORTED_FORMATS`; ``config.store_format`` decides which a run
writes); the layout above is the same in both.

``_fault(point)`` is called at the kill points of the commit protocol
(``"rows"``, ``"snapshot"``, ``"tables"``, ``"record"``, ``"retire"``; the
restart writer calls it with ``"restart"``).  It does nothing; tests replace
it to simulate a killed process.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid as _uuid
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, \
    Tuple, Union

import numpy as np

from .base import DenseArray, StateArray
from .flags import item_types, table_flags

__all__ = ["EVENT_FLUSH_ROWS", "CANONICAL_KEY", "STORE_FORMAT", "SUPPORTED_FORMATS",
           "EventStream", "stream_id",
           "StatisticsStore", "complete_generations", "read_record", "read_generation",
           "iter_canonical_rows", "merge_sorted_parts", "ROW_INDEX_MAX"]

#: Rows a stream buffers before it writes them as one part (the most rows of a part).
EVENT_FLUSH_ROWS = 1_000_000
#: The canonical order of event rows; ``job`` only in a jobs-merged store,
#: ``subkey`` stands for the stream's subkey columns (zero or more).
CANONICAL_KEY = ("job", "particle", "subkey", "g", "ordinal")
#: The ``kelp_statistics_format`` of a store whose section needs nothing of
#: format 2 (the default of :meth:`StatisticsStore.create`).
STORE_FORMAT = 1
#: The values of the root attribute ``kelp_statistics_format`` this version
#: writes and reads.
SUPPORTED_FORMATS = (1, 2)
#: The most entries of the coarse index of a merge of row parts (every
#: stride-th particle of every part; the stride grows with the total rows).
ROW_INDEX_MAX = 1 << 22
#: Largest Zarr chunk of a dense or table array, in bytes.
DENSE_CHUNK_BYTES = 16 * 1024 * 1024

_RECORD_FILE = "zarr.json"
_GEN_PREFIX = "gen_"


def _fault(point: str) -> None:
    """A kill point of the commit protocol; does nothing (tests replace it)."""
    return None


def is_supported_format(fmt: object) -> bool:
    """Whether ``fmt`` (a root attribute ``kelp_statistics_format``) is one of
    :data:`SUPPORTED_FORMATS` (a whole number, never a boolean)."""
    return isinstance(fmt, int) and not isinstance(fmt, bool) and fmt in SUPPORTED_FORMATS


def _formats_text() -> str:
    """``"format 1"`` or ``"formats 1 and 2"``: what this version reads."""
    f = [str(v) for v in SUPPORTED_FORMATS]
    if len(f) == 1:
        return f"format {f[0]}"
    return "formats " + ", ".join(f[:-1]) + " and " + f[-1]


def format_refusal(fmt: object) -> str:
    """The text of the refusal of a store whose ``kelp_statistics_format`` is
    not one of :data:`SUPPORTED_FORMATS`.

    Parameters
    ----------
    fmt : object
        The store's root attribute ``kelp_statistics_format``.

    Returns
    -------
    str
        For a whole number above the largest of :data:`SUPPORTED_FORMATS`:
        the store was written by a newer KELP version, which one reads it and
        which formats this version reads; for anything else: not a format of
        the statistics store, and the formats this version reads.
    """
    if isinstance(fmt, int) and not isinstance(fmt, bool) and fmt > max(SUPPORTED_FORMATS):
        return (f"kelp_statistics_format {fmt}: the store was written by a newer KELP version "
                f"that reads format {fmt}; this version reads {_formats_text()}. A newer "
                f"KELP version is needed to read it")
    return (f"kelp_statistics_format {fmt!r} is not a format of the statistics store; this "
            f"version reads {_formats_text()}")


def stream_id(item: str, name: Optional[str] = None) -> str:
    """The id of a row stream: ``item`` for the item's unnamed stream,
    ``<item>__<name>`` for a named one (its parts live at ``rows/<id>/``)."""
    return str(item) if name is None else f"{item}__{name}"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _gen_name(n: int) -> str:
    return f"{_GEN_PREFIX}{int(n):06d}"


def _jsonable(obj: Any) -> Any:
    """``obj`` with numpy scalars and arrays as plain Python values (JSON-ready)."""
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.str_):
        return str(obj)
    return obj


def _is_text(a: np.ndarray) -> bool:
    return a.dtype.kind in "USOT"


def _native(a: np.ndarray) -> np.ndarray:
    """A numeric array in native byte order (text arrays are returned as they are).

    Zarr reads every array back in native order, so an array of the other
    order is converted once, before the checksum and the write.
    """
    if _is_text(a) or a.dtype.isnative:
        return a
    return a.astype(a.dtype.newbyteorder("="))


def _text_array(a: Any) -> np.ndarray:
    """A text array as a numpy unicode array (``<U``), whatever it was stored as."""
    a = np.asarray(a)
    return np.array([str(x) for x in a.reshape(-1).tolist()], dtype=str).reshape(a.shape)


def _sha256_update(h, item: str, name: str, a: np.ndarray) -> None:
    """Add one array to the hash ``h`` by the rule of :func:`_sha256_arrays`."""
    a = np.asarray(a)
    if _is_text(a):
        dtype = "str"
        payload = json.dumps([str(x) for x in a.reshape(-1).tolist()],
                             ensure_ascii=False).encode("utf-8")
    else:
        dtype = a.dtype.str
        payload = np.ascontiguousarray(a).tobytes()
    head = json.dumps([item, name, dtype, list(a.shape), len(payload)])
    h.update(head.encode("utf-8"))
    h.update(b"\0")
    h.update(payload)


def _sha256_arrays(entries: Iterable[Tuple[str, str, np.ndarray]]) -> str:
    """SHA-256 over arrays in sorted ``(item, name)`` order.

    Each array contributes its item and name, its dtype string, its shape and
    its C-order bytes; a text array contributes ``"str"`` and the UTF-8 JSON
    of its values in C order (the bytes of a unicode array depend on its
    itemsize, which a reader cannot recover).
    """
    h = hashlib.sha256()
    for item, name, a in sorted(entries, key=lambda e: (e[0], e[1])):
        _sha256_update(h, item, name, a)
    return h.hexdigest()


def _chunks(shape: Sequence[int], itemsize: int) -> Tuple[int, ...]:
    """Chunk shape of at most :data:`DENSE_CHUNK_BYTES`: trailing axes whole,
    the leading axes cut (every chunk length at least 1)."""
    chunks = [max(1, int(n)) for n in shape]
    limit = max(1, DENSE_CHUNK_BYTES // max(1, int(itemsize)))
    for i in range(len(chunks)):
        if math.prod(chunks) <= limit:
            break
        inner = math.prod(chunks[i + 1:])
        if inner >= limit:
            chunks[i] = 1
        else:
            chunks[i] = max(1, limit // inner)
            break
    return tuple(chunks)


def _write_array(group, name: str, data: Any, dims: Sequence[str],
                 attrs: Optional[Dict[str, Any]] = None, *, one_chunk: bool = False):
    """Create the array ``name`` in ``group`` and write ``data`` into it.

    Text arrays are written as variable-length UTF-8 strings.  Every chunk is
    written, also one equal to the fill value (no chunk is left implicit).
    """
    a = np.asarray(data)
    dims = tuple(str(d) for d in dims)
    if len(dims) != a.ndim:
        raise ValueError(f"statistics store: array {name!r} has {a.ndim} dims, "
                         f"{len(dims)} dim names were given ({dims})")
    kw: Dict[str, Any] = dict(shape=a.shape, dimension_names=dims,
                              attributes=_jsonable(attrs or {}),
                              config={"write_empty_chunks": True})
    if _is_text(a):
        a = _text_array(a)
        arr = group.create_array(name, dtype=str,
                                 chunks=tuple(max(1, int(n)) for n in a.shape), **kw)
    else:
        chunks = (tuple(max(1, int(n)) for n in a.shape) if one_chunk
                  else _chunks(a.shape, a.dtype.itemsize))
        arr = group.create_array(name, dtype=a.dtype, chunks=chunks, **kw)
    if a.size:
        arr[...] = a
    return arr


def _read_array(arr) -> np.ndarray:
    a = np.asarray(arr[...])
    return _text_array(a) if _is_text(a) else a


def _dim_names(arr) -> Tuple[str, ...]:
    names = arr.metadata.dimension_names
    return tuple(str(d) for d in names) if names is not None else ()


def _remove_tree(directory: str) -> None:
    """Remove ``directory`` and everything below it (files first, bottom up)."""
    for dirpath, _dirnames, filenames in os.walk(directory, topdown=False):
        for f in filenames:
            os.remove(os.path.join(dirpath, f))
        os.rmdir(dirpath)


def _remove_generation_dir(gdir: str) -> None:
    """Remove a ``gen_<N>`` directory: its record file first (the generation
    is then no longer complete), then its tree."""
    rec = os.path.join(gdir, "record", _RECORD_FILE)
    if os.path.lexists(rec):
        os.remove(rec)
    _remove_tree(gdir)


def _record_path(path: str, n: int) -> str:
    return os.path.join(path, _gen_name(n), "record", _RECORD_FILE)


def _load_record_file(path: str, n: int) -> Optional[dict]:
    """The attributes of generation ``n``'s record, or None when it is not complete."""
    try:
        with open(_record_path(path, n), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    attrs = meta.get("attributes")
    if not isinstance(attrs, dict):
        return None
    gen = attrs.get("kelp_statistics_generation")
    if isinstance(gen, bool) or not isinstance(gen, int) or gen != int(n):
        return None
    return attrs


# ---------------------------------------------------------------------------
# Event streams
# ---------------------------------------------------------------------------

def _sort_keys(cols: Mapping[str, np.ndarray],
               key_columns: Sequence[str]) -> Tuple[np.ndarray, ...]:
    """The ``np.lexsort`` keys of the canonical order ``(particle, *key_columns,
    g, ordinal)``: least significant first, so the subkey columns reversed."""
    return ((cols["ordinal"], cols["g"]) + tuple(cols[c] for c in reversed(tuple(key_columns)))
            + (cols["particle"],))


class EventStream:
    """One row stream of an item: buffered, written as immutable sorted parts.

    Parameters
    ----------
    store : StatisticsStore
    item : str
        The item's name.
    columns : dict
        Column name -> dtype, in the order the columns are written.  Must
        hold ``particle``, ``g``, ``ordinal``, the subkey columns and the
        step columns.
    subkey : str or sequence of str
        The columns that order the rows of one particle before ``g``, most
        significant first (``"line"`` for crossings; ``[]`` for none).  A
        single column given as text is recorded as text, as in the stores of
        format 1; a sequence is recorded as a list.
    name : str, optional
        The stream's name; None for the item's unnamed stream.
    step_columns : sequence of str
        The columns that hold global steps (a jobs merge rebases them where
        they are >= 0); default ``("g",)``.

    Attributes
    ----------
    id : str
        The stream id (:func:`stream_id`): the parts live at ``rows/<id>/``.
    key_columns : tuple of str
        The subkey columns.
    parts : list of tuple
        ``(part name, rows, g_min, g_max)`` of every part written so far;
        a fifth element, the job key, for the parts written after
        :meth:`set_job` (a jobs merge).
    """

    def __init__(self, store: "StatisticsStore", item: str, columns: Dict[str, np.dtype],
                 subkey: Union[str, Sequence[str]], *, name: Optional[str] = None,
                 step_columns: Sequence[str] = ("g",)) -> None:
        self.store = store
        self.item = str(item)
        self.name = None if name is None else str(name)
        self.id = stream_id(self.item, self.name)
        self.columns: Dict[str, np.dtype] = {str(k): np.dtype(v) for k, v in columns.items()}
        if isinstance(subkey, str):
            self.subkey: Union[str, List[str]] = str(subkey)
            self.key_columns: Tuple[str, ...] = (self.subkey,)
        else:
            self.subkey = [str(c) for c in subkey]
            self.key_columns = tuple(self.subkey)
        self.step_columns: Tuple[str, ...] = tuple(str(c) for c in step_columns)
        key = ("particle",) + self.key_columns + ("g", "ordinal")
        missing = [c for c in key if c not in self.columns]
        if missing:
            raise ValueError(f"statistics store: the rows of stream {self.id!r} lack the "
                             f"column(s) {', '.join(missing)} of the canonical key "
                             f"({', '.join(key)})")
        missing = [c for c in self.step_columns if c not in self.columns]
        if missing or "g" not in self.step_columns:
            raise ValueError(f"statistics store: the step columns {list(self.step_columns)} of "
                             f"stream {self.id!r} must include 'g' and be columns of its rows "
                             f"(missing: {', '.join(missing) or 'g'})")
        if "job" in self.columns:
            raise ValueError(f"statistics store: the rows of stream {self.id!r} may not have "
                             "a 'job' column; the job of a part is in the record")
        self.parts: List[Tuple[Any, ...]] = []
        self.job: Optional[int] = None
        self._buf: List[Dict[str, np.ndarray]] = []
        self._n = 0
        self._seq = 0

    @property
    def buffered(self) -> int:
        """Rows appended and not yet written."""
        return self._n

    def append(self, rows: Dict[str, np.ndarray]) -> None:
        """Buffer ``rows`` (one array per column, equal lengths); every
        :data:`EVENT_FLUSH_ROWS` buffered rows are written as one part."""
        if set(rows) != set(self.columns):
            raise ValueError(f"statistics store: rows of stream {self.id!r} have the columns "
                             f"{sorted(rows)}; valid: {sorted(self.columns)}")
        cols = {c: np.asarray(rows[c]).astype(dt, copy=False).reshape(-1)
                for c, dt in self.columns.items()}
        sizes = {a.size for a in cols.values()}
        if len(sizes) != 1:
            raise ValueError(f"statistics store: rows of stream {self.id!r} have columns of "
                             f"different lengths {sorted(sizes)}")
        n = sizes.pop()
        if n == 0:
            return
        self._buf.append(cols)
        self._n += n
        limit = max(1, int(EVENT_FLUSH_ROWS))
        if self._n < limit:
            return
        merged = self._take_buffer()
        start, total = 0, merged["particle"].size
        while total - start >= limit:
            self._write_part({c: a[start:start + limit] for c, a in merged.items()})
            start += limit
        if start < total:
            self._buf = [{c: a[start:].copy() for c, a in merged.items()}]
            self._n = total - start

    def _take_buffer(self) -> Dict[str, np.ndarray]:
        buf, self._buf, self._n = self._buf, [], 0
        if len(buf) == 1:
            return buf[0]
        return {c: np.concatenate([b[c] for b in buf]) for c in self.columns}

    def flush(self) -> None:
        """Write the buffered rows as one part (nothing when the buffer is empty)."""
        self._flush(None)

    def set_job(self, job: Optional[int]) -> None:
        """Write the buffered rows, then tag every later part with ``job`` (a
        jobs merge: each part holds the rows of one job, whose key is the
        fifth element of the part's record entry)."""
        self._flush(None)
        self.job = None if job is None else int(job)

    def _flush(self, on_first_array: Optional[Callable[[], None]]) -> None:
        if self._n == 0:
            return
        self._write_part(self._take_buffer(), on_first_array)

    def _write_part(self, cols: Dict[str, np.ndarray],
                    on_first_array: Optional[Callable[[], None]] = None) -> None:
        """Sort ``cols`` by ``(particle, *subkey, g, ordinal)`` and write them as
        the next part ``p<seq>``, one single-chunk array per column."""
        order = np.lexsort(_sort_keys(cols, self.key_columns))
        n = int(order.size)
        self._seq += 1
        name = f"p{self._seq:08d}"
        group = self.store._group(f"rows/{self.id}").create_group(name)
        for i, (col, dt) in enumerate(self.columns.items()):
            _write_array(group, col, cols[col][order].astype(dt, copy=False), ("row",),
                         one_chunk=True)
            if i == 0 and on_first_array is not None:
                on_first_array()
        g = cols["g"]
        entry: Tuple[Any, ...] = (name, n, int(g.min()), int(g.max()))
        self.parts.append(entry if self.job is None else entry + (self.job,))


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class StatisticsStore:
    """A statistics store being written by one run.

    Create it with :meth:`create`, or continue an existing one from a
    complete generation with :meth:`reopen`; :meth:`stream` registers the
    event rows of an item, :meth:`commit_generation` writes a generation and
    :meth:`retire_generation` removes an older one.

    Attributes
    ----------
    path : str
    uuid : str
        The store's ``store_uuid`` (a new uuid4 per created store).
    """

    def __init__(self, path: str, store_uuid: str, root) -> None:
        self.path = str(path)
        self.uuid = str(store_uuid)
        self._root = root
        self._streams: Dict[str, EventStream] = {}
        #: The record of the generation a reopened store continues (None for a
        #: created store): the streams registered later start from its parts.
        self._seed: Optional[dict] = None

    @property
    def first_step(self) -> int:
        """The store's first global step: its root attribute ``leg_first_step`` (0 without it)."""
        return int(self._root.attrs.get("leg_first_step", 0))

    @classmethod
    def reopen(cls, path: str, *, store_uuid: str, generation: int) -> "StatisticsStore":
        """The store at ``path``, reopened to continue from its complete
        generation ``generation``.

        Refused (``ValueError``, before anything is removed) when the store's
        ``store_uuid`` is not ``store_uuid`` or generation ``generation`` is
        not complete.  Then every other ``gen_<N>`` directory is removed (its
        record file first, then its tree: the later ones a killed job
        committed after the checkpoint, and the older ones), and every row
        part directory that the generation's record does not list.  The
        streams registered later (:meth:`stream`) start from the parts the
        record lists, and their next part number follows the largest listed
        one.  The root attributes are not rewritten.  A kill during the
        removals leaves the generation as it was; reopening again repeats
        them.
        """
        import zarr

        path = str(path)
        n = int(generation)
        try:
            root = zarr.open_group(path, mode="r+")
            attrs = dict(root.attrs)
        except Exception as exc:  # no store at the path
            raise ValueError(f"statistics store {path}: cannot be reopened "
                             f"({type(exc).__name__}: {exc}); valid: the store the checkpoint "
                             "names") from None
        fmt = attrs.get("kelp_statistics_format")
        if not is_supported_format(fmt):
            raise ValueError(f"statistics store {path}: {format_refusal(fmt)}")
        got = attrs.get("store_uuid")
        if got != str(store_uuid):
            raise ValueError(f"statistics store {path}: not the store of this checkpoint (its "
                             f"store_uuid {got}, the checkpoint names {store_uuid}); valid: "
                             "the store the checkpoint was written with")
        record = read_record(path, n)
        keep = _gen_name(n)
        for name in sorted(os.listdir(path)):
            digits = name[len(_GEN_PREFIX):]
            if (name == keep or not name.startswith(_GEN_PREFIX) or len(digits) != 6
                    or not digits.isdigit()):
                continue
            _remove_generation_dir(os.path.join(path, name))
        listed = {str(sid): {str(e[0]) for e in entries}
                  for sid, entries in (record.get("rows") or {}).items()}
        rows_dir = os.path.join(path, "rows")
        if os.path.isdir(rows_dir):
            for sid in sorted(os.listdir(rows_dir)):
                sdir = os.path.join(rows_dir, sid)
                if not os.path.isdir(sdir):
                    continue
                own = listed.get(sid, set())
                for part in sorted(os.listdir(sdir)):
                    pdir = os.path.join(sdir, part)
                    if part not in own and os.path.isdir(pdir):
                        _remove_tree(pdir)
        st = cls(path, str(got), root)
        st._seed = record
        return st

    @classmethod
    def create(cls, path: str, root_attrs: Dict[str, object], *,
               fmt: int = STORE_FORMAT) -> "StatisticsStore":
        """A new, empty store at ``path``; an existing tree there is removed first.

        The root attributes are ``root_attrs`` with ``kelp_statistics_format
        = fmt`` (one of :data:`SUPPORTED_FORMATS`) and a new ``store_uuid``;
        they are written once, here.
        """
        import shutil

        import zarr

        if not is_supported_format(fmt):
            raise ValueError(f"statistics store: kelp_statistics_format {fmt!r} is not written "
                             f"by this version; valid: {', '.join(map(str, SUPPORTED_FORMATS))}")
        path = str(path)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.remove(path)
        store_uuid = str(_uuid.uuid4())
        attrs = dict(_jsonable(root_attrs))
        attrs["kelp_statistics_format"] = int(fmt)
        attrs["store_uuid"] = store_uuid
        root = zarr.open_group(path, mode="w", zarr_format=3, attributes=attrs)
        return cls(path, store_uuid, root)

    def _group(self, rel: str):
        """The group at ``rel`` below the root, created (with its parents) when missing."""
        g = self._root
        for part in rel.split("/"):
            g = g.require_group(part)
        return g

    def stream(self, item: str, columns: Dict[str, np.dtype],
               subkey: Union[str, Sequence[str]], *, name: Optional[str] = None,
               step_columns: Sequence[str] = ("g",)) -> EventStream:
        """Register a row stream of ``item`` (``rows/<id>/``, :func:`stream_id`).

        See :class:`EventStream` for the arguments.  The record lists the
        stream under its id with ``subkey`` and ``columns``; a stream with a
        name or with a list subkey also records ``item``, ``stream`` (its
        name) and ``step_columns``.
        """
        sid = stream_id(item, name)
        if sid in self._streams:
            what = "a row stream" if name is None else f"a row stream {name!r}"
            raise ValueError(f"statistics store: item {item!r} already has {what} ({sid!r})")
        s = EventStream(self, item, columns, subkey, name=name, step_columns=step_columns)
        self._group(f"rows/{sid}")
        entries = (self._seed.get("rows") or {}).get(sid) if self._seed is not None else None
        if entries:
            s.parts = [(str(e[0]),) + tuple(int(x) for x in e[1:]) for e in entries]
            s._seq = max(int(str(e[0])[1:]) for e in entries)
        self._streams[sid] = s
        return s

    @property
    def streams(self) -> Dict[str, EventStream]:
        """The registered row streams by stream id."""
        return dict(self._streams)

    def commit_generation(self, n: int, *, covered: Tuple[int, int],
                          dense: Dict[str, Dict[str, DenseArray]],
                          coords: Dict[str, Dict[str, np.ndarray]],
                          item_attrs: Dict[str, Dict[str, object]],
                          tables: Dict[str, Dict[str, StateArray]],
                          coverage: Dict[str, dict],
                          coord_dims: Optional[Dict[str, Dict[str, str]]] = None) -> dict:
        """Write generation ``n`` and return its record.

        In this order: (1) every stream's buffer becomes one new part; (2) the
        dense snapshot with the coordinates under ``gen_<n>/dense/<item>/``;
        (3) the tables under ``gen_<n>/tables/<item>/``, their coded columns
        with ``flag_values`` and ``flag_meanings``
        (:func:`kelp.statistics.flags.table_flags`); (4) the record, to a
        temporary file in ``gen_<n>/record/``, synced, renamed into place.
        ``_fault`` is called once in each: after the first array of (1) and
        (2) (at their end when they write none), after (3) and (4) complete.
        Numeric arrays of the other byte order are converted to native order
        once, before the checksums and the write.

        Parameters
        ----------
        n : int
            The generation number (``gen_<n>`` must not exist yet).
        covered : (int, int)
            ``(g_first, g_last)``; ``g_last = g_first - 1`` when no step ran.
        dense : dict
            Item -> array name -> :class:`~kelp.statistics.base.DenseArray`.
        coords : dict
            Item -> coordinate name -> 1-D array.
        item_attrs : dict
            Item -> attributes of its dense group.
        tables : dict
            Item (``_set`` for the set) -> name -> :class:`~kelp.statistics.base.StateArray`.
        coverage : dict
            Item -> the fields of its :class:`~kelp.statistics.clock.Coverage`.
        coord_dims : dict, optional
            Item -> coordinate name -> its dim (default: the coordinate's own name).

        Returns
        -------
        dict
            The record (the attributes of ``gen_<n>/record``).
        """
        n = int(n)
        g_first, g_last = int(covered[0]), int(covered[1])
        if g_last < g_first - 1:
            raise ValueError(f"statistics store: covered steps ({g_first}, {g_last}) end "
                             "before they start")
        gen = _gen_name(n)
        if os.path.lexists(os.path.join(self.path, gen)):
            raise ValueError(f"statistics store {self.path}: {gen} exists already")
        coord_dims = coord_dims or {}

        # 1. the rows
        fired = [False]

        def rows_fault() -> None:
            if not fired[0]:
                fired[0] = True
                _fault("rows")
        for s in self._streams.values():
            s._flush(rows_fault)
        if not fired[0]:
            _fault("rows")

        # checksums, from memory, before anything of the generation is written
        snap_entries: List[Tuple[str, str, np.ndarray]] = []
        snap_arrays: Dict[str, List[Tuple[str, np.ndarray, Tuple[str, ...], str]]] = {}
        for item in sorted(set(dense) | set(coords)):
            arrays = []
            for name, da in dense.get(item, {}).items():
                arrays.append((name, _native(np.asarray(da.data)), tuple(da.dims), "dense"))
            cd = coord_dims.get(item, {})
            for name, c in coords.get(item, {}).items():
                c = _native(np.asarray(c))
                if c.ndim != 1:
                    raise ValueError(f"statistics store: coordinate {name!r} of item {item!r} "
                                     f"has {c.ndim} dims; valid: 1")
                arrays.append((name, c, (str(cd.get(name, name)),), "coordinate"))
            names = [a[0] for a in arrays]
            if len(set(names)) != len(names):
                raise ValueError(f"statistics store: item {item!r} has a coordinate and a "
                                 f"dense array of the same name ({sorted(names)})")
            snap_arrays[item] = arrays
            snap_entries += [(item, name, a) for name, a, _d, _r in arrays]
        table_arrays = {item: {name: (_native(np.asarray(sa.data)), tuple(sa.dims))
                               for name, sa in t.items()} for item, t in tables.items()}
        table_entries = [(item, name, a) for item, t in table_arrays.items()
                         for name, (a, _d) in t.items()]
        snapshot_sha256 = _sha256_arrays(snap_entries)
        tables_sha256 = _sha256_arrays(table_entries)

        # 2. the dense snapshot
        fired[0] = False
        dense_root = self._group(f"{gen}/dense")
        for item, arrays in snap_arrays.items():
            grp = dense_root.create_group(item, attributes=_jsonable(item_attrs.get(item, {})))
            item_coords = [(name, dims) for name, _a, dims, role in arrays
                           if role == "coordinate"]
            for name, a, dims, role in arrays:
                attrs: Dict[str, Any] = {"kelp_role": role}
                if role == "dense":
                    aux = [c for c, cdims in item_coords
                           if c not in dims and set(cdims) <= set(dims)]
                    if aux:
                        attrs["coordinates"] = " ".join(aux)
                _write_array(grp, name, a, dims, attrs)
                if not fired[0]:
                    fired[0] = True
                    _fault("snapshot")
        if not fired[0]:
            _fault("snapshot")

        # 3. the tables
        tables_root = self._group(f"{gen}/tables")
        root_attrs = dict(self._root.attrs)
        types = item_types(root_attrs)
        for item in sorted(table_arrays):
            grp = tables_root.create_group(item)
            for name, (a, dims) in table_arrays[item].items():
                _write_array(grp, name, a, dims, table_flags(
                    item, name, types.get(item), root_attrs=root_attrs,
                    item_attrs=item_attrs.get(item, {})))
        _fault("tables")

        # 4. the record
        rows = {}
        streams = {}
        for sid, s in self._streams.items():
            rows[sid] = [[str(p[0])] + [int(x) for x in p[1:]] for p in s.parts]
            info: Dict[str, Any] = {"subkey": s.subkey,
                                    "columns": [[c, dt.str] for c, dt in s.columns.items()]}
            if s.name is not None or not isinstance(s.subkey, str):
                info.update(item=s.item, stream=s.name, step_columns=list(s.step_columns))
            streams[sid] = info
        record = {
            "kelp_statistics_generation": n,
            "covered_steps": [g_first, g_last],
            "rows": rows,
            "streams": streams,
            "coverage": _jsonable(coverage),
            "snapshot_sha256": snapshot_sha256,
            "tables_sha256": tables_sha256,
        }
        self._write_record(n, record)
        _fault("record")
        return record

    def _write_record(self, n: int, record: dict) -> None:
        """The record group's metadata file: temporary file, fsync, ``os.replace``."""
        rec_dir = os.path.join(self.path, _gen_name(n), "record")
        os.makedirs(rec_dir, exist_ok=True)
        text = json.dumps({"zarr_format": 3, "node_type": "group",
                           "attributes": _jsonable(record)}, indent=2, allow_nan=False)
        tmp = os.path.join(rec_dir, f".{_RECORD_FILE}.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, os.path.join(rec_dir, _RECORD_FILE))

    def retire_generation(self, n: int) -> None:
        """Remove generation ``n``: its record file first, then its tree.

        Refused (``ValueError``) when no later generation is complete: the
        store must keep one complete generation.
        """
        _fault("retire")
        n = int(n)
        if not any(k > n for k in complete_generations(self.path)):
            raise ValueError(f"statistics store {self.path}: generation {n} is the last "
                             "complete generation; a generation is retired only after a "
                             "later one is complete")
        _remove_generation_dir(os.path.join(self.path, _gen_name(n)))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def complete_generations(path: str) -> List[int]:
    """The numbers of the complete generations of the store at ``path``, ascending.

    A generation is complete when ``gen_<N>/record/zarr.json`` exists, parses
    and names generation ``N``.
    """
    try:
        names = os.listdir(path)
    except OSError:
        return []
    out = []
    for name in names:
        if not name.startswith(_GEN_PREFIX):
            continue
        digits = name[len(_GEN_PREFIX):]
        if len(digits) != 6 or not digits.isdigit():
            continue
        n = int(digits)
        if _load_record_file(path, n) is not None:
            out.append(n)
    return sorted(out)


def _resolve_generation(path: str, n: Optional[int]) -> int:
    if n is None:
        gens = complete_generations(path)
        if not gens:
            raise ValueError(f"statistics store {path}: no complete generation")
        return gens[-1]
    return int(n)


def read_record(path: str, n: int) -> dict:
    """The record of generation ``n`` (``ValueError`` when it is not complete)."""
    rec = _load_record_file(path, int(n))
    if rec is None:
        raise ValueError(f"statistics store {path}: generation {int(n)} is not complete "
                         f"(complete: {complete_generations(path) or 'none'})")
    return rec


def read_generation(path: str, n: Optional[int] = None, *, verify: bool = True,
                    keep_table: Optional[Callable[[str, str, Tuple[str, ...]], bool]] = None
                    ) -> dict:
    """One complete generation of a store.

    Parameters
    ----------
    path : str
    n : int, optional
        The generation; ``None``: the latest complete one.
    verify : bool
        Compare the SHA-256 of the snapshot and of the tables with the record.
    keep_table : callable, optional
        ``keep_table(item, name, dims)``: whether a table array is returned.
        Every table array is still read (and with ``verify`` hashed), one at
        a time; the others are dropped once read.  ``None``: all are returned.

    Returns
    -------
    dict
        ``{"record", "root_attrs", "dense": {item: {name: (array, dims)}},
        "coords": {item: {name: (array, dims)}}, "item_attrs": {item: dict},
        "tables": {item: {name: (array, dims)}}}``; text arrays as numpy
        unicode arrays.

    Raises
    ------
    ValueError
        No complete generation, generation ``n`` not complete, an array of
        the generation unreadable, or (``verify``) a checksum that differs;
        the message names the generation.
    """
    import zarr

    n = _resolve_generation(path, n)
    record = read_record(path, n)
    gen = _gen_name(n)
    root = zarr.open_group(path, mode="r")
    root_attrs = dict(root.attrs)
    dense: Dict[str, Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]] = {}
    coords: Dict[str, Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]] = {}
    item_attrs: Dict[str, dict] = {}
    tables: Dict[str, Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]] = {}
    tab_hash = None
    try:
        gen_grp = root[gen]
        if "dense" in gen_grp:
            for item, grp in sorted(gen_grp["dense"].groups()):
                item_attrs[item] = dict(grp.attrs)
                d, c = {}, {}
                for name, arr in sorted(grp.arrays()):
                    target = c if arr.attrs.get("kelp_role") == "coordinate" else d
                    target[name] = (_read_array(arr), _dim_names(arr))
                dense[item], coords[item] = d, c
        if "tables" in gen_grp and keep_table is None:
            for item, grp in sorted(gen_grp["tables"].groups()):
                tables[item] = {name: (_read_array(arr), _dim_names(arr))
                                for name, arr in sorted(grp.arrays())}
        elif "tables" in gen_grp:
            # sorted (item, name): the order of _sha256_arrays
            tab_hash = hashlib.sha256()
            for item, grp in sorted(gen_grp["tables"].groups()):
                kept = {}
                for name, arr in sorted(grp.arrays()):
                    a, dims = _read_array(arr), _dim_names(arr)
                    if verify:
                        _sha256_update(tab_hash, item, name, a)
                    if keep_table(item, name, dims):
                        kept[name] = (a, dims)
                    del a
                if kept:
                    tables[item] = kept
    except Exception as exc:  # a damaged chunk or a missing array of a complete record
        raise ValueError(f"statistics store {path}: generation {n} cannot be read "
                         f"({type(exc).__name__}: {exc})") from None
    if verify:
        snap = _sha256_arrays(
            [(item, name, a) for src in (dense, coords) for item, arrays in src.items()
             for name, (a, _dims) in arrays.items()])
        if snap != record.get("snapshot_sha256"):
            raise ValueError(f"statistics store {path}: generation {n}: the dense snapshot "
                             "differs from its checksum in the record (a damaged or edited "
                             "chunk)")
        if tab_hash is not None:
            tab = tab_hash.hexdigest()
        else:
            tab = _sha256_arrays([(item, name, a) for item, arrays in tables.items()
                                  for name, (a, _dims) in arrays.items()])
        if tab != record.get("tables_sha256"):
            raise ValueError(f"statistics store {path}: generation {n}: the tables differ "
                             "from their checksum in the record (a damaged or edited chunk)")
    return {"record": record, "root_attrs": root_attrs, "dense": dense, "coords": coords,
            "item_attrs": item_attrs, "tables": tables}


def iter_canonical_rows(path: str, item: str, n: Optional[int] = None, *,
                        stream: Optional[str] = None,
                        chunk_rows: int = EVENT_FLUSH_ROWS) -> Iterator[Dict[str, np.ndarray]]:
    """The rows of one stream of ``item`` in a complete generation, in canonical order.

    ``stream`` names the stream (None: the item's unnamed stream); the rows
    are those of the stream id :func:`stream_id` ``(item, stream)``.

    Only the parts listed in the generation's record are read, merged by
    :func:`merge_sorted_parts`: a coarse index of every part (every
    stride-th particle, read part by part) chooses particle ranges of at
    most about ``chunk_rows`` rows in all parts together (about half of it
    on average); range by range, the slice of every part with rows in it is
    read, concatenated and sorted by ``(particle, *subkey, g, ordinal)``
    (``np.lexsort``).  Memory is of the order of ``chunk_rows`` rows plus
    the index, whatever the total; the blocks, not the rows, depend on
    ``chunk_rows``.  A part is one chunk, read whole by every range with
    rows in it, so the parts of a run (interleaved particles) are read about
    ``2 * total rows / chunk_rows`` times, and the parts of a merged store
    (canonical order, parts of ``EVENT_FLUSH_ROWS`` rows) about ``1 + 2 *
    EVENT_FLUSH_ROWS / chunk_rows`` times: about three times at the default
    ``chunk_rows``, about 1.5 times at the merge tool's ``4 *
    EVENT_FLUSH_ROWS``.  In a jobs-merged store (part entries with a fifth
    element, the job key) the jobs are gone through in ascending key, each
    over its own parts, and every yielded block has a ``job`` column.

    One particle with more than ``chunk_rows`` rows makes its range larger
    than ``chunk_rows``.

    Yields
    ------
    dict
        Column name -> array; consecutive blocks continue the canonical order.
    """
    n = _resolve_generation(path, n)
    record = read_record(path, n)
    sid = stream_id(item, stream)
    entries = record.get("rows", {}).get(sid)
    if entries is None:
        what = f"item {item!r}" if stream is None else f"stream {stream!r} of item {item!r}"
        raise ValueError(f"statistics store {path}: generation {n} has no rows of {what} "
                         f"(stream id {sid!r}); stream ids with rows: "
                         f"{sorted(record.get('rows', {}))}")
    info = record["streams"][sid]
    subkey = info["subkey"]
    columns = [(c, np.dtype(dt)) for c, dt in info["columns"]]
    chunk_rows = max(1, int(chunk_rows))
    jobs: Dict[Optional[int], List[Tuple[str, int]]] = {}
    for e in entries:
        job = int(e[4]) if len(e) > 4 else None
        jobs.setdefault(job, []).append((str(e[0]), int(e[1])))
    if len(jobs) > 1 and None in jobs:
        raise ValueError(f"statistics store {path}: generation {n}: the parts of stream "
                         f"{sid!r} mix entries with and without a job key")
    base = os.path.join(path, "rows", sid)
    for job in sorted(jobs, key=lambda j: -1 if j is None else j):
        parts = [(os.path.join(base, name), nrows, f"statistics store {path}: part {sid}/{name}")
                 for name, nrows in jobs[job]]
        for out in merge_sorted_parts(parts, columns, subkey, chunk_rows=chunk_rows):
            if job is not None:
                out = {"job": np.full(out["particle"].size, job, dtype=np.int64), **out}
            yield out


def _part_particles(zarr, directory: str, nrows: int, label: str) -> np.ndarray:
    """The ``particle`` column of one part, checked against its record entry."""
    pc = np.asarray(zarr.open_group(directory, mode="r")["particle"][...])
    if pc.size != nrows:
        raise ValueError(f"{label} holds {pc.size} rows, its record entry says {nrows}")
    return pc


def merge_sorted_parts(parts: Sequence[Tuple[str, int, str]],
                       columns: Sequence[Tuple[str, np.dtype]],
                       subkey: Union[str, Sequence[str]], *,
                       chunk_rows: int = EVENT_FLUSH_ROWS) -> Iterator[Dict[str, np.ndarray]]:
    """Row parts, each sorted by ``(particle, *subkey, g, ordinal)``, merged
    in that order, one particle range at a time, in bounded memory.

    The parts may come from several stores (a merge of stores).  No part is
    held open, and no part's ``particle`` column outlives its own pass:

    1. part by part, the ``particle`` column is read and checked against the
       part's row count; every ``stride``-th value and the last one are kept
       (the coarse index), with ``stride = max(1, chunk_rows // (2 *
       n_parts), ceil(total rows / ROW_INDEX_MAX))``;
    2. from the sorted index, every ``per_range``-th value (``per_range =
       max(n_parts, chunk_rows // stride - n_parts)``) and the largest one
       are the upper particles of the ranges;
    3. part by part, the ``particle`` column is read again and
       ``np.searchsorted(..., side="right")`` gives the part's row offsets at
       the upper particles;
    4. range by range, the slice of every part with rows in it is read,
       concatenated and sorted (``np.lexsort``, stable: rows of equal key
       keep the order of the parts).

    A range holds at most about ``(per_range + n_parts) * stride`` rows,
    that is ``chunk_rows`` while ``2 * n_parts * stride <= chunk_rows``, and
    on average about ``per_range * stride`` (half of ``chunk_rows`` while the
    stride is ``chunk_rows // (2 * n_parts)``); the rows of one particle are
    never split, so a particle with more rows makes its range larger.  When
    ``chunk_rows`` holds fewer than two index entries per part
    (``chunk_rows < 2 * n_parts``, or a stride raised by ``ROW_INDEX_MAX``),
    ``per_range`` stays ``n_parts``: a range then holds about ``n_parts *
    stride`` rows on average and up to about twice that, more than
    ``chunk_rows``.
    Memory: the index (at most ``ROW_INDEX_MAX`` values and one per part;
    twice that while the entries of the parts are joined), the offsets
    (``8 * n_parts`` bytes per range, so no more than about the bytes of the
    index), one range and one decoded column.  The output does not depend on
    ``chunk_rows``; the cost does: a part is one chunk, so every range reads
    whole every part that has rows in it.  Interleaved parts (the parts of
    a run) are read about ``2 * total rows / chunk_rows`` times; parts in
    canonical order (a merged store: disjoint particle ranges) about ``1 +
    2 * part rows / chunk_rows`` times (for parts of ``EVENT_FLUSH_ROWS``
    rows about 1.5 times at ``chunk_rows = 4 * EVENT_FLUSH_ROWS`` and about
    three times at ``EVENT_FLUSH_ROWS``; fewer where range ends fall on part
    ends).  The ``particle`` column is read twice more (passes 1 and 3).

    Parameters
    ----------
    parts : sequence of (str, int, str)
        ``(part directory, rows, name in messages)``; parts without rows are
        skipped.
    columns : sequence of (str, numpy.dtype)
        The row columns in their order.
    subkey : str or sequence of str
        The subkey columns, most significant first (one column as text).
    chunk_rows : int
        About how many rows a range holds (at least 1).

    Yields
    ------
    dict
        Column name -> array; consecutive blocks continue the canonical order.

    Raises
    ------
    ValueError
        A part whose ``particle`` column does not hold the rows of its entry
        (before any block is yielded).
    """
    import zarr

    chunk_rows = max(1, int(chunk_rows))
    key_columns = (subkey,) if isinstance(subkey, str) else tuple(subkey)
    parts = [(d, int(nrows), label) for d, nrows, label in parts if int(nrows) > 0]
    if not parts:
        return
    n_parts = len(parts)
    total = sum(nrows for _d, nrows, _label in parts)
    stride = max(1, chunk_rows // (2 * n_parts), -(-total // ROW_INDEX_MAX))
    # pass 1: the coarse index (every stride-th particle of each part and its last)
    kept: List[np.ndarray] = []
    for d, nrows, label in parts:
        pc = _part_particles(zarr, d, nrows, label)
        sample = pc[stride - 1::stride]
        if sample.size == 0 or sample[-1] != pc[-1]:
            sample = np.append(sample, pc[-1])
        kept.append(np.array(sample, copy=True))               # the column itself is dropped
        del pc, sample
    samples = np.concatenate(kept)
    del kept
    samples.sort()                                             # in place
    # a range spans at least one index entry per part: the ranges, and the
    # offsets (one value per part and range), stay within the size of the index
    per_range = max(n_parts, chunk_rows // stride - n_parts)
    uppers = np.unique(samples[per_range - 1::per_range])
    if uppers.size == 0 or uppers[-1] != samples[-1]:
        uppers = np.append(uppers, samples[-1])                # fewer samples than per_range: none
    del samples
    # pass 2: each part's row offsets at the range ends (particle <= upper)
    offsets = np.zeros((n_parts, uppers.size + 1), dtype=np.int64)
    for k, (d, nrows, label) in enumerate(parts):
        pc = _part_particles(zarr, d, nrows, label)
        offsets[k, 1:] = np.searchsorted(pc, uppers, side="right")
        del pc
    del uppers
    for r in range(offsets.shape[1] - 1):
        blocks: Dict[str, List[np.ndarray]] = {c: [] for c, _ in columns}
        filled = False
        for k, (d, _nrows, _label) in enumerate(parts):
            a, b = int(offsets[k, r]), int(offsets[k, r + 1])
            if b <= a:
                continue
            h = zarr.open_group(d, mode="r")
            for c, dt in columns:
                blocks[c].append(np.asarray(h[c][a:b]).astype(dt, copy=False))
            del h
            filled = True
        if not filled:
            continue
        out = {c: (v[0] if len(v) == 1 else np.concatenate(v)) for c, v in blocks.items()}
        del blocks
        order = np.lexsort(_sort_keys(out, key_columns))
        for c in list(out):
            out[c] = out[c][order]
        del order
        yield out
