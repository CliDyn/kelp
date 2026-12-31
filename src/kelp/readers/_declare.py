"""What a reader declares about its model before any file is opened.

A model that needs options of its own in the ``mesh:`` section, older
spellings, or refusals in its own words states them in a
:class:`ReaderDeclaration`; the core asks here and knows no model.  A
declaration lives in a module of its own (``DECLARATION``, named in the
reader's row of ``kelp.readers._KNOWN_READERS``) or is given to
``kelp.readers.register``.  Neither it nor this module imports xarray or a
reader: every configuration asks.
"""
from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass(frozen=True)
class MeshOption:
    """One key of the ``mesh:`` section that belongs to a reader.

    Attributes
    ----------
    name : str
    default : Any
    valid : tuple
        The valid values; empty = any.
    in_every_record : bool
        The run records of every model hold the option (with its default
        where it is another reader's), not only those of its own reader.
    record_default : bool
        False: a record holds the option only where it differs from its default, so a
        run without it keeps the record it had before the option existed.
    """
    name: str
    default: Any
    valid: tuple = ()
    in_every_record: bool = False
    record_default: bool = True


@dataclass(frozen=True)
class EddyVelocityNames:
    """How the files of a model hold its eddy-induced velocity (``data.eddy_velocity``).

    Attributes
    ----------
    var_u, var_v, var_w : str
        The names of the variables, unless the configuration gives others.
    axes : mapping
        Name of a frame the model may write u and v in -> its Euler angles (degrees).
    """
    var_u: str
    var_v: str
    var_w: str
    axes: Mapping[str, Tuple[float, float, float]]


@dataclass(frozen=True)
class ReaderDeclaration:
    """The facts of a reader the core needs before any file is opened.

    Attributes
    ----------
    mesh_options : tuple of MeshOption
    velocity_layout : callable
        The mesh options -> ``"side"`` when the reader delivers velocities on
        the cell sides (``mesh.sides``), else None.
    vertical : callable
        The mesh options -> the form of the layers of a 3-D run, as in the capability table:
        ``"z_level"``; ``"terrain"`` where they follow the bottom
        (:func:`kelp.readers._sides.follow_the_bottom`); ``"sigma"`` where they are the same
        shares of the water column everywhere, or shares that differ from node to node
        (``mesh.sigma_nodes``; both ``mesh.vertical_coord == "sigma"``).
    normalise_yaml : callable, optional
        The mapping of a configuration file -> the same mapping with older
        spellings replaced.
    needs : callable, optional
        ``AppConfig`` -> raises when velocity times depth in metres is not the
        model's transport.  Asked by the tool that weights seeds by transport.
    time_averaging_default : {"mean", "instant"}, optional
        What a run without ``data.time_averaging`` assumes; None: the rule of
        :func:`kelp.readers.default_time_averaging`.  With ``"mean"`` such a run is refused
        where the time bounds of the files put the stamps at the centre of the windows.
    time_stamp_hint : (str, str), optional
        For the warning of such a run: how the model stamps its records, and a
        closing sentence (with its leading space) on the options that say so.
    stamps_centred : bool
        The model stamps a mean at the CENTRE of its averaging window, as the first text of
        ``time_stamp_hint`` says: a run with ``time_averaging: mean`` on files without time
        bounds is warned with that text.
    always_instant : bool
        With ``stamps_centred``: ``time_averaging: instant`` is right for the means of the model as
        for its snapshots.  The warning names it as the remedy, for a single record too.
    var_az : callable, optional
        The mesh options -> None when the reader reads a field of the vertical
        diffusivity (``diffusion.var_az``), else a sentence that says why not.  None:
        it reads no such field.
    var_kh : callable, optional
        The mesh options -> None when the reader reads a field of the horizontal diffusivity
        (``diffusion.var_kh``), one value per node or cell, per column or per layer, else a
        sentence that says why not.  None: it reads no such field.  ``read_scalar_fields``
        delivers it: ``(columns,)``, or a row for each layer of the run; a field on the
        interfaces is refused there or has one row more.
    scalar_files : callable
        The mesh options -> True when the reader takes its scalars from files of
        their own (``data.ncinput_scalars``).
    computes_w : callable
        The mesh options -> True when the reader takes the vertical velocity of a 3-D
        run from the continuity of the flow and reads none from the files.
    w_from_continuity : bool
        The reader reads w from the files, and computes it from u and v with ``mode.w_source: continuity``.
    eddy_velocity : EddyVelocityNames, optional
        The reader adds the eddy-induced velocity of the model to the current
        (``data.eddy_velocity``) and finds it under these names; None: it adds none.
    velocity_terms : bool
        The mesh has its scalars on the nodes and u, v on the nodes or the elements, and the reader is
        checked with modules that add a velocity (wind, waves, oil, ...).  Velocities on the cell sides
        have their own way and need no word here.
    node_streams : bool
        The reader opens auxiliary streams on the nodes of its own mesh, which modules sample as any
        field (:mod:`kelp.readers._node_streams`); not only the sea ice on cells and sides.
    clock_from_files : bool
        The reader places every record from what the files say of their averaging windows, and refuses
        files that do not say it: a run whose clock must be declared needs no key for it.
    """
    mesh_options: Tuple[MeshOption, ...] = ()
    velocity_layout: Callable[[Mapping[str, Any]], Optional[str]] = lambda options: None
    vertical: Callable[[Mapping[str, Any]], str] = lambda options: "z_level"
    normalise_yaml: Optional[Callable[[dict], dict]] = None
    needs: Optional[Callable[[Any], None]] = None
    time_averaging_default: Optional[str] = None
    time_stamp_hint: Optional[Tuple[str, str]] = None
    stamps_centred: bool = False
    always_instant: bool = False
    var_az: Optional[Callable[[Mapping[str, Any]], Optional[str]]] = None
    var_kh: Optional[Callable[[Mapping[str, Any]], Optional[str]]] = None
    scalar_files: Callable[[Mapping[str, Any]], bool] = lambda options: False
    computes_w: Callable[[Mapping[str, Any]], bool] = lambda options: False
    w_from_continuity: bool = False
    eddy_velocity: Optional[EddyVelocityNames] = None
    velocity_terms: bool = False
    node_streams: bool = False
    clock_from_files: bool = False


def origin_as_text(raw: dict) -> dict:
    """``ReaderDeclaration.normalise_yaml`` of a reader with the option ``time_origin``: YAML reads an
    unquoted date as a date, the option is kept as text."""
    mesh = raw.get("mesh")
    origin = mesh.get("time_origin") if isinstance(mesh, dict) else None
    if hasattr(origin, "isoformat"):
        return {**raw, "mesh": {**mesh, "time_origin": origin.isoformat()}}
    return raw


def declaration(mesh_type: str) -> ReaderDeclaration:
    """The declaration of the reader ``mesh_type``; an empty one for a reader
    without, or an unknown name (refused where the reader is looked up)."""
    from . import _DECLARATIONS, _KNOWN_READERS
    if mesh_type not in _DECLARATIONS:
        row = _KNOWN_READERS.get(mesh_type)
        if not isinstance(row, tuple):
            return ReaderDeclaration()
        _DECLARATIONS[mesh_type] = importlib.import_module(row[1], __package__).DECLARATION
    return _DECLARATIONS[mesh_type]


def declared_options() -> Dict[str, Tuple[str, MeshOption]]:
    """``{option name: (mesh type, option)}`` of every reader; of two readers with an option of one
    name the last one stands for both."""
    from . import _DECLARATIONS, _KNOWN_READERS
    return {opt.name: (name, opt) for name in dict.fromkeys([*_KNOWN_READERS, *_DECLARATIONS])
            for opt in declaration(name).mesh_options}


def eddy_velocity_types() -> Tuple[str, ...]:
    """The mesh types whose reader adds an eddy-induced velocity."""
    from . import _DECLARATIONS, _KNOWN_READERS
    return tuple(name for name in dict.fromkeys([*_KNOWN_READERS, *_DECLARATIONS])
                 if declaration(name).eddy_velocity is not None)


def velocity_term_types() -> Tuple[str, ...]:
    """The mesh types that declare ``velocity_terms``."""
    from . import _DECLARATIONS, _KNOWN_READERS
    return tuple(name for name in dict.fromkeys([*_KNOWN_READERS, *_DECLARATIONS])
                 if declaration(name).velocity_terms)


def node_stream_types() -> Tuple[str, ...]:
    """The mesh types that declare ``node_streams``."""
    from . import _DECLARATIONS, _KNOWN_READERS
    return tuple(name for name in dict.fromkeys([*_KNOWN_READERS, *_DECLARATIONS])
                 if declaration(name).node_streams)


def _owners(option: str) -> str:
    """The mesh types with an option of this name, for a message."""
    from . import _DECLARATIONS, _KNOWN_READERS
    return " or ".join(repr(name) for name in dict.fromkeys([*_KNOWN_READERS, *_DECLARATIONS])
                       if any(opt.name == option for opt in declaration(name).mesh_options))


def velocity_layout(mesh_cfg) -> Optional[str]:
    """``"side"`` when the run of ``mesh_cfg`` (a ``MeshConfig``) has its
    velocities on the cell sides, else None."""
    return declaration(mesh_cfg.type).velocity_layout(getattr(mesh_cfg, "options", {}))


def vertical_form(mesh_cfg) -> str:
    """The form of the layers of a 3-D run of ``mesh_cfg`` (a ``MeshConfig``)."""
    return declaration(mesh_cfg.type).vertical(getattr(mesh_cfg, "options", {}))


def resolve_mesh_options(mesh_type: str, options: Mapping[str, Any]) -> Dict[str, Any]:
    """The options of the reader ``mesh_type``, defaults filled in.

    An option of another reader is dropped at its default.

    Raises
    ------
    ValueError
        An invalid value; another reader's option off its default (of either, the message is
        about the type where no reader has that name); a name no reader declares.
    """
    from . import _DECLARATIONS, _KNOWN_READERS, _READERS, no_reader_text
    own = {opt.name: opt for opt in declaration(mesh_type).mesh_options}
    known = declared_options()
    resolved = {name: opt.default for name, opt in own.items()}
    for name, value in options.items():
        if name not in known:
            raise ValueError(f"mesh.options: {name!r} is an option of no reader; valid: "
                             + ", ".join(known))
        opt = own[name] if name in own else known[name][1]
        if value is False and "off" in opt.valid:
            value = "off"       # YAML reads a bare off as False
        refused = (opt.valid and value not in opt.valid) or (name not in own and value != opt.default)
        if refused and mesh_type not in {**_KNOWN_READERS, **_READERS, **_DECLARATIONS}:
            raise ValueError(f"unknown mesh type {mesh_type!r}: {no_reader_text(mesh_type)}")
        if opt.valid and value not in opt.valid:
            raise ValueError(f"mesh.{name} must be {' or '.join(map(repr, opt.valid))}, "
                             f"got {value!r}")
        if name in own:
            resolved[name] = value
        elif value != opt.default:
            raise ValueError(f"mesh.{name} applies to mesh.type {_owners(name)} only")
    return resolved


def split_mesh_section(raw: Mapping[str, Any], fields: Collection[str]) -> Dict[str, Any]:
    """The keys of a file's ``mesh:`` section that are an option of some reader
    and none of the ``fields`` every model has."""
    known = declared_options()
    return {k: v for k, v in raw.items() if k in known and k not in fields}


def record_mesh_section(mesh_cfg) -> Dict[str, Any]:
    """The ``mesh`` section of a record: the fields of ``mesh_cfg`` (a
    ``MeshConfig``), the options of its reader beside them (without those at a
    default that is not recorded), and the options every record holds."""
    section = dataclasses.asdict(mesh_cfg)
    own = section.pop("options")
    for opt in declaration(mesh_cfg.type).mesh_options:
        if not opt.record_default and own.get(opt.name) == opt.default:
            own.pop(opt.name, None)
    section.update({name: opt.default for name, (_, opt) in declared_options().items()
                    if opt.in_every_record})
    return {**section, **own}
