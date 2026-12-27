"""What ``kelp run`` and ``kelp info`` say about the velocities of a run: the variables taken as
u, v and w, their files and the direction of w (:func:`velocity_line`), and a warning when the
files label them the other way round (:func:`exchanged_uv_text`).

A reader that opens u, v and w under names of its own leaves the name in the files in the
attribute ``name_in_files`` of the variable; one that opens them under the names of the files has
the method ``velocity_variables(ds, mode_cfg)``.  What neither says is left out.  The attribute
``turned`` of v says that the reader turns u and v, and from what.
"""
from __future__ import annotations

import inspect
import os
import re
from glob import glob
from pathlib import Path
from typing import Dict, Optional, Tuple

from . import resolve_w_sign
from ._declare import declaration
from ._w_source import no_water_w

__all__ = ["exchanged_uv_text", "velocity_line"]

#: what the ``standard_name`` of the other horizontal component holds
_OTHER = {"u": ("northward", "_y_velocity"), "v": ("eastward", "_x_velocity")}


def _variables(reader, ds, mode_cfg) -> Dict[str, Tuple[str, str]]:
    """``{role: (name in ds, name in the files)}`` of those of u, v and w that are known."""
    if hasattr(reader, "velocity_variables"):
        names = dict(zip("uvw", reader.velocity_variables(ds, mode_cfg)))
        return {role: (name, str(ds[name].attrs.get("name_in_files", name)))
                for role, name in names.items() if name in ds.variables}
    return {role: (role, str(ds[role].attrs["name_in_files"])) for role in "uvw"
            if role in ds.variables and "name_in_files" in ds[role].attrs}


def _path(da, role: str, data_cfg) -> Path:
    """The file a variable comes from, else what the configuration gives for it."""
    return Path(os.path.abspath(str(da.encoding.get("source") or getattr(data_cfg, f"ncinput_{role}", "")
                                    or data_cfg.ncinput)))


def _called(path: Path, others) -> str:
    """The end of ``path`` that no other one of ``others`` has: its name, with folders where
    needed."""
    for n in range(1, len(path.parts)):
        end = path.parts[-n:]
        if all(o == path or o.parts[-n:] != end for o in others):
            break
    return "/".join(end)


def _file(reader, da, role: str, data_cfg, called: str) -> Optional[str]:
    """The name of the file a variable comes from (``called``, :func:`_called`), with its folder
    when the configuration names that one; None when it is not known."""
    own = getattr(data_cfg, f"ncinput_{role}", "")
    spec = own or data_cfg.ncinput
    several = isinstance(spec, (list, tuple)) or any(c in str(spec) for c in "*?[")
    source = da.encoding.get("source")
    if source:
        source, folder = Path(str(source)), Path(str(spec))
        if several:
            n = sum(len(glob(str(s))) for s in ([spec] if isinstance(spec, str) else spec))
            return called + (", the first of its files" if n > 1 else "")
        if source.parent != folder:
            return called
        years = re.sub(r"\d{4}(?=\.(nc|zarr)$)", "[0-9]" * 4, source.name)      # one file a year
        first = ", the first of its files" if len(list(folder.glob(years))) > 1 else ""
        return f"{source.name}{first} in {folder.name}/"
    if several or (not own and role != "w" and "u_path" in inspect.signature(reader.open_dataset).parameters):
        return None             # one of several files, or beside those of data.ncinput
    return called


def velocity_line(reader, ds, config) -> Optional[str]:
    """One line, ``Velocity: u = uo, v = vo (cur.nc), w = wo (w.nc, positive up)``.

    Parameters
    ----------
    reader : reader class
    ds : xr.Dataset
        The opened dataset of the run.
    config : AppConfig

    Returns
    -------
    str or None
        None when the reader names no velocity.
    """
    mode, found, parts = config.mode, _variables(reader, ds, config.mode), []
    paths = {role: _path(ds[name], role, config.data) for role, (name, _) in found.items()}
    files = {role: _file(reader, ds[name], role, config.data, _called(paths[role], paths.values()))
             for role, (name, _) in found.items()}
    for role in "uv":
        if role in found:
            alone = role == "v" or files.get("v") != files["u"]
            parts.append(f"{role} = {found[role][1]}"
                         + (f" ({files[role]})" if alone and files[role] else ""))
    if parts and "v" in found and "turned" in ds[found["v"][0]].attrs:
        parts[-1] += f", {ds[found['v'][0]].attrs['turned']}"
    if parts and mode.Fdrift3D and not no_water_w(mode):
        if declaration(config.mesh.type).computes_w(config.mesh.options):
            parts.append("w from the flow through the sides of the cells")
        elif "w" in found:
            name, in_files = found["w"]
            up = resolve_w_sign(ds[name], mode, "up") < 0       # "up": the default of every reader
            parts.append(f"w = {in_files} (" + (f"{files['w']}, " if files["w"] else "")
                         + f"positive {'up' if up else 'down'})")
    return f"  {'Velocity:':<19}{', '.join(parts)}" if parts else None


def exchanged_uv_text(reader, ds, config) -> Optional[str]:
    """The warning when the ``standard_name`` of the variable taken as u is that of a northward
    or y velocity, or that of v is one of an eastward or x velocity; else None."""
    wrong = []
    for role, (name, in_files) in _variables(reader, ds, config.mode).items():
        label = str(ds[name].attrs.get("standard_name", ""))
        if any(part in label for part in _OTHER.get(role, ())):
            wrong.append(f"{in_files} is taken as {role}, but its standard_name is {label}")
    if not wrong:
        return None
    return ("; ".join(wrong) + ": u is the velocity to the east or along x, v that to the north or "
            "along y. Exchange mode.var_u and mode.var_v, unless the label in the file is wrong")
