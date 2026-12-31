"""The field of the vertical diffusivity of a run (``numerics.diffusion.var_az``) in the readers of
models with the normal velocity on cell sides: which variable it is, where it must lie, one record.

It must lie at the cell centres, at the interfaces of the layers: one row for the top of each layer,
or one for every interface.  :func:`~kelp.readers._sides.az_at_interfaces` takes it down to the floor
of each cell.  A reader makes an :class:`AzField` when it opens the files and hands it to
:func:`with_az`; :func:`record_az` and :func:`check_az` read the records.
"""
from __future__ import annotations

import warnings
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

from ..core.config import az_kick_runs
from ._records import held, with_dims
from ._sides import az_at_interfaces, gather

#: ``standard_name`` of a diffusivity by which particles are mixed
_CF_NAMES = tuple(f"ocean_vertical_{what}diffusivity" for what in ("", "heat_", "salt_", "tracer_"))


def wanted(mode_cfg, diffusion) -> Optional[str]:
    """``diffusion.var_az`` of a 3-D run with the vertical kick, else None."""
    return diffusion.var_az if getattr(mode_cfg, "Fdrift3D", False) and az_kick_runs(diffusion) else None


def off_interfaces(depth: np.ndarray, zw: np.ndarray, axis: str) -> Optional[str]:
    """Why values at the depths ``depth`` (m, down), one per layer or per interface, do not lie on the
    interfaces ``zw`` of the layers within a tenth of a layer; None where they do."""
    K, thick = zw.size - 1, np.diff(zw)
    if not (np.abs(depth - zw[:depth.size]) > 0.1 * np.append(thick, thick[-1])[:depth.size]).any():
        return None
    centres = ((zw[:-1] < depth[:K]) & (depth[:K] < zw[1:])).all()
    return (f"lies on the layer centres ({axis})" if centres else
            f"lies at other depths than the interfaces of the mesh ({axis})")


def off_levels(var, axis: Optional[str], depth: Callable, zw: Optional[np.ndarray],
               named: bool = False) -> Optional[str]:
    """:func:`off_interfaces` for a variable of a file.

    Parameters
    ----------
    var : xr.Variable or xr.DataArray
    axis : str, optional
        The dimension of its levels, None without one.
    depth : callable
        Gives the depths (m, down) of the levels, None where the file has none.
    zw : np.ndarray, (K+1,), optional
        The interfaces of the layers; None: only the name tells.
    named : bool
        The name of the axis is that of the interfaces.
    """
    if axis is None:
        return "has no levels"
    rows = var.sizes[axis]
    if zw is not None and rows not in (zw.size - 1, zw.size):
        return f"has {rows} levels ({axis}), the mesh has {zw.size - 1} layers"
    z = None if zw is None else depth()
    if z is not None:
        return off_interfaces(np.asarray(z, dtype=np.float64), zw, axis)
    return None if named else f"has levels ({axis}) that are not known as the interfaces of the layers"


class AzField:
    """``diffusion.var_az`` in the files of a run, from the opening of the files on.

    Parameters
    ----------
    head : str
        What the messages of the reader begin with, without the colon.
    name : str
        ``diffusion.var_az``.
    raws, own_raws : list of xr.Dataset
        The files of ``data.ncinput`` and of ``data.ncinput_scalars``.
    usual : sequence of str
        What the model calls the diffusivities of heat, salt and tracers.
    off : callable
        ``off(raw, variable)``: why a variable of the file ``raw`` does not lie at the cell centres on
        the interfaces of the layers, None where it does.
    momentum : sequence of str
        What the model calls its viscosity, where the attributes do not say it.

    Raises
    ------
    ValueError
        No file holds the variable.

    Warns
    -----
    RuntimeWarning
        The variable is a viscosity.
    """

    def __init__(self, head: str, name: str, raws: list, own_raws: list, usual: Sequence[str],
                 off: Callable, momentum: Sequence[str] = ()):
        self.head, self.name, self.usual, self.off = head, name, usual, off
        self.raws = [*raws, *own_raws]
        raw = next((r for r in self.raws if name in r.variables), None)
        if raw is None:
            there = [v for r in self.raws for v in map(r.variables.get, r.data_vars) if off(r, v) is None]
            fit = self._fit()
            raise ValueError(
                f"{head}: diffusion.var_az: {name} is not in the files of data.ncinput"
                f"{' and data.ncinput_scalars' if own_raws else ''}, which hold "
                f"{held(self.raws, lambda v: any(v is t for t in there))}; "
                + (f"take {fit}" if fit else "take the constant az_const instead"))
        said = " ".join(str(raw[name].attrs.get(k, "")) for k in ("long_name", "standard_name", "description"))
        if name in momentum or any(w in f"{name} {said}".lower() for w in ("viscosity", "momentum")):
            fit = self._fit()
            warnings.warn(f"numerics.diffusion.var_az: {name} is a viscosity, the mixing of momentum. "
                          "Particles are mixed like salt and heat, by "
                          + (f"{fit}, which these files hold: take {fit}" if fit else
                             f"{' or '.join(usual) or 'a diffusivity'}, which these files do not hold"),
                          RuntimeWarning, stacklevel=2)

    def _fit(self) -> str:
        """The diffusivities of tracers in the files that lie where they must, for a message."""
        first = {str(n): r for r in reversed(self.raws) for n in r.data_vars}
        labelled = [n for n, r in first.items() if r[n].attrs.get("standard_name") in _CF_NAMES]
        return " or ".join(n for n in dict.fromkeys([*self.usual, *sorted(labelled)])
                           if n in first and n != self.name and self.off(first[n], first[n].variables[n]) is None)

    def variable(self, da: xr.DataArray, cells: Tuple[int, ...], dims: Tuple[str, ...]) -> xr.Variable:
        """The variable, joined over its files, with the dimensions ``("time", "z_az", *dims)``; refused
        unless it lies on the ``cells`` (their numbers along ``dims``), on the interfaces of the layers."""
        raw = next(r for r in self.raws if self.name in r.variables)
        why = self.off(raw, raw.variables[self.name])
        if why is None and da.shape[-len(cells):] != tuple(cells):
            has, want = (" x ".join(map(str, n)) for n in (da.shape[-len(cells):], cells))
            why = f"has {has} points, the mesh {want} cells"
        if why is not None:
            fit = self._fit()
            raise ValueError(
                f"{self.head}: diffusion.var_az: {self.name} {why}; A_z must be given at the cell centres, at "
                "the interfaces of the layers. Values inside the layers are not averaged to them: a thin "
                "layer without mixing would be lost. Take "
                + (fit or (f"{' or '.join(self.usual)} of the model, or " if self.usual else "")
                   + "the constant az_const"))
        return with_dims(da, ("time", "z_az", *dims))


def with_az(az: Optional[AzField], names: Optional[Sequence[str]], sampled: Optional[Sequence[str]],
            take: Callable, cells: Tuple[int, ...], dims: Tuple[str, ...],
            first: Callable = lambda da, found: None) -> tuple:
    """``names`` and ``take`` of :func:`~kelp.readers._records.open_scalars` with the diffusivity.

    ``az``: None in a run without one, which gets both back as they are.  Where ``sampled`` names the
    variable too, ``take`` decides whether it can be sampled.  ``first(da, found)``: refusals of the
    reader for every variable.
    """
    if az is None:
        return names, take

    def take_either(da, found):
        if da.name != az.name:
            return take(da, found)
        first(da, found)
        out = az.variable(da, cells, dims)
        return take(da, found) if az.name in (sampled or ()) else out

    return [*(names or ()), az.name], take_either


def read_az(ds: xr.Dataset, timestep: int, mesh, var_az: str) -> np.ndarray:
    """``VelocityField.az`` of one record (:func:`~kelp.readers._sides.az_at_interfaces`)."""
    rec = ds[var_az].isel(time=timestep).values
    return az_at_interfaces(gather(rec.reshape(len(rec), -1), mesh.reader_data.cells[:mesh.sides.n_wet]),
                            mesh.sides, var_az, f"the record of {ds['time'].values[timestep]}")


def record_az(ds, timestep, mesh, mode_cfg, diffusion) -> Optional[np.ndarray]:
    """:func:`read_az` of a run that mixes by a field, else None."""
    var_az = wanted(mode_cfg, diffusion)
    return read_az(ds, timestep, mesh, var_az) if var_az else None


def check_az(mesh, ds, var_az: str, records) -> None:
    """Refuse a diffusivity without a number in the water at one of ``records``, the first ones of the
    run: ``check_var_az`` of a reader."""
    for record in records:
        read_az(ds, record, mesh, var_az)
