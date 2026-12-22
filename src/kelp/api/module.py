"""The protocols a physics module and an observer follow.

A module is any class with the members below (structural typing: no KELP
base class is needed).  ``parse_config`` is a classmethod that returns a
configured instance; every other method is evaluated on that instance.
Methods added in later versions of KELP are optional, each with a
documented default, so a module written against this version stays valid.
"""
from __future__ import annotations

from typing import Any, ClassVar, Mapping, Protocol, Sequence

from ..core.properties import PropertySpec
from .specs import BackwardPolicy, FieldRequirement, KernelSpec, Resources

__all__ = ["REQUIRED_ATTRIBUTES", "REQUIRED_METHODS", "Module", "Observer"]

#: class attributes every module has
REQUIRED_ATTRIBUTES = ("name", "version", "module_id")
#: methods every module has
REQUIRED_METHODS = ("parse_config", "canonical_config", "properties", "required_fields",
                    "resources", "backward_policy", "rng_streams", "kernels")


class Module(Protocol):
    """A physics module. parse_config returns a configured instance; every other method is evaluated
    on that instance. Methods added in later versions are optional, each with a documented default.

    ``version`` names the module's code: change it whenever the module's declarations (properties
    and their initial values, resources, hooks) or its behaviour change. Runs record and compare
    the version and the canonical settings, never the code.

    Optional methods (looked up on the instance; a module without them gets the default):

    - ``boundaries() -> Boundaries``: the outcomes at the sea surface and the bed, checked
      against ``boundary.surface`` and ``boundary.bottom`` in ``resources().writes``; default
      ``Boundaries()`` (both ``CLAMP_ALIVE``).
    - ``proposals() -> Sequence[Tuple[int, int]]``: the ``(status, reason)`` pairs the module
      may propose (any reason 0-10), checked against ``status.proposal`` in
      ``resources().writes``; default ``()``.
    - ``backward_proposals() -> Sequence[Tuple[int, int]]``: the pairs of ``proposals()`` the
      module's ``post_step`` kernel may propose in a backward run (``mode.time_dir < 0``); a
      backward run with any other proposal of such a module is refused, and a pair that
      ``proposals()`` does not give is refused in either direction; default ``()`` (no
      proposal runs backward).
    - ``preflight(context) -> Preflight``: the module's checks and constants before any output,
      from the run's ``PreflightContext``; default ``Preflight()``.
    - ``attributes(preflight, run_substeps) -> Mapping[str, Any]``: global attributes of the
      trajectory store, from the module's ``Preflight`` and the run's ``RunSubsteps``; default none.
      A name the core writes, a ``restart_`` name or another module's name is refused."""
    name: ClassVar[str]
    version: ClassVar[str]
    module_id: ClassVar[int]

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Module": ...

    def canonical_config(self) -> Mapping[str, Any]: ...

    def properties(self) -> Sequence[PropertySpec]:
        """The module's per-particle properties; one with ``to_write`` (the default) is written
        to the trajectory output at every record (float dtypes only)."""
        ...

    def required_fields(self) -> Sequence[FieldRequirement]: ...

    def resources(self) -> Resources: ...

    def backward_policy(self) -> BackwardPolicy: ...

    def rng_streams(self) -> Mapping[str, int]: ...

    def kernels(self) -> Sequence[KernelSpec]: ...


class Observer(Protocol):
    """Documented only: no code of this version calls it. It is the shape planned for
    observers; the trajectory writer and the in-run statistics do not implement it yet."""

    def update(self, prev, state, step, fields=None) -> None: ...

    def checkpoint(self) -> Mapping[str, Any]: ...

    def restore(self, saved: Mapping[str, Any]) -> None: ...

    def merge(self, others: Sequence["Observer"]) -> "Observer": ...
