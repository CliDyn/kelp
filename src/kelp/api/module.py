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

    - ``for_run(shape) -> Module``: the configured instance for the run's ``RunShape`` (its
      vertical coordinate, ``mode.sigma_layer``, ``mode.sigma_mean`` and
      ``mode.uv_vertical``), called once after
      ``parse_config`` and before any other method (looked up on the class); every later step
      reads the instance it returns.  It returns an instance of exactly the module's class with
      the same canonical configuration (anything else is refused, ``TypeError``) and may refuse
      the run with a ``ValueError``; default: the parsed instance itself.
    - ``initial_pairs() -> Sequence[Tuple[int, int]]``: the ``(status, reason)`` pairs the
      module's ``init_particles`` kernel may give a particle at its release, each of ``ALIVE``
      or ``SURFACED`` with a reason 0-12; non-empty exactly when the module writes the resource
      ``status.initial``.  The pairs join the run's declared statuses and reasons as the
      proposals do; default ``()``.
    - ``capability_name() -> str``: the name the capability matrix matches the module by (a
      module that runs in several modes may name its mode, e.g. ``"sea_ice/pure"``); default
      the module's ``name``.
    - ``kernels_under_ice() -> Sequence[KernelSpec]``: the kernels of a run with particles below
      the base of an ice shelf (``PreflightContext.under_ice``), in place of ``kernels()``: the
      same hooks and outputs, but they may read ``under_ice``, for a module that takes the light
      of the sun from the time and the position; default: ``kernels()``.
    - ``leg_summary(arrays) -> Optional[str]``: one line for the run log at the end of each leg,
      from the live arrays of the module's properties (``arrays``: name -> array) and
      ``arrays["status"]``, the final status of every particle, or None for no line; a
      ``warnings.warn`` in it is the run's closing warning; default: no line.
    - ``leg_monitor(dt) -> object or None``: a fresh observer of one leg of a run with the step
      ``dt`` (s): its ``update(arrays)`` runs once per step, after the ``post_step`` kernels
      have written and before the statuses are settled, and gets the live properties, ``arrays["status0"]`` (the status at the step start),
      ``arrays["status"]`` (after stranding) and, where the run samples ice at the step end, the
      samples those kernels read (``ice_conc``, ``ice_conc_ok``, ...); its ``summary() ->
      Optional[str]`` gives a line after the one of ``leg_summary``.  It lives in memory only
      (never in a restart: a resumed run observes its own leg); default: none.
    - ``refuses_resuspension() -> Optional[str]``: a reason (a non-empty text) why a beached
      particle of the module must not return to the water, or None.  With a reason, a run with
      ``numerics.beaching.enabled: true`` and ``numerics.beaching.resuspension`` other than
      ``never`` is refused when the configuration is loaded; default None.
    - ``releases_settled() -> bool``: a ``SETTLED`` particle of the module can move again (a grain
      lifted off the bed).  Such a particle then reaches ``time.max_age_days`` as one in the water
      does, and the ``failures`` statistic counts ``settled_to_alive``; default False.
    - ``backward_refusal() -> Optional[str]``: the text that refuses a backward run
      (``mode.time_dir < 0``) of a module whose ``backward_policy()`` is ``REFUSE``, with the
      setting that allows one; it stands before the checks of the module's outcomes and
      proposals.  Default None: the texts of those checks.
    - ``bed_map() -> Optional[Tuple[str, str, str]]``: the map of the sea bed the module asks
      for, ``(name in data.maps, "footprint" | "centre", property)``, or None (the default: the
      bed of the mesh).  ``depth_nn`` of every ``post_step`` kernel of the run is then the depth
      of the map where it has a value, with ``"footprint"`` the least one within half of the
      length that the float64 ``property`` of the module holds (m) at the step start; ground
      above 1 m counts as 1 m.  ``depth_map_ok`` tells the kernels of this module where.
    - ``harmonics() -> Optional[Tuple[str, str, Tuple[str, ...], str]]``: the atlas of tidal currents the
      module asks for, ``(name, folder, constituents, "zero" | "nearest")`` (the last: the tide where the atlas has no
      value), or None (the default).  Its requirements on
      the stream ``"harmonic constants"`` are then the vector ``u_tide``/``v_tide`` (``active_stage``, m/s),
      ``tide_own`` (``passive_step``; its ``field_ok`` says whether the atlas itself has a value at the
      step start) and in 3-D
      ``tide_stretch`` (``passive_step``, 1/s: the change of ``ln H`` along the way of the tide during
      the step) and ``tide_sink`` (``passive_step``, m/s: the part of the base of the ice).

    - ``boundaries() -> Boundaries``: the outcomes at the sea surface and the bed, checked
      against ``boundary.surface`` and ``boundary.bottom`` in ``resources().writes``; default
      ``Boundaries()`` (both ``CLAMP_ALIVE``).
    - ``proposals() -> Sequence[Tuple[int, int]]``: the ``(status, reason)`` pairs the module
      may propose (any reason 0-12), checked against ``status.proposal`` in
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
      A name the core writes, a ``restart_`` name or another module's name is refused.
    - ``reads_ts_convention() -> bool``: whether the module's result depends on
      ``data.ts_convention`` (``PreflightContext.ts_convention``).  With ``True`` a ``teos10`` run
      records the convention in its run record and its statistics compatibility record, so a
      resumed run or a merge with the other convention is refused; default ``False``.

    Optional class attribute ``PATH_KEYS`` (a tuple of str; default ``()``): the keys of the
    module's section that hold a file path.  ``load_config`` resolves them as the other paths of
    the configuration (``~`` expanded, a relative path taken from the configuration's folder),
    so ``parse_config`` gets an absolute path.  A value that is not a non-empty text is passed
    on as it is.

    Kernels (``kernels()``) attach to the driven hooks of ``kelp.api.HOOK_INPUTS``; at most one
    ``update_state``, one ``velocity_add``, one ``velocity_lock`` and one ``post_resolve`` kernel
    per module.

    - **Velocity lock.** A ``velocity_lock`` kernel (``KernelSpec(..., vel_lock_kind="state")``)
      returns per particle ``alpha`` (0 or 1) and optionally ``kh_scale`` (0 or 1) from the
      particle's state at the step start; ``alpha = 1`` moves the particle with the ice velocity
      of the run's ``masked_uv`` requirement, ``kh_scale = 0`` takes its horizontal diffusion kick
      back.  Its module writes ``velocity.lock`` (and ``diffusion.kh_scale`` exactly when the
      kernel has the output ``kh_scale``); the run needs a ``masked_uv`` field requirement.
      With ``vel_lock_kind="field"`` the kernel runs at every integrator stage for the particles
      whose step-start status is in ``KernelSpec.statuses`` (``ALIVE``, ``SURFACED``) and returns
      ``alpha`` in ``[0, 1]`` from the ice concentration at the stage position and time
      (``lock_conc``, ``lock_conc_ok``, ``lock_uv_ok``): the stage velocity is ``(1 - alpha)`` of
      the ocean velocity with its terms plus ``alpha`` of the ice velocity.  It has no
      ``kh_scale`` output.
    - **After the resolution.** A ``post_resolve`` kernel runs once per step after the status
      resolution and writes properties of its module (under write masks); it reads the pair of
      the previous step (``status_base``, ``reason_base``), of the step start and the resolved
      one.  A ``restart=False`` property with ``to_write=False`` is written by the module's
      ``post_step`` kernel without a mask and read and written (without a mask) by its
      ``post_resolve`` kernel: a value of one step, never continued after a restart.
    - **Initial state.** A module that writes ``status.initial`` has an ``init_particles``
      kernel with the outputs ``(status, reason)`` or ``(status, reason, <float64
      or int64 property>)``, exactly one;
      the pairs it gives are among ``initial_pairs()``.

    - **Velocity conventions.** A ``vertical_velocity`` kernel returns the ``w`` of the column
      step (m/s, positive down), and the core uses it as it is: ``z_next = z_refl + w * dt_sub``
      with ``dt_sub > 0`` in both directions.  The core does not multiply it by ``time_dir``: the
      kernel returns ``time_dir * w_phys`` for a physical velocity that reverses with time (a
      settling speed, say), and a term that cannot be reversed states ``BackwardPolicy.REFUSE``.
      A ``velocity_add`` kernel gets
      physical inputs (``u_base``, ``v_base`` the ocean velocity of the stage as in forward
      time, the stream fields as read and rotated, ``time_dir``) and returns ``du = time_dir *
      du_phys`` (and ``dv`` likewise): the module does the time reversal, because only it
      knows which part of its term reverses (a wind drift ``alpha * (u10 - u_base)`` is
      ``+0.285`` m/s forward and ``-0.285`` backward for a 10 m/s wind over a 0.5 m/s current
      and ``alpha = 0.03``).  It writes the resource ``velocity.add``.
    - **Random draws.** ``init_particles``, ``update_state``, ``post_step`` and ``post_resolve``
      kernels draw with
      ``ops.rng_uniform01`` / ``rng_uniform_pair`` / ``rng_normal(seed, real_id, pid, g,
      ops.comp_code(0, stream_id, module_id))``, ``stream_id`` from ``rng_streams()``.  The
      ``update_state``, ``post_step`` and ``post_resolve`` kernels of one step share the key
      ``(seed, real_id, pid, g)``, so a module that draws in more than one of them uses a
      different stream in each.  A draw
      does not depend on the shard layout, the block or the thread count; an ``update_state``
      kernel skipped in a backward run (``FREEZE_STATE``) draws nothing.  ``velocity_add``
      kernels draw no random numbers.
    - **Fields.** ``required_fields()`` names the fields of auxiliary streams
      (``data.aux_streams``) the kernels read as ``field.<role>`` and ``field_ok.<role>``;
      every requirement is read by a kernel of its module (an ``active_stage`` one by the
      ``velocity_add`` kernel), and a kernel that reads ``field.<role>`` also reads
      ``field_ok.<role>``."""
    name: ClassVar[str]
    version: ClassVar[str]
    module_id: ClassVar[int]

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Module": ...

    def canonical_config(self) -> Mapping[str, Any]: ...

    def properties(self) -> Sequence[PropertySpec]:
        """The module's per-particle properties; one with ``to_write`` (the default) is written
        to the trajectory output at every record (float or integer dtype).  A ``restart=False``
        property (scope ``"record"``) is not continued after a restart: written to the output,
        its one writer is the module's ``update_state`` kernel and no kernel reads it; not
        written, the module's ``post_step`` kernel writes it without a mask and its
        ``post_resolve`` kernel reads it and writes it without a mask."""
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
