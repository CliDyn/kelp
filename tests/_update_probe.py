"""Physics modules of the ``update_state`` hook, for tests (not collected).

:class:`UpdateProbe` (``update_probe``, id 91) has one ``update_state`` kernel
that reads every fixed input of the hook and one passive scalar field of an
auxiliary stream (``field.<var>``, ``field_ok.<var>``, role ``passive_step``),
and writes:

- ``<p>_phase``: record scope, ``restart=False``, dtype ``phase_dtype``
  (``uint8``, the default, with the flags ``0 low``, ``1 high``; or
  ``float64``): 1 where the sample is valid and above 1, else 0;
- ``<p>_missing``: trajectory scope ``int32``, the count of steps whose sample
  is missing, written from ``field_ok.<var>`` and the property alone;
- one record-scope ``float64`` echo per fixed input (``<p>_t``, ``<p>_age``,
  ``<p>_dt``, ``<p>_time_dir``, ``<p>_g``, ``<p>_z``, ``<p>_lon``, ``<p>_lat``,
  ``<p>_n_j2000``, ``<p>_status``, ``<p>_pid``, ``<p>_release_g``,
  ``<p>_real_id``, ``<p>_module_id``; with ``geo`` also ``<p>_lon_geo``,
  ``<p>_lat_geo``; with ``layers`` also ``<p>_layer``, ``<p>_layer_dz``);
- ``<p>_draw``: a uniform of the module's random stream 1 keyed by
  ``(seed, real_id, pid, g)``;
- ``<p>_field``: the sample, written under the write mask ``mask.ok``
  (``field_ok``), so it keeps its last valid value.

A ``post_step`` kernel (setting ``post``, default true) writes ``<p>_post_draw``,
a uniform of the stream 2 with the same key, and proposes no change (status
0; the module declares the proposal ``ALIVE``/``NONE``, also backward).

``<p>`` is ``up`` for :class:`UpdateProbe` and ``upf`` for its twin
:class:`UpdateProbeFrozen` (``update_probe_frozen``, id 92), whose backward
policy is ``FREEZE_STATE``.

Settings (all optional): ``stream`` (default ``ocean``), ``var`` (default
``chl``), ``statuses`` (status names, default ``[ALIVE]``), ``phase_dtype``,
``geo`` and ``layers`` (bools, default false), ``post`` (bool, default true)
and ``kernel`` (``all``, the default; ``counter``: the kernel reads only
``<p>_missing`` and ``field_ok.<var>`` and writes ``<p>_missing``, and the
module declares no other property and no ``post_step`` kernel).

The kernels are in ``KERNEL_FUNCTIONS``.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus, PropertySpec,
                      Resources, StatusReason, ops)

#: the random streams of the probe
STREAM_UPDATE = 1
STREAM_POST = 2


def _echo(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g, seed, real_id,
          module_id, value, ok, missing):
    """The outputs shared by every ``update_*`` kernel, in output order."""
    draw = ops.rng_uniform01(seed, real_id, pid, g, ops.comp_code(0, 1, module_id))
    good = ok > 0.5
    phase = ops.select(good, ops.select(value > 1.0, 1.0, 0.0), 0.0)
    count = missing + ops.select(good, 0.0, 1.0)
    return (phase, count, t + 0.0, age + 0.0, dt + 0.0, time_dir + 0.0, g + 0.0, z + 0.0,
            lon + 0.0, lat + 0.0, n_j2000 + 0.0, status + 0.0, pid + 0.0, release_g + 0.0,
            real_id + 0.0, module_id + 0.0, draw, value + 0.0, ok + 0.0)


def update_all(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g, seed,
               real_id, module_id, value, ok, missing):
    """Every fixed input but the geographic position and the layer, echoed (see the module)."""
    return _echo(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g, seed,
                 real_id, module_id, value, ok, missing)


def update_all_geo(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g, seed,
                   real_id, module_id, value, ok, missing, lon_geo, lat_geo):
    """:func:`update_all` and the geographic position."""
    e = _echo(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g, seed,
              real_id, module_id, value, ok, missing)
    return (e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10], e[11], e[12],
            e[13], e[14], e[15], e[16], e[17], e[18], lon_geo + 0.0, lat_geo + 0.0)


def update_all_layers(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g,
                      seed, real_id, module_id, value, ok, missing, layer, layer_dz):
    """:func:`update_all` and the layer and its thickness."""
    e = _echo(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g, seed,
              real_id, module_id, value, ok, missing)
    return (e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10], e[11], e[12],
            e[13], e[14], e[15], e[16], e[17], e[18], layer + 0.0, layer_dz + 0.0)


def update_all_geo_layers(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g,
                          seed, real_id, module_id, value, ok, missing, lon_geo, lat_geo, layer,
                          layer_dz):
    """:func:`update_all` with the geographic position, the layer and its thickness."""
    e = _echo(t, age, dt, time_dir, g, z, lon, lat, n_j2000, status, pid, release_g, seed,
              real_id, module_id, value, ok, missing)
    return (e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10], e[11], e[12],
            e[13], e[14], e[15], e[16], e[17], e[18], lon_geo + 0.0, lat_geo + 0.0,
            layer + 0.0, layer_dz + 0.0)


def update_counter(missing, ok):
    """The missing-sample counter alone: ``missing + 1`` where the sample is missing."""
    return missing + ops.select(ok > 0.5, 0.0, 1.0)


def post_draw2(seed, real_id, pid, g, module_id):
    """No change (status 0, reason 0) and a uniform of the stream 2."""
    return (0, 0, ops.rng_uniform01(seed, real_id, pid, g, ops.comp_code(0, 2, module_id)))


KERNEL_FUNCTIONS = (update_all, update_all_geo, update_all_layers, update_all_geo_layers,
                    update_counter, post_draw2)

#: the fixed inputs of the update_all kernels, before the field
_FIXED = ("t", "age", "dt", "time_dir", "g", "z", "lon", "lat", "n_j2000", "status", "pid",
          "release_g", "seed", "real_id", "module_id")
#: the echo outputs after <p>_phase and <p>_missing, before <p>_draw (one per fixed input but seed)
_ECHOES = ("t", "age", "dt", "time_dir", "g", "z", "lon", "lat", "n_j2000", "status", "pid",
           "release_g", "real_id", "module_id")
_STATUS_NAMES = ("ALIVE", "SURFACED", "SETTLED", "BEACHED")
_KERNELS = ("all", "counter")
_PHASE_DTYPES = ("uint8", "float64")


def _flag(key, value):
    if not isinstance(value, bool):
        raise ValueError(f"{key} {value!r}; valid: true or false")
    return value


class UpdateProbe:
    """The ``update_state`` test module (see the module docstring)."""
    name = "update_probe"
    version = "1.0"
    module_id = 91
    prefix = "up"
    _KEYS = ("geo", "kernel", "layers", "phase_dtype", "post", "statuses", "stream", "var")

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        s = {"stream": str(raw.get("stream", "ocean")), "var": str(raw.get("var", "chl"))}
        statuses = raw.get("statuses", ["ALIVE"])
        if not isinstance(statuses, (list, tuple)):
            raise ValueError(f"statuses {statuses!r}; valid: a list of status names")
        s["statuses"] = [str(x) for x in statuses]
        phase = raw.get("phase_dtype", "uint8")
        if phase not in _PHASE_DTYPES:
            raise ValueError(f"phase_dtype {phase!r}; valid: {', '.join(_PHASE_DTYPES)}")
        s["phase_dtype"] = phase
        for key, default in (("geo", False), ("layers", False), ("post", True)):
            s[key] = _flag(key, raw.get(key, default))
        kernel = raw.get("kernel", "all")
        if kernel not in _KERNELS:
            raise ValueError(f"kernel {kernel!r}; valid: {', '.join(_KERNELS)}")
        s["kernel"] = kernel
        return cls(s)

    def canonical_config(self):
        return dict(self.settings)

    def _p(self, name):
        return f"{self.prefix}_{name}"

    def properties(self):
        s = self.settings
        missing = PropertySpec(self._p("missing"), "int32", initial=0, scope="trajectory",
                               long_name="steps without a sample")
        if s["kernel"] == "counter":
            return (missing,)
        flags = ((0, "low"), (1, "high")) if s["phase_dtype"] == "uint8" else None
        out = [PropertySpec(self._p("phase"), s["phase_dtype"], initial=0, restart=False,
                            flags=flags),
               missing]
        names = list(_ECHOES) + ["draw", "field"]
        if s["geo"]:
            names += ["lon_geo", "lat_geo"]
        if s["layers"]:
            names += ["layer", "layer_dz"]
        out += [PropertySpec(self._p(n), "float64", initial=0.0) for n in names]
        if s["post"]:
            out.append(PropertySpec(self._p("post_draw"), "float64", initial=0.0))
        return tuple(out)

    def required_fields(self):
        s = self.settings
        return (FieldRequirement(s["stream"], s["var"], "passive_step"),)

    def resources(self):
        if self.settings["post"] and self.settings["kernel"] == "all":
            return Resources(writes=("status.proposal",))
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {"update": STREAM_UPDATE, "post": STREAM_POST}

    def proposals(self):
        if self.settings["post"] and self.settings["kernel"] == "all":
            return ((ParticleStatus.ALIVE, StatusReason.NONE),)
        return ()

    def backward_proposals(self):
        return self.proposals()

    def kernels(self):
        s = self.settings
        v = s["var"]
        field = (f"field.{v}", f"field_ok.{v}")
        statuses = tuple(s["statuses"])
        if s["kernel"] == "counter":
            return (KernelSpec("update_state", update_counter,
                               (self._p("missing"), f"field_ok.{v}"), (self._p("missing"),),
                               statuses=statuses),)
        inputs = _FIXED + field + (self._p("missing"),)
        outputs = ((self._p("phase"), self._p("missing"))
                   + tuple(self._p(n) for n in _ECHOES)
                   + (self._p("draw"), self._p("field"), "mask.ok"))
        if s["geo"] and s["layers"]:
            function = update_all_geo_layers
        elif s["geo"]:
            function = update_all_geo
        elif s["layers"]:
            function = update_all_layers
        else:
            function = update_all
        if s["geo"]:
            inputs += ("lon_geo", "lat_geo")
            outputs += (self._p("lon_geo"), self._p("lat_geo"))
        if s["layers"]:
            inputs += ("layer", "layer_dz")
            outputs += (self._p("layer"), self._p("layer_dz"))
        # the mask output sits after <p>_field in the kernel's return order; the write mask
        # rule maps the property to it
        kernels = [KernelSpec("update_state", function, inputs, outputs,
                              needs_geo_pos=s["geo"], statuses=statuses,
                              write_when=((self._p("field"), "mask.ok"),))]
        if s["post"]:
            kernels.append(KernelSpec("post_step", post_draw2,
                                      ("seed", "real_id", "pid", "g", "module_id"),
                                      ("status", "reason", self._p("post_draw"))))
        return tuple(kernels)


class UpdateProbeFrozen(UpdateProbe):
    """:class:`UpdateProbe` with the backward policy ``FREEZE_STATE``."""
    name = "update_probe_frozen"
    module_id = 92
    prefix = "upf"

    def backward_policy(self):
        return BackwardPolicy.FREEZE_STATE
