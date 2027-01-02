"""Physics modules for tests: they declare properties, resources, boundary outcomes and
proposals only (no hook)."""
from __future__ import annotations

from kelp.api import BackwardPolicy, PropertySpec, Resources


class Probe:
    name = "probe"
    version = "1.0"
    module_id = 43

    def __init__(self, level, flag, backward):
        self.level, self.flag, self.backward = level, flag, backward

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - {"backward", "flag", "level"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: backward, flag, level")
        # level is kept as given, so a NumPy scalar reaches the registry's check of the record
        return cls(raw.get("level", 0.25), raw.get("flag", 255), raw.get("backward", "allow"))

    def canonical_config(self):
        return {"backward": self.backward, "flag": self.flag, "level": self.level}

    def properties(self):
        return (PropertySpec("probe_count", "int32", initial=7, to_write=False),
                PropertySpec("probe_flag", "uint8", initial=self.flag, to_write=False),
                PropertySpec("probe_level", "float64", initial=self.level, to_write=False))

    def required_fields(self):
        return ()

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy(self.backward)

    def rng_streams(self):
        return {}

    def kernels(self):
        return ()


class Echo(Probe):
    """Records its one setting `value` as given and declares no property, so any JSON value (and any
    value the registry refuses) reaches the check of the record without passing PropertySpec.initial."""
    name = "echo"
    module_id = 141

    def __init__(self, value):
        self.value = value

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - {"value"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: value")
        return cls(raw.get("value"))

    def canonical_config(self):
        return {"value": self.value}

    def properties(self):
        return ()

    def backward_policy(self):
        return BackwardPolicy.ALLOW


class Outcomes:
    """States boundary outcomes and proposals, and nothing else (no property, no kernel).

    Settings: ``surface`` and ``bottom`` (the lower-case name of any
    ``kelp.api.Outcome`` member, default ``clamp_alive``; the registry decides
    which ones a side accepts), ``proposals`` (a list of ``[status name, reason
    name]``, e.g. ``[["alive", "none"]]``, default empty; returned as
    ``ParticleStatus`` / ``StatusReason`` members) and ``writes`` (an explicit
    resource list; default ``boundary.surface`` / ``boundary.bottom`` /
    ``status.proposal`` exactly when the matching setting is not its default)."""
    name = "outcomes"
    version = "1.0"
    module_id = 142
    _KEYS = ("bottom", "proposals", "surface", "writes")

    def __init__(self, surface, bottom, proposals, writes):
        self.surface, self.bottom, self.proposal_names, self.writes = surface, bottom, proposals, writes

    @classmethod
    def parse_config(cls, raw):
        from kelp.api import Outcome, ParticleStatus, StatusReason
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        names = [m.name.lower() for m in Outcome]
        surface = raw.get("surface", "clamp_alive")
        bottom = raw.get("bottom", "clamp_alive")
        for key, value in (("surface", surface), ("bottom", bottom)):
            if value not in names:
                raise ValueError(f"{key} {value!r}; valid: {', '.join(names)}")
        proposals = [list(p) for p in (raw.get("proposals") or [])]
        for p in proposals:
            if (len(p) != 2 or p[0].upper() not in ParticleStatus.__members__
                    or p[1].upper() not in StatusReason.__members__):
                raise ValueError(f"proposal {p!r}; give [status name, reason name]")
        writes = raw.get("writes")
        return cls(surface, bottom, proposals, None if writes is None else sorted(writes))

    def canonical_config(self):
        return {"bottom": self.bottom, "proposals": self.proposal_names, "surface": self.surface,
                "writes": self.writes}

    def properties(self):
        return ()

    def required_fields(self):
        return ()

    def resources(self):
        if self.writes is not None:
            return Resources(writes=tuple(self.writes))
        writes = []
        if self.surface != "clamp_alive":
            writes.append("boundary.surface")
        if self.bottom != "clamp_alive":
            writes.append("boundary.bottom")
        if self.proposal_names:
            writes.append("status.proposal")
        return Resources(writes=tuple(writes))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return ()

    def boundaries(self):
        from kelp.api import Boundaries, Outcome
        return Boundaries(surface=Outcome[self.surface.upper()], bottom=Outcome[self.bottom.upper()])

    def proposals(self):
        from kelp.api import ParticleStatus, StatusReason
        return tuple((ParticleStatus[s.upper()], StatusReason[r.upper()])
                     for s, r in self.proposal_names)


def outcomes_resolved(*, surface="clamp_alive", bottom="clamp_alive", proposals=(), writes=None,
                      max_age=False, facts=None):
    """The ``ResolvedModules`` of a run with the one module :class:`Outcomes` and these settings.

    Registers :class:`Outcomes` when no module of its name is registered, so call it inside a
    registry sandbox (``monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})``).  ``facts``
    default: a forward 2-D FESOM2 Euler run without diffusion, with ``max_age``."""
    from kelp.engine import registry
    from kelp.engine.capabilities import RunFacts
    if Outcomes.name not in registry._RUNTIME_MODULES:
        registry.register_module(Outcomes)
    if facts is None:
        facts = RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="euler",
                         diffusion="off", composition=None, time_dir=1.0, max_age=bool(max_age))
    settings = {"surface": surface, "bottom": bottom, "proposals": [list(p) for p in proposals]}
    if writes is not None:
        settings["writes"] = list(writes)
    return registry.resolve_modules({Outcomes.name: settings}, facts)


def inject_statuses(monkeypatch, rule):
    """Give particles a module status after every step of a run, in place of
    the module code that sets one in a later version of KELP.

    Wraps ``kelp.tracking.resolve_state`` (the loop's status resolver): after
    the real resolver, every particle whose status is a rule's source and
    that the rule selects gets the rule's status.  ``rule`` is one rule or a
    list of rules; a rule is a pair ``(status, select)`` (source ``ALIVE``)
    or a triple ``(status, select, source)``: ``status`` and ``source`` a
    ``ParticleStatus`` member, its code or its lower-case name;
    ``select(lon, lat, z)`` a boolean array of the particles' positions (mesh
    frame) after the step.  The source is the status after the real
    resolver; the first rule that selects a particle wins, and a particle
    changed by one rule is not changed again in the step.  The pair form
    behaves exactly as before the triples existed.  A particle made
    ``SURFACED`` is put on ``z = 0``.  When the state tracks failure
    reasons, the reason is set too: ``SURFACE_HIT`` for ``SURFACED`` and
    ``RETIRED``, ``BOTTOM_HIT`` for ``SETTLED``, ``NONE`` for ``ALIVE`` (a
    particle turned back to ALIVE carries no stale reason); other statuses
    keep theirs.  A rule of the positions alone gives the same statuses in
    every shard and leg of a run.  The run must declare the statuses (its
    ``modules``), as a run of a later version does.
    """
    import numpy as np

    import kelp.tracking
    from kelp.api import ParticleStatus, StatusReason

    def _code(status):
        return int(ParticleStatus[status.upper()] if isinstance(status, str)
                   else ParticleStatus(int(status)))

    single = len(rule) in (2, 3) and callable(rule[1])
    rules = [rule] if single else list(rule)
    codes = []
    for entry in rules:
        status, select = entry[0], entry[1]
        source = entry[2] if len(entry) == 3 else ParticleStatus.ALIVE
        codes.append((_code(status), select, _code(source)))
    reasons = {int(ParticleStatus.SURFACED): int(StatusReason.SURFACE_HIT),
               int(ParticleStatus.RETIRED): int(StatusReason.SURFACE_HIT),
               int(ParticleStatus.SETTLED): int(StatusReason.BOTTOM_HIT),
               int(ParticleStatus.ALIVE): int(StatusReason.NONE)}
    real = kelp.tracking.resolve_state

    def injected(*args, **kwargs):
        out = real(*args, **kwargs)
        changed = np.zeros(out.status.shape, dtype=bool)
        hits = []
        for code, select, source in codes:
            free = (out.status == source) & ~changed
            hit = free & np.asarray(select(out.lon, out.lat, out.z), dtype=bool)
            if hit.any():
                hits.append((code, hit))
                changed = changed | hit
        if not hits:
            return out
        status = out.status.copy()
        z = out.z.copy()
        reason = None if out.failure_reason is None else out.failure_reason.copy()
        for code, hit in hits:
            status[hit] = code
            if code == int(ParticleStatus.SURFACED):
                z[hit] = 0.0
            if reason is not None and code in reasons:
                reason[hit] = reasons[code]
        kw = dict(status=status, z=z)
        if reason is not None:
            kw["failure_reason"] = reason
        return out.replace(**kw)

    monkeypatch.setattr(kelp.tracking, "resolve_state", injected)


def make_module(name, module_id, *, props=(), writes=(), reads=(), kernels=(), fields=(), streams=None,
                version="1.0", backward="allow", drop=()):
    """A new module class for graph and refusal tests (each call a fresh class); `drop` removes protocol
    members to test the registration refusals.

    ``props`` holds property names (each a float64 property with initial 0.0 that is not
    written to the trajectory output) or ``PropertySpec`` objects; ``backward`` a policy
    value (``"allow"``, ...) or any object, returned as it is when it is not a str."""
    specs = tuple(PropertySpec(p, "float64", initial=0.0, to_write=False) if isinstance(p, str)
                  else p for p in props)
    policy = BackwardPolicy(backward) if isinstance(backward, str) else backward
    members = {
        "name": name,
        "version": version,
        "module_id": module_id,
        "parse_config": classmethod(lambda cls, raw: cls()),
        "canonical_config": lambda self: {},
        "properties": lambda self: specs,
        "required_fields": lambda self: tuple(fields),
        "resources": lambda self: Resources(writes=tuple(writes), reads=tuple(reads)),
        "backward_policy": lambda self: policy,
        "rng_streams": lambda self: dict(streams or {}),
        "kernels": lambda self: tuple(kernels),
    }
    for member in drop:
        del members[member]
    return type(f"Module_{name}", (), members)


def with_modules(yaml_path, modules):
    """Set the ``modules:`` section of the YAML configuration ``yaml_path`` to
    ``modules`` (``None`` writes a null section) and write it back; returns the path."""
    import yaml
    from pathlib import Path
    path = Path(yaml_path)
    doc = yaml.safe_load(path.read_text())
    doc["modules"] = modules
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def register_probe_code():
    """The source lines a fresh interpreter runs to register :class:`Probe`."""
    return ("from kelp.engine.registry import register_module\n"
            "from tests._module_probe import Probe\n"
            "register_module(Probe)\n")
