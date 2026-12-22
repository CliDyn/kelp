"""Physics modules for tests: they declare properties and resources only (no hook)."""
from __future__ import annotations

from kelp.api import BackwardPolicy, PropertySpec, Resources


class Probe:
    name = "probe"
    version = "1.0"
    module_id = 40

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
        return (PropertySpec("probe_count", "int32", initial=7),
                PropertySpec("probe_flag", "uint8", initial=self.flag),
                PropertySpec("probe_level", "float64", initial=self.level))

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
    module_id = 41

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


def make_module(name, module_id, *, props=(), writes=(), reads=(), kernels=(), fields=(), streams=None,
                version="1.0", backward="allow", drop=()):
    """A new module class for graph and refusal tests (each call a fresh class); `drop` removes protocol
    members to test the registration refusals.

    ``props`` holds property names (each a float64 property with initial 0.0) or
    ``PropertySpec`` objects; ``backward`` a policy value (``"allow"``, ...) or any
    object, returned as it is when it is not a str."""
    specs = tuple(PropertySpec(p, "float64", initial=0.0) if isinstance(p, str) else p
                  for p in props)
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
