"""Physics modules for tests of ``for_run``: they declare properties and resources only (no
kernel), so they resolve in 2-D and 3-D facts without streams."""
from __future__ import annotations

import copy

from kelp.api import BackwardPolicy, PropertySpec, Resources


class _ShapeBase:
    version = "1.0"

    def required_fields(self):
        return ()

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return ()


class ShapeEcho(_ShapeBase):
    """Stores the run shape it is given; declares one more property in 2-D than in 3-D; with
    ``refuse: true`` its ``for_run`` refuses the run."""
    name = "shape_echo"
    module_id = 94

    def __init__(self, refuse):
        self.refuse = refuse
        self._shape = None

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - {"refuse"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: refuse")
        return cls(bool(raw.get("refuse", False)))

    def canonical_config(self):
        return {"refuse": self.refuse}

    def for_run(self, shape):
        if self.refuse:
            raise ValueError("no")
        out = copy.copy(self)
        out._shape = shape
        return out

    def properties(self):
        props = [PropertySpec("echo_any", "float64", initial=0.0, to_write=False)]
        if self._shape is not None and self._shape.vertical == "2d":
            props.append(PropertySpec("echo_flat", "float64", initial=1.0, to_write=False))
        return tuple(props)


class ShapeSubclass(_ShapeBase):
    """``for_run`` returns an instance of a subclass."""
    name = "shape_subclass"
    module_id = 99

    @classmethod
    def parse_config(cls, raw):
        return cls()

    def canonical_config(self):
        return {}

    def for_run(self, shape):
        return ShapeSubclassChild()

    def properties(self):
        return ()


class ShapeSubclassChild(ShapeSubclass):
    pass


class ShapeRetype(_ShapeBase):
    """Section ``{"n": 1}``; ``for_run`` returns a copy whose canonical configuration has
    ``n = 1.0`` (equal as a Python value, different as canonical JSON)."""
    name = "shape_retype"
    module_id = 100

    def __init__(self, n):
        self.n = n

    @classmethod
    def parse_config(cls, raw):
        return cls(raw.get("n", 1))

    def canonical_config(self):
        return {"n": self.n}

    def for_run(self, shape):
        return ShapeRetype(float(self.n))

    def properties(self):
        return ()
