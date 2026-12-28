"""The public surface of physics modules: ``kelp.api``.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

import pytest

import kelp.api as api
from kelp.api import BackwardPolicy, FieldRequirement, KernelSpec, Resources

EXPECTED_NAMES = sorted([
    "BUILTIN_MODULE_IDS", "BackwardPolicy", "Boundaries", "COASTAL_STATUSES", "COLUMN_STATUSES",
    "FIELD_ROLES", "FailureReason", "FieldRequirement", "HOOK_INPUTS", "IMMOBILE_STATUSES",
    "KNOWN_HOOKS", "KernelSpec", "MOBILE_STATUSES", "MODULE_ID_MIN", "Module", "Observer",
    "OuterGuard", "Outcome", "ParticleStatus", "Preflight", "PreflightContext", "PropertySpec",
    "REQUIRED_ATTRIBUTES", "REQUIRED_METHODS", "Resources", "RunShape", "RunSubsteps",
    "StatusReason", "SubstepGuard", "TERMINAL_STATUSES", "comp_code", "in_set",
])


def test_public_names():
    """The names of ``kelp.api`` and their sources: a re-export is the same object.

    Red on a source without the package (``ModuleNotFoundError``) and on a
    name added or dropped from ``__all__`` (e.g. ``Preflight`` not re-exported)."""
    from kelp.core import particles, properties
    from kelp.numerics import rng
    assert api.__all__ == EXPECTED_NAMES
    for name in api.__all__:
        assert hasattr(api, name), name
    assert api.PropertySpec is properties.PropertySpec
    assert api.comp_code is rng.comp_code
    assert api.MODULE_ID_MIN is rng.MODULE_ID_MIN
    assert api.ParticleStatus is particles.ParticleStatus
    assert api.StatusReason is particles.StatusReason
    assert api.FailureReason is particles.FailureReason
    from kelp.api import preflight
    assert api.Outcome is preflight.Outcome
    assert api.Boundaries is preflight.Boundaries
    for name in ("OuterGuard", "Preflight", "PreflightContext", "RunSubsteps", "SubstepGuard"):
        assert getattr(api, name) is getattr(preflight, name), name
    from kelp.api import specs
    assert api.HOOK_INPUTS is specs.HOOK_INPUTS
    for name in ("MOBILE_STATUSES", "COLUMN_STATUSES", "COASTAL_STATUSES", "IMMOBILE_STATUSES",
                 "TERMINAL_STATUSES", "in_set"):
        assert getattr(api, name) is getattr(particles, name), name
    assert not hasattr(api, "MODULE_STATUSES")


def test_known_hooks_and_roles():
    """The hook vocabulary and the field roles, exactly. Mutant: a hook renamed."""
    assert api.KNOWN_HOOKS == ("init_particles", "update_state", "velocity_add", "velocity_lock",
                               "base_velocity", "vertical_velocity", "post_step", "post_resolve")
    assert api.FIELD_ROLES == ("active_stage", "passive_step")


def test_backward_policy_values():
    """Mutant: the member ``reversible`` in place of ``allow``."""
    assert [p.value for p in BackwardPolicy] == ["allow", "freeze_state", "refuse"]
    assert BackwardPolicy("allow") is BackwardPolicy.ALLOW
    assert BackwardPolicy("freeze_state") is BackwardPolicy.FREEZE_STATE
    assert BackwardPolicy("refuse") is BackwardPolicy.REFUSE


def test_resources_normalise_and_refuse():
    """An iterable becomes a frozenset; a str or bytes is refused.

    Mutants: the str guard removed (a str becomes a set of its characters);
    a guard of ``str`` alone (``b""`` becomes an empty set)."""
    r = Resources(writes=["a", "b"], reads=("c",))
    assert r.writes == frozenset({"a", "b"})
    assert r.reads == frozenset({"c"})
    assert type(r.writes) is frozenset and type(r.reads) is frozenset
    assert Resources() == Resources(writes=frozenset(), reads=frozenset())
    with pytest.raises(TypeError, match="writes"):
        Resources(writes="velocity.add")
    with pytest.raises(TypeError, match="writes"):
        Resources(writes=b"")
    with pytest.raises(TypeError, match="reads"):
        Resources(reads=b"velocity.add")
    with pytest.raises(TypeError, match="reads"):
        Resources(reads=[1])


def test_specs_are_frozen():
    """Mutant: ``frozen=True`` dropped from one of the three dataclasses."""
    fr = FieldRequirement("ocean", "temp", "passive_step")
    ks = KernelSpec("post_step", print)
    rs = Resources()
    for obj, field in ((fr, "var"), (ks, "hook"), (rs, "writes")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field, "x")
    assert fr.evaluator is None
    assert ks.inputs == () and ks.outputs == ()


def test_preflight_field_lists():
    """The fields of ``Preflight``, ``PreflightContext`` and ``StreamFieldInfo``, in order;
    the new ones have defaults, so every existing module's ``Preflight`` and every context
    built without streams stay as they were. Mutants: ``PreflightContext.stream_fields``,
    ``PreflightContext.ts_convention`` or ``release_z`` without a default, or
    ``Preflight.notes`` placed before ``constants`` -> red."""
    from kelp.api.preflight import StreamFieldInfo

    assert [f.name for f in dataclasses.fields(api.Preflight)] == [
        "n_sub", "substep_guards", "outer_guards", "constants", "notes", "metadata"]
    assert [f.name for f in dataclasses.fields(api.PreflightContext)] == [
        "mesh_type", "backend", "vertical", "z_levels", "depth", "Dmin", "z0b_min", "dt",
        "time_dir", "integrator", "time_units", "calendar", "t_first", "t_last", "az_enabled",
        "az_const", "var_az", "n_particles", "particle_offset", "release_step", "modules",
        "diffusion_seed", "_seed_column", "_first_record", "_dz_min", "stream_fields",
        "_seed_weights", "_field_units", "_primary_units", "ts_convention",
        "release_z", "_statistics_weights", "_field_has_depth", "_primary_depths",
        "statuses", "resuspension", "mesh_cut", "beaching_enabled", "z_levels_full",
        "bed_stepped", "open_edges_known", "_mesh_share", "maps", "_least_stretch",
        "sigma", "w_interp", "under_ice", "depth_is_water", "bed_layer"]
    assert [f.name for f in dataclasses.fields(StreamFieldInfo)] == [
        "stream", "role", "source_names", "units", "has_depth", "ice_units"]
    assert dataclasses.fields(StreamFieldInfo)[-1].default is None
    from kelp.readers.streams import SourceVar
    assert [(f.name, f.default) for f in dataclasses.fields(SourceVar)][-2:] == [
        ("file_counts", ()), ("centred", None)]
    pf = api.Preflight()
    assert pf.notes == () and dict(pf.metadata) == {}
    with pytest.raises(TypeError):
        pf.metadata["k"] = 1
    added = {f.name: f for f in dataclasses.fields(api.PreflightContext)}
    assert added["stream_fields"].default is dataclasses.MISSING
    assert dict(added["stream_fields"].default_factory()) == {}
    assert added["release_z"].default_factory().shape == (0,)
    assert added["_statistics_weights"].default is None
    assert added["ts_convention"].default == "eos80"
    assert added["_primary_depths"].default_factory is dict
    assert added["statuses"].default == frozenset() and added["resuspension"].default == "never"
    assert added["mesh_cut"].default is None and added["z_levels_full"].default is None
    assert added["beaching_enabled"].default is False and added["bed_stepped"].default is False
    assert added["open_edges_known"].default is False
    assert dict(added["maps"].default_factory()) == {}
    assert added["_least_stretch"].default is None and added["sigma"].default is None
    assert added["w_interp"].default == "leastsq"
    with pytest.raises(ValueError, match="built without a mesh"):
        added["_mesh_share"].default()


def test_builtin_ids_in_range_and_unique():
    """Every built-in id is an int (not a bool) in ``[MODULE_ID_MIN, 2**16)``, all
    different; the table is read-only. Mutant: a bad id added (``{"x": 3}``) or
    the buoyancy id changed to a bool."""
    ids = api.BUILTIN_MODULE_IDS
    for name, mid in ids.items():
        assert isinstance(name, str)
        assert type(mid) is int, (name, mid)
        assert api.MODULE_ID_MIN <= mid < 2 ** 16, (name, mid)
    assert len(set(ids.values())) == len(ids)
    with pytest.raises(TypeError):
        ids["x"] = 40


def test_required_members():
    """Mutant: a member dropped from either tuple."""
    assert api.REQUIRED_ATTRIBUTES == ("name", "version", "module_id")
    assert api.REQUIRED_METHODS == ("parse_config", "canonical_config", "properties",
                                    "required_fields", "resources", "backward_policy",
                                    "rng_streams", "kernels")


def test_import_is_light():
    """In a fresh interpreter ``import kelp.api`` loads none of the run, the
    writers, the statistics, the readers or the engine (Numba through the
    random-draw codes is accepted). Mutant: ``api/__init__.py`` imports
    ``kelp.engine.status``."""
    code = ("import sys\n"
            "import kelp.api\n"
            "heavy = sorted(m for m in sys.modules if any(m == p or m.startswith(p + '.') "
            "for p in ('kelp.tracking', 'kelp.writers', 'kelp.statistics', 'kelp.readers', "
            "'kelp.engine')))\n"
            "print('IMPORTED', heavy)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "IMPORTED []" in out.stdout, (out.stdout, out.stderr)


def test_ops_import_is_light():
    """In a fresh interpreter ``import kelp.api.ops`` loads no ``kelp.backends``
    module and no kelp module beyond those ``import kelp.api`` loads; ``ops`` is
    a submodule, not a name of ``kelp.api.__all__``.

    Mutant: ``api/ops.py`` imports ``kelp.backends.numba.ops_numba`` to register
    the overloads -> red."""
    code = ("import sys\n"
            "import kelp.api\n"
            "before = {m for m in sys.modules if m == 'kelp' or m.startswith('kelp.')}\n"
            "import kelp.api.ops\n"
            "after = {m for m in sys.modules if m == 'kelp' or m.startswith('kelp.')}\n"
            "print('NEW', sorted(after - before))\n"
            "print('BACKENDS', sorted(m for m in after if m == 'kelp.backends' "
            "or m.startswith('kelp.backends.')))\n"
            "print('OPS_IN_ALL', 'ops' in kelp.api.__all__)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0, out.stderr
    assert "NEW ['kelp.api.ops']" in out.stdout, (out.stdout, out.stderr)
    assert "BACKENDS []" in out.stdout, (out.stdout, out.stderr)
    assert "OPS_IN_ALL False" in out.stdout, (out.stdout, out.stderr)
    assert "ops" not in api.__all__
