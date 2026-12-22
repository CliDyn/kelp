"""Inputs and kernel sets for the tests of the generated drivers.

``inputs`` builds synthetic per-particle arrays; ``three_kernels`` binds the
two test physics modules into one summed driver of three kernels.  Importing
this module loads no ``kelp.backends`` module: ``three_kernels`` imports the
driver generator when it is called.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from kelp.backends.numba.driver_gen import BoundKernel, SumLayout

#: per-call scalars of the three-kernel driver
SCALARS = {"real_id": 3, "g": 17}
#: one seed per kernel of ``three_kernels`` (only the drag kernel draws)
SEEDS = (0, 2**64 - 5, 0)
#: the first particles are edge cases: size zero, no noise, both density signs
N_EDGE = 16

PARTICLE = ("d_eq", "d_small", "rho_p", "rho_w", "nu_w", "sigma_w")


def inputs(P: int, seed: int = 1) -> Dict[str, np.ndarray]:
    """d_eq, d_small, rho_p, rho_w, nu_w, sigma_w (float64) and active (bool, about 10 % False).

    The first ``min(P, N_EDGE)`` particles are active, have ``d_eq = d_small
    = 0`` and ``sigma_w = 0``, and alternate between a buoyant and a dense
    particle: each kernel returns a signed zero there.
    """
    rng = np.random.default_rng(seed)
    out = {
        "d_eq": rng.uniform(1e-5, 5e-3, P),
        "d_small": rng.uniform(1e-6, 1e-4, P),
        "rho_p": rng.uniform(900.0, 1400.0, P),
        "rho_w": rng.uniform(1020.0, 1030.0, P),
        "nu_w": rng.uniform(1.0e-6, 1.8e-6, P),
        "sigma_w": rng.uniform(0.0, 1e-4, P),
        "active": rng.random(P) < 0.9,
    }
    e = min(P, N_EDGE)
    out["d_eq"][:e] = 0.0
    out["d_small"][:e] = 0.0
    out["sigma_w"][:e] = 0.0
    out["rho_p"][:e] = np.where(np.arange(e) % 2 == 0, 900.0, 1400.0)
    out["active"][:e] = True
    return out


def particle_arrays(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The per-particle arrays of ``data`` named by the layout of ``three_kernels``."""
    return {name: data[name] for name in PARTICLE}


def three_kernels() -> Tuple[List["BoundKernel"], "SumLayout"]:
    """settling_velocity(d_eq, ...) id 33, drag_velocity(d_eq, ..., sigma_w, seed, real_id, pid, g, module_id)
    id 34, settling_velocity(d_small, ...) id 35; layout particle = (d_eq, d_small, rho_p, rho_w, nu_w, sigma_w)."""
    from kelp.api import KernelSpec
    from kelp.backends.numba.driver_gen import SumLayout, bind_kernel
    from tests._physics_drag import drag_velocity
    from tests._physics_settling import settling_velocity

    kernels = [
        bind_kernel(KernelSpec("vertical_velocity", settling_velocity,
                               ("d_eq", "rho_p", "rho_w", "nu_w"), ("dw",)), 33),
        bind_kernel(KernelSpec("vertical_velocity", drag_velocity,
                               ("d_eq", "rho_p", "rho_w", "nu_w", "sigma_w", "seed", "real_id",
                                "pid", "g", "module_id"), ("dw",)), 34),
        bind_kernel(KernelSpec("vertical_velocity", settling_velocity,
                               ("d_small", "rho_p", "rho_w", "nu_w"), ("dw",)), 35),
    ]
    return kernels, SumLayout(particle=PARTICLE)


def python_reference(data: Dict[str, np.ndarray], *, pid_offset: int = 0) -> np.ndarray:
    """The three-kernel sum with the Python bodies of the kernels, summed in the same order."""
    from tests._physics_drag import drag_velocity
    from tests._physics_settling import settling_velocity

    P = data["d_eq"].shape[0]
    out = np.empty(P)
    real_id, g = SCALARS["real_id"], SCALARS["g"]
    for i in range(P):
        if not data["active"][i]:
            out[i] = 0.0
            continue
        rho_p, rho_w, nu_w = data["rho_p"][i], data["rho_w"][i], data["nu_w"][i]
        acc = settling_velocity(data["d_eq"][i], rho_p, rho_w, nu_w)
        acc = acc + drag_velocity(data["d_eq"][i], rho_p, rho_w, nu_w, data["sigma_w"][i],
                                  SEEDS[1], real_id, pid_offset + i, g, 34)
        acc = acc + settling_velocity(data["d_small"][i], rho_p, rho_w, nu_w)
        out[i] = acc
    return out
