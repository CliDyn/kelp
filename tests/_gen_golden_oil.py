"""Reference results of the oil module with the laws ``fingas_log`` and ``medslik``.

Written before the third evaporation law was added, so that a run without that law can be compared
with them bit for bit (``tests/test_oil_golden.py``):

- the four kernels of the weathering at the step start on random inputs (``kernels.npz``);
- three short configured runs (:data:`RUNS`): every variable and oil attribute of the store, the
  canonical configuration and the declared properties of the module (``runs.npz``).

The oils are invented (``tests/_oil_records.py``).  **Regenerate** only for a change that is MEANT
to move existing runs, from the repository root::

    python tests/_gen_golden_oil.py tests/data/golden_oil
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict

if __name__ == "__main__":
    _ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

import numpy as np  # noqa: E402

from tests import _oil_case as oc  # noqa: E402
from tests import _oil_records as rec  # noqa: E402

COMMON = {"temp_var": "temp", "salt_var": "salt", "f_max": 0.6, "seed": 7,
          "atmos_stream": "atmos"}
NUMBERS = {"rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025}
MEDSLIK = {"evaporation": "medslik", "p0_bar": 0.05, "film_m": 0.02}
#: name -> (3-D, the section without the record's path, with a record)
RUNS = {
    "numbers": (True, {**COMMON, **NUMBERS, "pct_d": 18.0, "waves_stream": "waves"}, False),
    "record": (True, {**COMMON, "waves_stream": "waves"}, True),
    "medslik": (False, {**COMMON, **MEDSLIK}, True),
}
KERNELS = ("oil_stage2_v1_surface", "oil_stage2_v1_column", "oil_stage2_v2_surface",
           "oil_stage2_v2_column")


def kernel_tables(compiled: bool) -> Dict[str, np.ndarray]:
    """The outputs of the four kernels on 250 random rows each."""
    from tests import test_oil_kernels as v1
    from tests import test_oil_v2 as v2
    return {name: (v1._table(name, v1._inputs(250, 91)[0], compiled) if "_v1_" in name else
                   v2._table(name, v2._record_inputs(250, 92)[0], compiled))
            for name in KERNELS}


def run_case(name: str, folder) -> Dict[str, np.ndarray]:
    """The store, the oil attributes, the canonical configuration and the properties of a run."""
    from kelp.core.config import load_config
    from kelp.engine import registry
    from tests import _surface_drift_synth as sd
    three_d, oil, with_record = RUNS[name]
    folder = Path(folder)
    files = oc.box(folder / "files", hours=4, three_d=three_d)
    if with_record:
        oil = {**oil, "record": str(rec.write(folder))}
    aux = oc.streams(files, *(("atmos", "waves") if three_d else ("atmos",)))
    cfg = oc.spill_config(folder / "run", files, oc.spill_seeds(8), oil, n_steps=18, aux=aux)
    oc.tracked(cfg)
    attrs = sd.attrs(cfg.parent / "out.nc")
    (module,) = registry.resolve_config(load_config(str(cfg))).modules
    out = {f"var__{key}": value for key, value in oc.arrays(cfg.parent / "out.nc").items()}
    out["attributes"] = np.array(json.dumps(
        {k: np.asarray(v).tolist() for k, v in attrs.items() if k.startswith("oil_")}))
    out["config"] = np.array(json.dumps(dict(module.config)))
    out["properties"] = np.array(json.dumps(
        [[p.name, p.dtype, p.initial, p.units, p.long_name, p.to_write, p.scope, p.restart]
         for p in module.properties]))
    return out


def main(folder) -> None:
    from tests._bitwise import write_env_fingerprint
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "kernels.npz", **kernel_tables(compiled=False))
    with tempfile.TemporaryDirectory() as work:
        os.environ["KELP_GENERATED_DIR"] = str(Path(work) / "drivers")
        np.savez_compressed(folder / "runs.npz", **{
            f"{name}__{key}": value for name in RUNS
            for key, value in run_case(name, Path(work) / name).items()})
    write_env_fingerprint(folder)


if __name__ == "__main__":
    main(sys.argv[1])
