"""``training.engine: "lammps"``: MD in LAMMPS through its ML-IAP interface.

Only structure generation's MD runs in LAMMPS; committee prediction, fit
evaluation and MLIP relaxation stay on the ASE calculator (they compare the
engine with ``"torchsim"``, so ``"lammps"`` takes the ASE path).

- **The model comes from its trainer** (``get_lammps_mliap_model``): MACE's
  own ``LAMMPS_MLIAP_MACE`` and SevenNet's own ``SevenNetMLIAPWrapper``, built
  in memory on the node and handed to LAMMPS with ``load_unified_kokkos``. No file
  is exported.
- **LAMMPS is the Python ``lammps`` module** of the job's interpreter, built
  with KOKKOS (CUDA on the cluster), PYTHON and ML-IAP with Python
  (``MLIAP_ENABLE_PYTHON``). Message-passing models exchange ghost-atom
  features between layers through KOKKOS's ML-IAP coupling, so KOKKOS is
  required, not only for speed.
- **Where LAMMPS is**: the structure_generation HPC profile's ``lammps``
  block (``pre_cmds`` that make the module importable, and the result of the
  last probe), written by ``alomancy setup-lammps`` once :func:`probe`
  passes on the cluster's login node. Checked at construction.

Settings: ``training.lammps_kwargs`` (:data:`LAMMPS_KWARGS_DEFAULTS`).
"""

from __future__ import annotations

import importlib
import json
import sys
from typing import Any

#: Defaults of training.lammps_kwargs. ``cueq`` uses the model's
#: cuEquivariance kernels (GPU; MACE's converter, SevenNet's use_cueq),
#: which need the cueq packages.
LAMMPS_KWARGS_DEFAULTS: dict[str, Any] = {"cueq": False}

#: The ML-IAP class each backend brings, imported by the probe.
_BACKEND_MLIAP_MODULES = {
    "mace": "mace.calculators.lammps_mliap_mace",
    "sevennet": "sevenn.mliap",
}

#: Where each backend's cuEquivariance kernels come from (CUDA-specific
#: wheels, so not an ALomancy extra).
_CUEQ_EXTRAS = {
    "mace": "pip install 'mace-torch[cueq,cueq-cuda-12]'",
    "sevennet": "pip install 'sevenn[cueq12]'",
}

#: Command-line arguments of a LAMMPS instance with KOKKOS on one GPU, or on
#: the host when there is none (the probe, local tests). newton on and half
#: neighbour lists are what the ML-IAP KOKKOS pair style expects.
KOKKOS_GPU_ARGS = [
    "-k",
    "on",
    "g",
    "1",
    "-sf",
    "kk",
    "-pk",
    "kokkos",
    "newton",
    "on",
    "neigh",
    "half",
]
KOKKOS_HOST_ARGS = [
    "-k",
    "on",
    "t",
    "1",
    "-sf",
    "kk",
    "-pk",
    "kokkos",
    "newton",
    "on",
    "neigh",
    "half",
]


def resolve_lammps_kwargs(training_config: dict | None) -> dict[str, Any]:
    """``training.lammps_kwargs`` with defaults, validated."""
    block = (training_config or {}).get("lammps_kwargs") or {}
    if not isinstance(block, dict):
        raise ValueError(f"training.lammps_kwargs must be a mapping; got {block!r}.")
    unknown = sorted(set(block) - set(LAMMPS_KWARGS_DEFAULTS))
    if unknown:
        raise ValueError(
            f"training.lammps_kwargs has unknown key(s) {unknown}; allowed: "
            f"{sorted(LAMMPS_KWARGS_DEFAULTS)}."
        )
    resolved = {**LAMMPS_KWARGS_DEFAULTS, **block}
    if not isinstance(resolved["cueq"], bool):
        raise ValueError(
            f"training.lammps_kwargs.cueq must be true or false; got {resolved['cueq']!r}."
        )
    return resolved


def validate_lammps_engine(
    training_config: dict | None, trainer_name: str, structure_generation: dict | None
) -> None:
    """Construction-time check of ``training.engine: lammps``: the trainer
    gives an ML-IAP model, and the structure_generation HPC profile has a
    ``lammps`` block whose probe passed (``alomancy setup-lammps``)."""
    from alomancy.mlip.torchsim_engine import resolve_engine

    if resolve_engine(training_config) != "lammps":
        if (training_config or {}).get("lammps_kwargs") is not None:
            resolve_lammps_kwargs(training_config)  # still validated
        return
    resolve_lammps_kwargs(training_config)
    from alomancy.mlip.base import ALomancyTrainer
    from alomancy.registry import resolve

    trainer_class = resolve("mlip_trainer", trainer_name).trainer_class
    if trainer_class.get_lammps_mliap_model is ALomancyTrainer.get_lammps_mliap_model:
        raise ValueError(
            f"training.engine: lammps is not available for the {trainer_name!r} "
            "trainer (it has no LAMMPS ML-IAP model); use engine: ase or torchsim."
        )
    hpc = (structure_generation or {}).get("hpc")
    if not isinstance(hpc, dict):
        return  # no remote MD (no structure_generation section)
    name = hpc.get("hpc_name", "?")
    block = hpc.get("lammps")
    if not isinstance(block, dict) or not (block.get("probe") or {}).get("ok"):
        raise ValueError(
            f"training.engine: lammps runs MD on HPC profile {name!r}, which has "
            "no LAMMPS set up (no 'lammps' block with a passing probe in "
            f"~/.alomancy/hpc_config.yaml). Run 'alomancy setup-lammps {name}'."
        )
    if resolve_lammps_kwargs(training_config)["cueq"] and not block["probe"].get(
        "cueq"
    ):
        raise ValueError(
            "training.lammps_kwargs.cueq: true, but cuEquivariance doesn't import "
            f"in HPC profile {name!r}'s venv (its probe). Install the backend's "
            f"own extra there ({_CUEQ_EXTRAS.get(trainer_name, 'cuequivariance-torch')}"
            f"), then rerun 'alomancy setup-lammps {name}'; or set cueq: false."
        )
    backends = block["probe"].get("backends") or []
    if trainer_name not in backends:
        raise ValueError(
            f"HPC profile {name!r}: the LAMMPS probe found ML-IAP models for "
            f"{backends}, not for the {trainer_name!r} trainer. Rerun "
            f"'alomancy setup-lammps {name}' after installing it there."
        )


def lammps_pre_cmds(hpc: dict) -> list[str]:
    """The profile's ``lammps.pre_cmds`` (module loads, paths), run in a
    LAMMPS MD job after the profile's own pre_cmds."""
    block = hpc.get("lammps") or {}
    cmds = block.get("pre_cmds") or []
    if not isinstance(cmds, list) or not all(isinstance(c, str) for c in cmds):
        raise ValueError(
            f"HPC profile {hpc.get('hpc_name', '?')!r}: lammps.pre_cmds must be a "
            f"list of shell commands; got {cmds!r}."
        )
    return list(cmds)


# -- Probe ---------------------------------------------------------------------


def probe() -> dict[str, Any]:
    """What this interpreter's LAMMPS can do for the engine, without a GPU
    (runs on a login node): ``{"ok", "problems", "version", "kokkos",
    "backends", ...}``. ``ok`` needs the lammps module, KOKKOS, PYTHON,
    ML-IAP with Python and its KOKKOS pair style, and at least one backend's
    ML-IAP class. A KOKKOS build without CUDA is reported in ``kokkos``, not
    a problem: it runs, on the CPU."""
    report: dict[str, Any] = {
        "ok": False,
        "problems": [],
        "python": sys.executable,
        "version": None,
        "kokkos": [],
        "backends": [],
        "cueq": False,
    }
    problems: list[str] = report["problems"]
    try:
        import lammps
    except Exception as error:
        problems.append(f"the lammps Python module doesn't import: {error}")
        return report
    try:
        lmp = lammps.lammps(cmdargs=["-nocite", "-log", "none", "-screen", "none"])
    except Exception as error:
        problems.append(f"LAMMPS doesn't start (shared library?): {error}")
        return report
    try:
        report["version"] = int(lmp.version())
        for package in ("KOKKOS", "PYTHON", "ML-IAP"):
            if not lmp.has_package(package):
                problems.append(f"LAMMPS is built without the {package} package")
        accelerators = lmp.accelerator_config or {}
        report["kokkos"] = list((accelerators.get("KOKKOS") or {}).get("api") or [])
        if not lmp.has_style("pair", "mliap/kk"):
            problems.append(
                "LAMMPS has no pair style mliap/kk (ML-IAP and KOKKOS in one build)"
            )
    finally:
        lmp.close()
    try:
        from lammps.mliap.loader import (  # noqa: F401
            activate_mliappy_kokkos,
            load_unified_kokkos,
        )
    except Exception as error:
        problems.append(
            "LAMMPS's ML-IAP Python coupling isn't available (build with "
            f"MLIAP_ENABLE_PYTHON=on and KOKKOS): {error}"
        )
    if "cuda" in report["kokkos"]:
        # On a CUDA build the coupling hands LAMMPS's device arrays to Python
        # as CuPy arrays (NameError 'cupy' inside compute_forces otherwise;
        # fhi-raccoon, 2026-12-14). A CPU build passes numpy arrays.
        try:
            report["cupy"] = importlib.import_module("cupy").__version__
        except Exception as error:
            problems.append(
                "LAMMPS's KOKKOS CUDA coupling passes GPU arrays to Python "
                f"through CuPy, which doesn't import ({error}): install "
                f"{cupy_package()} in this venv"
            )
    for backend, module in _BACKEND_MLIAP_MODULES.items():
        try:
            importlib.import_module(module)
        except Exception:
            continue
        report["backends"].append(backend)
    if not report["backends"]:
        problems.append(
            "no MLIP backend with an ML-IAP model imports here "
            f"({sorted(_BACKEND_MLIAP_MODULES.values())})"
        )
    # Optional (training.lammps_kwargs.cueq); not a problem without it.
    try:
        importlib.import_module("cuequivariance_torch")
        report["cueq"] = True
    except Exception:
        pass
    report["ok"] = not problems
    return report


def cupy_package() -> str:
    """The CuPy wheel for torch's CUDA major version (``cupy-cuda13x`` for a
    ``cu130`` torch): LAMMPS, torch and CuPy share one CUDA runtime."""
    try:
        import torch

        major = (torch.version.cuda or "").split(".")[0]
    except Exception:
        major = ""
    return f"cupy-cuda{major}x" if major else "cupy-cuda<CUDA major>x"


#: Printed before the probe's JSON, so a caller finds it among whatever the
#: environment's pre_cmds print.
PROBE_MARKER = "ALOMANCY_LAMMPS_PROBE "


def main() -> None:
    """``python -m alomancy.mlip.lammps_engine``: print the probe as one
    marked JSON line (``alomancy setup-lammps`` runs this over ssh)."""
    print(PROBE_MARKER + json.dumps(probe()), flush=True)


def parse_probe_output(output: str) -> dict[str, Any] | None:
    """The probe report in *output* (the marked line), or None."""
    for line in reversed(output.splitlines()):
        if line.startswith(PROBE_MARKER):
            report: dict[str, Any] = json.loads(line[len(PROBE_MARKER) :])
            return report
    return None


if __name__ == "__main__":
    main()
