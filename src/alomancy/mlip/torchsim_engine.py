"""torch-sim as the engine that drives the trained MLIP
(``training.engine: "torchsim"``; default ``"ase"``).

With the ASE engine every MLIP site loops one structure at a time through
an ASE calculator. torch-sim evaluates many structures in one model call,
so the same GPU job does far more work: committee prediction and fit
evaluation (``static_predict``), MLIP relaxation (``relax``) and MD
(``structure_generation/md/torchsim_md.py``).

Rules shared by every site:

- **Batches** hold structures with the same ``pbc`` (a torch-sim state has
  one ``pbc`` for all its systems), filled in order up to
  ``torchsim_kwargs.max_atoms_per_batch`` atoms. torch-sim's own memory
  autobatcher is not used: it refuses to run on a CPU and probes the GPU by
  running ever larger batches.
- **One bad structure never costs the others.** A batch that raises is
  re-run one structure at a time, and only the structures that fail alone
  are reported as failed.
- **The trained model comes from its trainer** (``get_torchsim_model``;
  MACE: ``MaceTorchSimModel``, SevenNet: ``sevenn.torchsim.SevenNetModel``),
  never a hard-coded wrapper.

torch-sim (``torch-sim-atomistic``) needs Python >= 3.12; it is the
optional extra ``alomancy[torchsim]``. Choosing the engine without it
raises at construction, never silently falls back to ASE.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

logger = logging.getLogger(__name__)

# "lammps": MD only, in LAMMPS (mlip/lammps_engine.py); every other site
# compares with "torchsim", so it takes the ASE path.
ENGINES = ("ase", "torchsim", "lammps")
TORCHSIM_KWARGS_DEFAULTS: dict[str, Any] = {
    # Atoms per model call. Small enough for MACE-MP medium in float64 on a
    # 40 GB GPU with room to spare; raise it on bigger cards.
    "max_atoms_per_batch": 2048,
    # None: the trainer's own (MACE float64, SevenNet float32).
    "dtype": None,
}
_DTYPES = ("float32", "float64")


def resolve_engine(training_config: dict | None) -> str:
    """``training.engine``, validated (default ``"ase"``)."""
    engine = (training_config or {}).get("engine", "ase")
    if engine not in ENGINES:
        raise ValueError(f"training.engine must be one of {ENGINES}; got {engine!r}.")
    return str(engine)


def resolve_torchsim_kwargs(training_config: dict | None) -> dict[str, Any]:
    """``training.torchsim_kwargs`` with defaults, validated."""
    block = (training_config or {}).get("torchsim_kwargs") or {}
    if not isinstance(block, dict):
        raise ValueError(f"training.torchsim_kwargs must be a mapping; got {block!r}.")
    unknown = sorted(set(block) - set(TORCHSIM_KWARGS_DEFAULTS))
    if unknown:
        raise ValueError(
            f"training.torchsim_kwargs has unknown key(s) {unknown}; allowed: "
            f"{sorted(TORCHSIM_KWARGS_DEFAULTS)}."
        )
    resolved = {**TORCHSIM_KWARGS_DEFAULTS, **block}
    max_atoms = resolved["max_atoms_per_batch"]
    if isinstance(max_atoms, bool) or not isinstance(max_atoms, int) or max_atoms < 1:
        raise ValueError(
            "training.torchsim_kwargs.max_atoms_per_batch must be a positive "
            f"integer; got {max_atoms!r}."
        )
    if resolved["dtype"] is not None and resolved["dtype"] not in _DTYPES:
        raise ValueError(
            f"training.torchsim_kwargs.dtype must be one of {_DTYPES} or null; "
            f"got {resolved['dtype']!r}."
        )
    return resolved


def check_torchsim_available() -> None:
    """Raise ImportError, saying how to fix it, unless torch_sim imports."""
    if sys.version_info < (3, 12):
        raise ImportError(
            "training.engine: torchsim needs Python >= 3.12 (torch-sim-atomistic "
            f"does not support {sys.version_info.major}.{sys.version_info.minor})."
        )
    if importlib.util.find_spec("torch_sim") is None:
        raise ImportError(
            "training.engine: torchsim needs torch-sim-atomistic, which is not "
            "installed. Install the extra (`pip install 'alomancy[torchsim]'` "
            "or `uv sync --extra torchsim`) here and on every HPC "
            "(`alomancy upgrade-hpc`)."
        )


def validate_engine(training_config: dict | None, trainer_name: str) -> None:
    """Construction-time check of ``training.engine`` and
    ``training.torchsim_kwargs``: torch-sim importable, and the trainer able
    to give a torch-sim model in the requested dtype."""
    if resolve_engine(training_config) != "torchsim":
        return
    dtype = resolve_torchsim_kwargs(training_config)["dtype"]
    from alomancy.mlip.base import ALomancyTrainer
    from alomancy.registry import resolve

    trainer_class = resolve("mlip_trainer", trainer_name).trainer_class
    if trainer_class.get_torchsim_model is ALomancyTrainer.get_torchsim_model:
        raise ValueError(
            f"training.engine: torchsim is not available for the {trainer_name!r} "
            "trainer (it has no torch-sim model); use engine: ase."
        )
    if dtype is not None and dtype not in trainer_class.TORCHSIM_DTYPES:
        raise ValueError(
            f"training.torchsim_kwargs.dtype {dtype!r} is not supported by the "
            f"{trainer_name!r} trainer's torch-sim model; supported: "
            f"{list(trainer_class.TORCHSIM_DTYPES)} (or null for its default)."
        )
    check_torchsim_available()


def torch_dtype(name: str | None, default: str) -> Any:
    import torch

    return {"float32": torch.float32, "float64": torch.float64}[name or default]


def torch_device(device: str | None) -> Any:
    """A torch.device, with an index for CUDA: models such as
    MaceTorchSimModel compare devices including the index, so a bare
    "cuda" never equals the state's "cuda:0"."""
    import torch

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def batch_indices(structures: Sequence[Atoms], max_atoms: int) -> list[list[int]]:
    """Indices of *structures* in batches: same ``pbc`` only, in order, at
    most *max_atoms* atoms each (a bigger structure gets a batch of its
    own)."""
    batches: list[list[int]] = []
    open_batch: dict[tuple[bool, ...], tuple[list[int], int]] = {}
    for i, atoms in enumerate(structures):
        key = tuple(bool(p) for p in atoms.pbc)
        current, n_atoms = open_batch.get(key, ([], 0))
        if current and n_atoms + len(atoms) > max_atoms:
            batches.append(current)
            current, n_atoms = [], 0
        current.append(i)
        open_batch[key] = (current, n_atoms + len(atoms))
    batches.extend(current for current, _ in open_batch.values() if current)
    return sorted(batches, key=lambda b: b[0])


def _voigt(stress_3x3: np.ndarray) -> np.ndarray:
    """ASE's stress order: xx, yy, zz, yz, xz, xy."""
    s = stress_3x3
    return np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])


def _static_batch(
    model: Any, structures: list[Atoms], with_stress: bool
) -> list[dict[str, Any]]:
    import torch
    import torch_sim as ts

    state = ts.initialize_state(
        [a.copy() for a in structures], model.device, model.dtype
    )
    # Stress needs a cell volume: only for a fully periodic batch, and only
    # when asked for (MACE reads the flag per call; SevenNet always computes stress, kept
    # below only for periodic structures when asked for).
    previous = model._compute_stress
    model._compute_stress = with_stress and all(all(a.pbc) for a in structures)
    try:
        out = model(state)
    finally:
        model._compute_stress = previous
    energies = out["energy"].detach().double().cpu().numpy()
    forces = out["forces"].detach().double().cpu().numpy()
    stress = out.get("stress")
    stresses = (
        stress.detach().double().cpu().numpy()
        if isinstance(stress, torch.Tensor)
        else None
    )
    results = []
    start = 0
    for i, atoms in enumerate(structures):
        end = start + len(atoms)
        result: dict[str, Any] = {
            "energy": float(energies[i]),
            "forces": forces[start:end].copy(),
        }
        if stresses is not None and all(atoms.pbc):
            result["stress"] = _voigt(stresses[i])
        start = end
        results.append(result)
    return results


def static_predict(
    model: Any,
    structures: Sequence[Atoms],
    max_atoms: int,
    *,
    with_stress: bool = False,
) -> list[dict[str, Any] | Exception]:
    """Energy (eV), forces (eV/Å) and, with *with_stress* for fully periodic
    structures, stress (ASE Voigt order and sign, eV/Å³) of every structure,
    index-aligned. A structure whose prediction raised gets the exception
    instead, and the others are unaffected. A structure whose stress alone
    fails keeps its energy and forces, without "stress" (as the ASE path,
    which counts it as no stress, not as a failure)."""
    results: list[dict[str, Any] | Exception] = [None] * len(structures)  # type: ignore[list-item]

    def single(i: int) -> dict[str, Any] | Exception:
        try:
            return _static_batch(model, [structures[i]], with_stress)[0]
        except Exception as exc:
            if not with_stress:
                return exc
        try:
            return _static_batch(model, [structures[i]], False)[0]
        except Exception as exc:
            return exc

    for batch in batch_indices(structures, max_atoms):
        try:
            for i, result in zip(
                batch,
                _static_batch(model, [structures[i] for i in batch], with_stress),
                strict=True,
            ):
                results[i] = result
            continue
        except Exception as exc:
            if len(batch) > 1:
                logger.warning(
                    "torch-sim batch of %d structures failed (%s); evaluating "
                    "them one at a time.",
                    len(batch),
                    exc,
                )
        for i in batch:
            results[i] = single(i)
    return results


#: mlip_relaxation.optimizer -> torch-sim's optimizer of the same name.
OPTIMIZER_NAMES = {"FIRE": "fire", "BFGS": "bfgs", "LBFGS": "lbfgs"}


def _max_force_per_system(state: Any) -> Any:
    import torch

    norms = torch.linalg.norm(state.forces, dim=1)
    out = torch.zeros(state.n_systems, device=norms.device, dtype=norms.dtype)
    return out.index_reduce_(0, state.system_idx, norms, "amax", include_self=False)


def _relax_batch(
    model: Any, structures: list[Atoms], fmax: float, steps: int, optimizer: str
) -> list[tuple[Atoms, int, bool]]:
    """Relax one batch (fixed cell). A structure leaves the batch when its
    largest force is at most *fmax*, so it stops moving as in ASE; each
    gets its own step count."""
    import torch
    import torch_sim as ts
    from torch_sim.optimizers import OPTIM_REGISTRY, Optimizer

    init_fn, step_fn = OPTIM_REGISTRY[Optimizer(OPTIMIZER_NAMES[optimizer])]
    state = ts.initialize_state(
        [a.copy() for a in structures], model.device, model.dtype
    )
    opt_state = init_fn(state, model)
    active = list(range(len(structures)))
    done: dict[int, tuple[Atoms, int, bool]] = {}
    n_steps = 0
    while True:
        max_force = _max_force_per_system(opt_state)
        if not torch.isfinite(max_force).all():
            raise FloatingPointError("non-finite forces during relaxation")
        converged = (max_force <= fmax).tolist()
        finished = n_steps >= steps
        leaving = [k for k, c in enumerate(converged) if c or finished]
        if leaving:
            for k in leaving:
                atoms = opt_state[k].to_atoms()[0]
                done[active[k]] = (atoms, n_steps, bool(converged[k]))
            staying = [k for k in range(len(active)) if k not in set(leaving)]
            if not staying:
                break
            opt_state = opt_state[staying]
            active = [active[k] for k in staying]
        opt_state = step_fn(opt_state, model)
        n_steps += 1
    results = []
    for i, original in enumerate(structures):
        atoms, n, conv = done[i]
        relaxed = original.copy()
        relaxed.calc = None
        relaxed.positions = atoms.positions
        results.append((relaxed, n, conv))
    return results


def relax(
    model: Any,
    structures: Sequence[Atoms],
    *,
    fmax: float,
    steps: int,
    optimizer: str,
    max_atoms: int,
) -> list[tuple[Atoms, int, bool] | Exception]:
    """Fixed-cell relaxation of every structure, index-aligned: (relaxed
    copy with the original info, steps taken, converged) or the exception
    that structure raised on its own."""
    if optimizer not in OPTIMIZER_NAMES:
        raise ValueError(
            f"optimizer must be one of {sorted(OPTIMIZER_NAMES)}; got {optimizer!r}."
        )
    results: list[tuple[Atoms, int, bool] | Exception] = [None] * len(structures)  # type: ignore[list-item]
    for batch in batch_indices(structures, max_atoms):
        members = [structures[i] for i in batch]
        try:
            for i, result in zip(
                batch, _relax_batch(model, members, fmax, steps, optimizer), strict=True
            ):
                results[i] = result
            continue
        except Exception as exc:
            if len(batch) == 1:
                results[batch[0]] = exc
                continue
            logger.warning(
                "torch-sim relaxation of a batch of %d structures failed (%s); "
                "relaxing them one at a time.",
                len(batch),
                exc,
            )
        for i in batch:
            try:
                results[i] = _relax_batch(
                    model, [structures[i]], fmax, steps, optimizer
                )[0]
            except Exception as exc:
                results[i] = exc
    return results
