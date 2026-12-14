"""MD in LAMMPS through ML-IAP (``training.engine: "lammps"``).

One job per seed, as ``md_wfl.run_md``, with the same settings and the same
output: ``out_dir/<name>.xyz`` holds the snapshots (``info["md_frame"]``,
the production step), ``md_trajectory.xyz`` every ``traj_interval``-th step,
and the run stops, keeping its frames, on a non-finite force, a force
component above 1000 eV/Å or a LAMMPS error.

The dynamics mirror ASE's:

- NVT: ``fix nve`` + ``fix langevin`` with damp = 1/friction (ASE's friction
  is per ASE time unit), as ASE's ``Langevin``.
- NPT: ``fix langevin`` (damp T_tau = 50 dt) + ``fix nph tri`` (Pdamp =
  20 T_tau), ``LangevinBAOAB``'s defaults; the cell changes shape and volume
  (anisotropic, shearing). Pressure GPa -> bar (x 1e4).
- Equilibration: NVT Langevin at equilibration_temperature, then
  ``reset_timestep 0``, so ``md_frame`` counts production steps.
- The run starts from the seed's velocities (none: at rest), as ASE.

The seed goes in as LAMMPS's rotated triclinic cell (ASE's ``Prism``);
frames come back by atom id, rotated back into the seed's orientation, so
they are the seed's atoms in the seed's order. Non-periodic axes are
shrink-wrapped (``s``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.io import write

from alomancy.mlip.base import CalculatorSpec
from alomancy.structure_generation.md.md_wfl import md_snapshot_interval

logger = logging.getLogger(__name__)

_kokkos_finalizer_registered = False


def _finalize_kokkos_at_exit(lmp: Any) -> None:
    """Shut Kokkos down from ``atexit``, once per process. Left to the C++
    static destructors, it runs after the CUDA runtime has unloaded and the
    process aborts on exit (``cudaErrorCudartUnloading``, Kokkos_Cuda_Instance,
    fhi-raccoon A100). Only at exit: no LAMMPS instance can be made after."""
    global _kokkos_finalizer_registered
    if _kokkos_finalizer_registered:
        return
    import atexit

    atexit.register(lmp.lib.lammps_kokkos_finalize)
    _kokkos_finalizer_registered = True


# Above this force component (eV/Å) the run is stopped, as run_md.
_MAX_FORCE = 1000.0


def _langevin_seed(atoms: Atoms) -> int:
    """LAMMPS's random seed (Marsaglia's generator, behind fix langevin,
    takes 1..900000000; the caller also uses seed + 1): from md_seed when the
    seed has one (duplicate starts diverge, as run_md), else fresh."""
    md_seed = atoms.info.get("md_seed")
    rng = np.random.default_rng(md_seed)
    return int(rng.integers(1, 900_000_000 - 1))


def _num(value: Any) -> str:
    """A number as LAMMPS reads it (repr of a numpy float, under numpy 2,
    is "np.float64(...)")."""
    return repr(float(value))


def _boundary(atoms: Atoms) -> str:
    return " ".join("p" if periodic else "s" for periodic in atoms.pbc)


def _setup_commands(
    atoms: Atoms, prism: Any, elements: list[str], timestep_fs: float
) -> list[str]:
    """Box, atoms (in the prism's frame) and masses, without a data file."""
    xhi, yhi, zhi, xy, xz, yz = prism.get_lammps_prism()
    commands = [
        "units metal",
        "atom_style atomic",
        "atom_modify map yes",
        "newton on",
        f"boundary {_boundary(atoms)}",
        f"region cell prism 0 {_num(xhi)} 0 {_num(yhi)} 0 {_num(zhi)} {_num(xy)} {_num(xz)} {_num(yz)} units box",
        f"create_box {len(elements)} cell",
    ]
    for i, symbol in enumerate(elements, start=1):
        commands.append(f"mass {i} {_num(Atoms(symbol).get_masses()[0])}")
    commands.append(f"timestep {_num(timestep_fs / 1000.0)}")
    return commands


def _create_atoms(lmp: Any, atoms: Atoms, prism: Any, elements: list[str]) -> None:
    positions = prism.vector_to_lammps(atoms.positions, wrap=True)
    types = [elements.index(s) + 1 for s in atoms.get_chemical_symbols()]
    lmp.create_atoms(
        len(atoms),
        list(range(1, len(atoms) + 1)),
        types,
        positions.ravel().tolist(),
    )
    momenta = atoms.get_momenta()
    if np.any(momenta):
        velocities = atoms.get_velocities()  # Å / ASE time
        # LAMMPS metal: Å/ps
        velocities = prism.vector_to_lammps(velocities) * (units.fs * 1000.0)
        array = lmp.numpy.extract_atom("v")
        order = np.argsort(lmp.numpy.extract_atom("id")[: len(atoms)])
        array[order] = velocities


def _cell_from_box(lmp: Any) -> np.ndarray:
    boxlo, boxhi, xy, yz, xz, _periodicity, _change = lmp.extract_box()
    lx, ly, lz = (hi - lo for hi, lo in zip(boxhi, boxlo, strict=True))
    return np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]])


def _frame(lmp: Any, seed: Atoms, prism: Any) -> tuple[Atoms, np.ndarray, float]:
    """The current structure in the seed's orientation and atom order,
    with its forces (eV/Å) and potential energy (eV)."""
    n = len(seed)
    ids = np.asarray(lmp.numpy.extract_atom("id")[:n])
    order = np.argsort(ids)
    x = np.asarray(lmp.numpy.extract_atom("x")[:n])[order]
    f = np.asarray(lmp.numpy.extract_atom("f")[:n])[order]
    rotation = prism.rot_mat
    frame = seed.copy()
    frame.calc = None
    frame.set_cell(_cell_from_box(lmp) @ rotation.T, scale_atoms=False)
    frame.positions = x @ rotation.T
    frame.set_momenta(None)
    return frame, f @ rotation.T, float(lmp.get_thermo("pe"))


def _langevin(fix_id: str, temperature: float, damp_ps: float, seed: int) -> str:
    return f"fix {fix_id} all langevin {_num(temperature)} {_num(temperature)} {_num(damp_ps)} {seed}"


def _open_lammps(
    seed: Atoms,
    mliap_model: Any,
    kokkos_args: list[str],
    timestep_fs: float,
    log_path: Path | None,
) -> tuple[Any, Any]:
    """A LAMMPS instance holding *seed* with *mliap_model* as its pair
    style, and the seed's Prism. The caller closes it."""
    import lammps
    from ase.calculators.lammps import Prism
    from lammps.mliap import activate_mliappy_kokkos, load_unified_kokkos

    elements = list(dict.fromkeys(seed.get_chemical_symbols()))
    prism = Prism(seed.cell.array, seed.pbc)
    log = ["-log", str(log_path)] if log_path is not None else ["-log", "none"]
    lmp = lammps.lammps(cmdargs=["-nocite", "-screen", "none", *log, *kokkos_args])
    _finalize_kokkos_at_exit(lmp)
    try:
        activate_mliappy_kokkos(lmp)
        for command in _setup_commands(seed, prism, elements, timestep_fs):
            lmp.command(command)
        _create_atoms(lmp, seed, prism, elements)
        load_unified_kokkos(mliap_model)
        lmp.command("pair_style mliap unified EXISTS 0")
        lmp.command(f"pair_coeff * * {' '.join(elements)}")
        lmp.command("thermo_style custom step temp pe ke etotal press vol")
    except Exception:
        lmp.close()
        raise
    return lmp, prism


def single_point(
    atoms: Atoms, mliap_model: Any, kokkos_args: list[str]
) -> tuple[float, np.ndarray]:
    """Energy (eV) and forces (eV/Å, the structure's orientation and atom
    order) of *atoms* in LAMMPS (``run 0``): the engine's view of the model,
    for checks against its ASE calculator."""
    lmp, prism = _open_lammps(atoms.copy(), mliap_model, kokkos_args, 0.5, None)
    try:
        lmp.command("run 0 post no")
        _frame_atoms, forces, energy = _frame(lmp, atoms, prism)
    finally:
        lmp.close()
    return energy, forces


def run_md_lammps(
    structure_generation_job_dict: dict,
    initial_structure: Atoms,
    total_md_runs: int,
    out_dir: str,
    mliap_model: Any,
    *,
    kokkos_args: list[str],
    steps: int = 100,
    temperature: float = 300,
    timestep_fs: float = 0.5,
    friction: float = 0.002,
    ensemble: str = "nvt",
    pressure: float = 0.0,
    equilibration_steps: int = 0,
    equilibration_temperature: float = 300.0,
    traj_interval: int | None = None,
    snapshot_oversample: int = 10,
) -> None:
    """run_md's MD (same settings, same files) in LAMMPS, driving
    *mliap_model* (the backend's ``MLIAPUnified``) through ML-IAP."""
    name = structure_generation_job_dict["name"]
    snapshot_interval = md_snapshot_interval(
        structure_generation_job_dict,
        total_md_runs=total_md_runs,
        steps=steps,
        ensemble=ensemble,
        traj_interval=traj_interval,
        snapshot_oversample=snapshot_oversample,
        equilibration_steps=equilibration_steps,
        equilibration_temperature=equilibration_temperature,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = initial_structure.copy()
    random_seed = _langevin_seed(seed)
    # ASE's friction is per ASE time unit; LAMMPS's damp is a time in ps.
    nvt_damp_ps = 1.0 / friction / units.fs / 1000.0
    t_tau_ps = 50 * timestep_fs / 1000.0
    p_tau_ps = 20 * t_tau_ps
    log_path = out / f"{name}_{seed.info.get('job_id', 0)}.lammps.log"

    snapshots = out / f"{name}.xyz"
    traj_path = out / "md_trajectory.xyz"
    recorded = 0
    try:
        # A seed LAMMPS can't take (an element the model doesn't know, a
        # degenerate cell) fails here and records nothing: generate()
        # replaces it like any run that never stepped.
        lmp, prism = _open_lammps(seed, mliap_model, kokkos_args, timestep_fs, log_path)
    except Exception:
        logger.warning(
            "LAMMPS MD run %s could not start; no structures recorded.",
            name,
            exc_info=True,
        )
        return
    try:
        lmp.command(f"thermo {snapshot_interval}")

        if equilibration_steps:
            lmp.command("fix integrate all nve")
            lmp.command(
                _langevin(
                    "thermostat", equilibration_temperature, nvt_damp_ps, random_seed
                )
            )
            lmp.command(f"run {equilibration_steps}")
            lmp.command("unfix thermostat")
            lmp.command("unfix integrate")
            lmp.command("reset_timestep 0")

        if ensemble.lower() == "nvt":
            lmp.command("fix integrate all nve")
            lmp.command(
                _langevin("thermostat", temperature, nvt_damp_ps, random_seed + 1)
            )
        else:
            bar = pressure * 1.0e4
            lmp.command(_langevin("thermostat", temperature, t_tau_ps, random_seed + 1))
            lmp.command(
                f"fix integrate all nph tri {_num(bar)} {_num(bar)} {_num(p_tau_ps)}"
            )
        lmp.command("run 0 post no")

        # The steps at which a snapshot is taken (and the force check runs)
        # and, with traj_interval, a trajectory frame is written.
        n_snapshots = steps // snapshot_interval
        snapshot_steps = [k * snapshot_interval for k in range(n_snapshots)]
        traj_steps = (
            set(range(0, n_snapshots * snapshot_interval + 1, traj_interval))
            if traj_interval and snapshot_steps
            else set()
        )
        stops = sorted(
            set(snapshot_steps) | traj_steps | {n_snapshots * snapshot_interval}
        )
        current = 0
        for step in stops:
            if step > current:
                try:
                    lmp.command(f"run {step - current} pre no post no")
                except Exception:
                    logger.warning(
                        "Stopping LAMMPS MD run %s: LAMMPS raised mid-integration "
                        "(likely numerical instability). Structures recorded so "
                        "far are retained.",
                        name,
                        exc_info=True,
                    )
                    break
                current = step
            frame, forces, _energy = _frame(lmp, seed, prism)
            frame.info["md_frame"] = step
            if step in traj_steps:
                write(str(traj_path), frame, format="extxyz", append=True)
            if step not in snapshot_steps:
                continue
            write(str(snapshots), frame, format="extxyz", append=True)
            recorded += 1
            max_forces = np.max(np.abs(forces), axis=0)
            if not np.all(np.isfinite(max_forces)) or np.any(max_forces > _MAX_FORCE):
                logger.warning(
                    "Stopping LAMMPS MD run %s due to unstable forces: %s",
                    name,
                    max_forces,
                )
                break
    except Exception:
        logger.warning(
            "LAMMPS MD run %s failed after %d recorded structure(s); those are "
            "retained.",
            name,
            recorded,
            exc_info=True,
        )
    finally:
        lmp.close()
    logger.debug("LAMMPS MD run %s completed, %d structures generated.", name, recorded)


def kokkos_args() -> list[str]:
    """KOKKOS on the job's GPU, or on the host without one (MACE then
    needs MACE_ALLOW_CPU, set here)."""
    import torch

    from alomancy.mlip.lammps_engine import KOKKOS_GPU_ARGS, KOKKOS_HOST_ARGS

    if torch.cuda.is_available():
        return list(KOKKOS_GPU_ARGS)
    os.environ.setdefault("MACE_ALLOW_CPU", "true")
    return list(KOKKOS_HOST_ARGS)


def run_md_lammps_with_spec(
    structure_generation_job_dict: dict,
    initial_structure: Atoms,
    total_md_runs: int,
    out_dir: str,
    calculator_spec: CalculatorSpec,
    **run_md_kwargs: Any,
) -> None:
    """Per-seed remote worker (md_wfl.generate, engine lammps): builds the
    model's ML-IAP object on the node from the spec, then runs the MD."""
    args = kokkos_args()  # before the model: MACE reads MACE_ALLOW_CPU then
    run_md_lammps(
        structure_generation_job_dict,
        initial_structure,
        total_md_runs,
        out_dir,
        calculator_spec.build_lammps_mliap(),
        kokkos_args=args,
        **run_md_kwargs,
    )
