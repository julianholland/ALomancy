"""MD of all seeds in one job with torch-sim (``training.engine: torchsim``).

``run_md_batched`` is the batched counterpart of ``md_wfl.run_md``: the
same settings (``md_kwargs``), the same output, but every seed of the loop
is a system of one torch-sim state, stepped together on one GPU, instead of
one job per seed. ``md_wfl.generate`` submits it as a single job and reads
the results exactly as before.

What carries over from ``run_md``, per seed:

- equilibration (NVT Langevin at ``equilibration_temperature``, not
  recorded), then production in NVT Langevin or anisotropic NPT Langevin
  (``-pressure`` as external pressure, every axis);
- a snapshot every ``md_snapshot_interval`` steps, appended to
  ``md_output_<i>/<name>.xyz`` with ``info["md_frame"]`` (production step)
  and the seed's own info; ``traj_interval`` frames to
  ``md_output_<i>/md_trajectory.xyz``;
- the stop rules: a run stops when a recorded frame has a non-finite force
  or a force component above 1000 eV/Å, or when its dynamics raise. Its
  frames so far are kept.

Batching rules:

- **One state per pbc.** A torch-sim state has one ``pbc`` for all its
  systems, so seeds are grouped by ``pbc`` and each group runs as its own
  batch, one group after another in the same job. Seeds of any size mix
  within a group (no ``max_atoms_per_batch`` cap: MD seeds are few).
- **One run's failure never stops the others.** Each segment between
  snapshots starts from a copy of the state. If the batch raises, or any
  system comes out with non-finite energy, forces or positions, the segment
  is rerun from that copy for each system alone. Only the systems that fail
  alone stop; the rest go on together.
- **Thermostat**: torch-sim's BAOAB Langevin with ``gamma = friction``.
  Both ASE's ``Langevin`` and torch-sim take the friction in inverse ASE
  time units, so the same ``md_kwargs.friction`` gives the same
  coupling. Momenta start from the seed's own (zero unless set), as with
  ASE: no Maxwell-Boltzmann draw.
- **NPT** matches ASE's ``LangevinBAOAB`` defaults: damping rate 1/T_tau
  with T_tau = 50 dt for the atoms, barostat time P_tau = 20 T_tau
  (torch-sim's ``b_tau``) and damping rate 1/P_tau for the cell. torch-sim
  takes frictions in mass/time, so they are converted with the system's
  mean atomic mass (exact for one element; in a mixed system light atoms
  are damped faster than heavy ones, where ASE damps all at one rate) and
  torch-sim's cell mass. The three cell lengths move independently, without
  shear. NPT runs agree with ASE statistically, not frame by frame. The
  model computes stress for NPT.
- **Random numbers**: one generator for the batch, seeded from the seeds'
  ``md_seed`` (else their job ids). A restart reproduces the batch, not
  each seed's ASE trajectory.

Remote code: a module-level function (ExPyRe pickles by reference);
changing it needs ``alomancy upgrade-hpc``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.io import write

from alomancy.mlip.base import CalculatorSpec
from alomancy.structure_generation.md.md_wfl import md_snapshot_interval

logger = logging.getLogger(__name__)

#: run_md's stop rule: any force component above this (eV/Å).
MAX_FORCE = 1000.0
T_TAU_IN_STEPS = 50.0  # ASE LangevinBAOAB: T_tau = 50 dt
P_TAU_IN_T_TAU = 20.0  # ASE LangevinBAOAB: P_tau = 20 T_tau


def _batch_seed(structures: list[Atoms]) -> int:
    entropy = [
        int(a.info.get("md_seed", a.info.get("job_id", i)))
        for i, a in enumerate(structures)
    ]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


class _Batch:
    """The running systems: the torch-sim state and, per system, its run
    index (into the seeds and output directories)."""

    def __init__(self, state: Any, runs: list[int]) -> None:
        self.state = state
        self.runs = runs


def _finite_per_system(state: Any) -> list[bool]:
    import torch

    bad = (
        ~torch.isfinite(state.forces).all(dim=1)
        | ~torch.isfinite(state.positions).all(dim=1)
    ).to(torch.int64)
    per_system = torch.zeros(state.n_systems, dtype=torch.int64, device=bad.device)
    per_system.index_add_(0, state.system_idx, bad)
    energy_ok = torch.isfinite(state.energy)
    return ((per_system == 0) & energy_ok).tolist()


def run_md_batched(
    structure_generation_job_dict: dict,
    initial_structures: list[Atoms],
    total_md_runs: int,
    out_dirs: list[str],
    calculator_spec: CalculatorSpec,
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
    """Run MD for every seed in *initial_structures*, run ``i`` writing to
    ``out_dirs[i]``, as one batched torch-sim simulation (module
    docstring). Settings as ``md_wfl.run_md``."""
    import torch
    import torch_sim as ts
    from torch_sim.integrators.md import MDState

    if len(initial_structures) != len(out_dirs):
        raise ValueError(
            f"run_md_batched got {len(initial_structures)} structures and "
            f"{len(out_dirs)} output directories."
        )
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
    npt = ensemble.lower() == "npt"
    name = structure_generation_job_dict["name"]
    for out_dir in out_dirs:
        Path(out_dir).mkdir(parents=True, exist_ok=True)

    model = calculator_spec.build_torchsim(compute_stress=npt)
    dt = timestep_fs * units.fs
    seeds = [a.copy() for a in initial_structures]
    for a in seeds:
        a.calc = None

    def kT(temperature_k: float) -> float:
        return units.kB * temperature_k

    def initial_state(runs: list[int]) -> Any:
        structures = [seeds[i] for i in runs]
        state = ts.initialize_state(
            [a.copy() for a in structures], model.device, model.dtype
        )
        state.rng = _batch_seed(structures)
        out = model(state)
        momenta = np.concatenate([a.get_momenta() for a in structures])
        return MDState.from_state(
            state,
            momenta=torch.as_tensor(momenta, device=model.device, dtype=model.dtype),
            energy=out["energy"],
            forces=out["forces"],
        )

    def to_npt(state: Any) -> Any:
        # torch-sim's NPT (Gronbech-Jensen-Farago) takes friction
        # coefficients in mass/time: the damping rate is alpha / m for the
        # atoms and cell_alpha / cell_mass for the cell. ASE's T_tau and
        # P_tau are times, so alpha = (system's mean atomic mass) / T_tau
        # (exact for one element) and cell_alpha = cell_mass / P_tau, the
        # cell mass being torch-sim's own, set by the init.
        t_tau = T_TAU_IN_STEPS * dt
        p_tau = P_TAU_IN_T_TAU * t_tau
        mass_sum = torch.zeros(state.n_systems, dtype=state.dtype, device=state.device)
        mass_sum.index_add_(0, state.system_idx, state.masses)
        mean_mass = mass_sum / state.n_atoms_per_system.to(state.dtype)
        npt_state = ts.npt_langevin_anisotropic_init(
            state,
            model,
            kT=kT(temperature),
            dt=dt,
            alpha=mean_mass / t_tau,
            b_tau=p_tau,
        )
        npt_state.cell_alpha = npt_state.cell_masses / p_tau
        return npt_state

    def nvt_step(t_k: float) -> Callable[[Any], Any]:
        return lambda s: ts.nvt_langevin_step(
            s, model, dt=dt, kT=kT(t_k), gamma=friction
        )

    def npt_step(s: Any) -> Any:
        return ts.npt_langevin_anisotropic_step(
            s,
            model,
            dt=dt,
            kT=kT(temperature),
            external_pressure=pressure * units.GPa,
        )

    def frame(state: Any, k: int, run: int, step: int) -> Atoms:
        sl = state.system_idx == k
        atoms = seeds[run].copy()
        atoms.positions = state.positions[sl].detach().double().cpu().numpy()
        atoms.cell = state.row_vector_cell[k].detach().double().cpu().numpy()
        atoms.set_momenta(state.momenta[sl].detach().double().cpu().numpy())
        atoms.info["md_frame"] = int(step)
        return atoms

    def advance(
        batch: _Batch, n: int, step_fn: Callable[[Any], Any], first_step: int | None
    ) -> tuple[Any, list[bool], list[tuple[int, Atoms]]]:
        """n steps of the whole batch; trajectory frames (production only,
        *first_step* not None) are collected, not written, so a segment
        that is rerun per system writes each frame once."""
        state = batch.state
        traj: list[tuple[int, Atoms]] = []
        recording = traj_interval is not None and first_step is not None

        def record(step: int) -> None:
            traj.extend(
                (run, frame(state, k, run, step)) for k, run in enumerate(batch.runs)
            )

        # As ASE's observers: production step 0, then after every step whose
        # number is a multiple of traj_interval.
        if recording and first_step == 0:
            record(0)
        for j in range(n):
            state = step_fn(state)
            step = (first_step or 0) + j + 1
            if recording and step % traj_interval == 0:  # type: ignore[operator]
                record(step)
        return state, _finite_per_system(state), traj

    def segment(
        batch: _Batch, n: int, step_fn: Callable[[Any], Any], first_step: int | None
    ) -> tuple[_Batch, list[int]]:
        """Advance *batch* by n steps; return the systems still running and
        the runs that failed (module docstring: rerun per system)."""
        checkpoint = batch.state.clone()
        try:
            state, ok, traj = advance(batch, n, step_fn, first_step)
            if all(ok):
                _write_traj(traj)
                return _Batch(state, batch.runs), []
            reason = "non-finite values"
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "torch-sim MD segment of %d run(s) failed (%s); rerunning it run by run.",
            len(batch.runs),
            reason,
        )
        survivors: list[Any] = []
        surviving_runs: list[int] = []
        failed: list[int] = []
        for k, run in enumerate(batch.runs):
            single = _Batch(checkpoint[[k]], [run])
            try:
                state, ok, traj = advance(single, n, step_fn, first_step)
            except Exception:
                logger.warning(
                    "Stopping MD run %s (%s): dynamics step raised an exception "
                    "mid-integration. Structures recorded so far are retained.",
                    name,
                    out_dirs[run],
                    exc_info=True,
                )
                failed.append(run)
                continue
            if not ok[0]:
                logger.warning(
                    "Stopping MD run %s (%s): non-finite energy, forces or "
                    "positions. Structures recorded so far are retained.",
                    name,
                    out_dirs[run],
                )
                failed.append(run)
                continue
            _write_traj(traj)
            survivors.append(state)
            surviving_runs.append(run)
        if not survivors:
            return _Batch(None, []), failed
        return (
            _Batch(ts.concatenate_states(survivors), surviving_runs),
            failed,
        )

    def _write_traj(traj: list[tuple[int, Atoms]]) -> None:
        for run, atoms in traj:
            write(
                str(Path(out_dirs[run], "md_trajectory.xyz")),
                atoms,
                format="extxyz",
                append=True,
            )

    n_frames = dict.fromkeys(range(len(seeds)), 0)

    def simulate(runs: list[int]) -> None:
        """Equilibration and production for *runs*, one torch-sim state
        (all of the same pbc)."""
        try:
            batch = _Batch(initial_state(runs), runs)
        except Exception:
            # A seed the model can't even evaluate: start each alone, so only
            # that one is lost.
            states, kept = [], []
            for run in runs:
                try:
                    states.append(initial_state([run]))
                    kept.append(run)
                except Exception:
                    logger.warning(
                        "MD run %s (%s): the model could not evaluate the seed.",
                        name,
                        out_dirs[run],
                        exc_info=True,
                    )
            if not states:
                return
            batch = _Batch(ts.concatenate_states(states), kept)

        if equilibration_steps:
            logger.debug(
                "Equilibrating %d MD run(s) for %d NVT steps at %g K.",
                len(batch.runs),
                equilibration_steps,
                equilibration_temperature,
            )
            batch, _ = segment(
                batch, equilibration_steps, nvt_step(equilibration_temperature), None
            )
        if npt and batch.runs:
            batch = _Batch(to_npt(batch.state), batch.runs)
        step_fn = npt_step if npt else nvt_step(temperature)

        production_step = 0
        for _ in range(steps // snapshot_interval):
            if not batch.runs:
                break
            # Record first, then check: the frame that stops a run is kept, as
            # in run_md (it is the kind of structure active learning wants).
            forces = batch.state.forces.detach().double().cpu().numpy()
            system_idx = batch.state.system_idx.cpu().numpy()
            stopping: list[int] = []
            for k, run in enumerate(batch.runs):
                write(
                    str(Path(out_dirs[run], f"{name}.xyz")),
                    frame(batch.state, k, run, production_step),
                    append=True,
                )
                n_frames[run] += 1
                f = np.abs(forces[system_idx == k])
                if not np.isfinite(f).all() or (f > MAX_FORCE).any():
                    logger.warning(
                        "Stopping MD run %s (%s) due to unstable forces: max %s.",
                        name,
                        out_dirs[run],
                        np.nanmax(f, axis=0) if f.size else f,
                    )
                    stopping.append(k)
            if stopping:
                staying = [k for k in range(len(batch.runs)) if k not in stopping]
                if not staying:
                    batch = _Batch(None, [])
                    break
                batch = _Batch(batch.state[staying], [batch.runs[k] for k in staying])
            batch, _ = segment(batch, snapshot_interval, step_fn, production_step)
            production_step += snapshot_interval

    # A torch-sim state has one pbc for all its systems: seeds with
    # different pbc run as separate batches, one after another. Sizes mix
    # freely (no max_atoms_per_batch cap here).
    by_pbc: dict[tuple[bool, ...], list[int]] = {}
    for i, atoms in enumerate(seeds):
        by_pbc.setdefault(tuple(bool(p) for p in atoms.pbc), []).append(i)
    for group in by_pbc.values():
        simulate(group)

    logger.debug(
        "MD runs %s completed: frames per run %s.",
        name,
        [n_frames[i] for i in range(len(seeds))],
    )


def run_md_batched_with_spec(**kwargs: Any) -> None:
    """The remote entry point md_wfl.generate submits (one job for all
    seeds); the model is built on the node from the spec."""
    run_md_batched(**kwargs)
