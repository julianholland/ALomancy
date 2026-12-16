import inspect
import logging
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.langevinbaoab import LangevinBAOAB
from ase.units import GPa, fs

from alomancy.configs.remote_info import get_remote_info
from alomancy.mlip.base import CalculatorSpec
from alomancy.remote_submission.executor import submit_n
from alomancy.utils.clean_structures import (
    filter_structures_by_min_bond_distance,
    resolve_ratio,
)
from alomancy.utils.dataset_curation import geometry_digest
from alomancy.utils.seed_selection import mark_structures_for_dft, select_diverse_seeds

logger = logging.getLogger(__name__)

_DEFAULT_NUM_OF_MD_STARTS = 10

# Every run records its starting structure before any MD step, so a run
# with fewer frames than this completed no MD step at all.
_MIN_FRAMES = 2
# The chosen MD seeds (plus any replacements, tagged info["replaces"]) for
# a loop, so restarts resume the same runs.
_SEEDS_FILENAME = "md_seeds.xyz"
# A run's frames stop being candidates once its volume per atom passes this
# multiple of its seed's: under NPT, a model whose stress can't hold the
# cell together lets it grow without bound, and DFT can't run such cells.
_DEFAULT_MAX_VOLUME_RATIO = 3.0

# ALomancy's own defaults for the modular structure_generator entry point
# (generate(), below) -- deliberately different from run_md's own built-in
# defaults (steps=100), which are far too short for real production MD.
# Mirrors md_kwargs' actual runtime shape (including the two nested keys
# generate() pops out before spreading the rest onto run_md's own kwargs)
# so it can also be used, as-is, to display the fully-resolved effective
# config (see active_learning_workflow.py's display_workflow_summary).
_MD_KWARGS_DEFAULTS: dict[str, Any] = {
    "steps": 20000,
    "temperature": 300,
    "timestep_fs": 0.5,
    "traj_interval": None,
    "max_volume_ratio": _DEFAULT_MAX_VOLUME_RATIO,
    "structure_selection_kwargs": {
        "num_of_md_starts": _DEFAULT_NUM_OF_MD_STARTS,
        "enforce_chemical_diversity": False,
        "seed": 803,
    },
}


def md_snapshot_interval(
    structure_generation_job_dict: dict,
    *,
    total_md_runs: int,
    steps: int,
    ensemble: str,
    traj_interval: int | None,
    snapshot_oversample: int,
    equilibration_steps: int,
    equilibration_temperature: float,
) -> int:
    """Check run_md's settings (shared with the torch-sim engine,
    torchsim_md.run_md_batched) and return the snapshot interval:
    snapshot_oversample x num_of_structures_to_generate snapshots in total,
    across all runs; generate() picks the candidates from them."""
    if ensemble.lower() not in ("nvt", "npt"):
        raise ValueError(f"Unknown ensemble {ensemble!r}; must be 'nvt' or 'npt'.")
    if traj_interval is not None and (
        isinstance(traj_interval, bool)
        or not isinstance(traj_interval, int)
        or traj_interval <= 0
    ):
        raise ValueError(
            f"md_kwargs.traj_interval must be a positive integer or null, got "
            f"{traj_interval!r}."
        )

    if (
        isinstance(snapshot_oversample, bool)
        or not isinstance(snapshot_oversample, int)
        or snapshot_oversample < 1
    ):
        raise ValueError(
            "md_kwargs.snapshot_oversample must be a positive integer, got "
            f"{snapshot_oversample!r}."
        )

    num_of_structures_to_generate = structure_generation_job_dict[
        "num_of_structures_to_generate"
    ]
    if num_of_structures_to_generate <= 0:
        raise ValueError(
            "structure_generation.num_of_structures_to_generate must be greater "
            f"than 0, got {num_of_structures_to_generate!r}."
        )
    # Otherwise the snapshot interval below is 0 (ZeroDivisionError).
    if steps * total_md_runs < num_of_structures_to_generate:
        raise ValueError(
            f"md_kwargs.steps ({steps}) x {total_md_runs} MD run(s) is fewer "
            "than structure_generation.num_of_structures_to_generate "
            f"({num_of_structures_to_generate}): each candidate is one MD step "
            "at least."
        )
    if equilibration_steps < 0:
        raise ValueError("equilibration_steps must be non-negative.")
    if equilibration_temperature <= 0:
        raise ValueError("equilibration_temperature must be positive.")
    return max(
        1,
        steps * total_md_runs // (num_of_structures_to_generate * snapshot_oversample),
    )


def run_md(
    structure_generation_job_dict: dict,
    initial_structure: Atoms,
    total_md_runs: int,
    out_dir,
    calculator,
    steps=100,
    temperature=300,
    timestep_fs: float = 0.5,
    friction: float = 0.002,
    ensemble: str = "nvt",
    pressure: float = 0.0,
    equilibration_steps: int = 0,
    equilibration_temperature: float = 300.0,
    traj_interval: int | None = None,
    snapshot_oversample: int = 10,
):
    """
    ensemble : {"nvt", "npt"}
        "nvt" runs fixed-cell Langevin dynamics. "npt" runs LangevinBAOAB
        with a barostat targeting `pressure` (GPa); the cell is free to
        fluctuate in shape and volume.
    pressure : float
        Target external pressure in GPa, only used when ensemble="npt".
        ASE's externalstress is the negative of pressure (positive pressure
        compresses), so it is derived here as -pressure * ase.units.GPa.
    equilibration_steps : int
        Number of initial fixed-cell NVT Langevin steps that are not written to
        the production trajectory. Zero disables equilibration.
    equilibration_temperature : float
        Temperature in K used during the initial NVT equilibration.
    calculator :
        The ASE calculator that drives the dynamics: the trained model's own
        calculator, built on the remote node by ``_run_md_with_spec`` from a
        ``CalculatorSpec``.
    snapshot_oversample : int
        Snapshots are recorded this many times more often than the
        candidates finally needed (default 10). Every snapshot stays in
        ``out_dir/<name>.xyz`` (with ``info["md_frame"]``, the MD step) as
        a viewable trajectory; ``generate`` then keeps the physical ones
        and picks frames spread out over each run. A run that goes
        unstable early still yields several usable frames this way.
    traj_interval : int, optional
        When set, every ``traj_interval``-th production MD step is appended
        to ``out_dir/md_trajectory.xyz`` (extxyz), a full-resolution record
        alongside the subsampled candidate snapshots. ``None`` (default)
        writes no trajectory file. Equilibration steps are never written.
    """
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
    Path(out_dir).mkdir(exist_ok=True, parents=True)

    atom_traj_list = []

    md_structure = initial_structure.copy()
    md_structure.calc = calculator

    # md_seed is set by select_initial_structures when a structure is reused
    # across more than one concurrent job (not enough selectable structures
    # to give every job a unique starting point). Seeding Langevin's rng
    # per-job makes duplicate starting structures diverge into different
    # trajectories instead of running identical MD; without it, falls back
    # to ASE's own default (numpy's global RNG).
    md_seed = md_structure.info.get("md_seed")
    rng = np.random.default_rng(md_seed) if md_seed is not None else None

    logfile = str(
        Path(
            out_dir,
            f"{structure_generation_job_dict['name']}_{md_structure.info['job_id']}.log",
        )
    )

    if equilibration_steps:
        logger.debug(
            "Equilibrating MD run %s for %d NVT steps at %g K.",
            structure_generation_job_dict["name"],
            equilibration_steps,
            equilibration_temperature,
        )
        equilibration = Langevin(
            atoms=md_structure,
            timestep=timestep_fs * fs,
            temperature_K=equilibration_temperature,
            friction=friction,
            rng=rng,
            logfile=logfile,
        )
        equilibration.run(steps=equilibration_steps)

    logger.debug(
        "MD run %s: ensemble=%s%s.",
        structure_generation_job_dict["name"],
        ensemble.upper(),
        f", target pressure={pressure} GPa" if ensemble.lower() == "npt" else "",
    )

    dyn: Langevin | LangevinBAOAB
    if ensemble.lower() == "nvt":
        dyn = Langevin(
            atoms=md_structure,
            timestep=timestep_fs * fs,
            temperature_K=temperature,
            friction=friction,
            rng=rng,
            logfile=logfile,
        )
    else:  # "npt", validated above
        dyn = LangevinBAOAB(
            atoms=md_structure,
            timestep=timestep_fs * fs,
            temperature_K=temperature,
            # externalstress is the negative of pressure (see ASE docstring);
            # must not be None, or LangevinBAOAB never activates the
            # barostat and silently runs fixed-cell dynamics instead of NPT.
            externalstress=-pressure * GPa,
            hydrostatic=False,
            rng=rng,
            logfile=logfile,
        )
    if traj_interval is not None:
        traj_path = Path(out_dir, "md_trajectory.xyz")
        last_written: dict[str, int | None] = {"step": None}

        def _write_traj_frame() -> None:
            # ASE calls observers again at the start of every dyn.run(), so
            # the step closing one snapshot segment would otherwise be
            # written twice.
            if dyn.nsteps == last_written["step"]:
                return
            last_written["step"] = dyn.nsteps
            write(str(traj_path), dyn.atoms, format="extxyz", append=True)

        dyn.attach(_write_traj_frame, interval=traj_interval)

    for _ in range(steps // snapshot_interval):
        # recording -- happens before any force check/dynamics step below,
        # so whatever triggers a stop (excessive forces, non-finite forces,
        # or an outright exception) still leaves the structure that
        # triggered it captured in the trajectory. That structure -- right
        # at the edge of what the committee can currently describe -- is
        # exactly the kind active learning most needs; silently discarding
        # it (e.g. by letting an exception propagate and kill the whole
        # remote job with nothing recovered) would throw away the most
        # informative candidate this run produced.
        frame = dyn.atoms.copy()
        frame.info["md_frame"] = int(dyn.nsteps)
        write(
            str(Path(out_dir, f"{structure_generation_job_dict['name']}.xyz")),
            frame,
            append=True,
        )
        atom_traj_list.append(frame)

        # force check -- also catches non-finite (NaN/Inf) forces, which a
        # bare ">" comparison silently lets through (e.g. `np.nan > 1000`
        # is False), letting an unstable run keep going and pollute the
        # trajectory with garbage structures instead of stopping cleanly.
        try:
            max_forces = np.max(np.abs(dyn.atoms.get_forces()), axis=0)
            unstable = not np.all(np.isfinite(max_forces)) or np.any(max_forces > 1000)
        except Exception:
            logger.warning(
                "Stopping MD run %s: force evaluation raised an exception "
                "(likely a numerically unstable structure, e.g. a gap in "
                "the committee's PES). The structure just recorded is "
                "retained.",
                structure_generation_job_dict["name"],
                exc_info=True,
            )
            break
        if unstable:
            logger.warning(
                "Stopping MD run %s due to unstable forces: %s",
                structure_generation_job_dict["name"],
                max_forces,
            )
            break

        # run -- also guarded: an exception raised mid-integration (e.g.
        # the integrator numerically diverging between recorded snapshots)
        # must not discard the structures already written above.
        try:
            dyn.run(steps=snapshot_interval)
        except Exception:
            logger.warning(
                "Stopping MD run %s: dynamics step raised an exception "
                "mid-integration (likely numerical instability). "
                "Structures recorded so far are retained.",
                structure_generation_job_dict["name"],
                exc_info=True,
            )
            break

    logger.debug(
        f"MD run {structure_generation_job_dict['name']} completed, {len(atom_traj_list)} structures generated."
    )


# ---------------------------------------------------------------------------
# Modular AL architecture: structure_generator registry entry points.
#
# generate() is a local orchestrator (see the architecture plan's
# remote-submission-shape decision): called once by the skeleton with the
# full eligible seed population, it selects a diversity-maximizing subset
# via utils.seed_selection and fans out one remote MD job per selected seed
# via submit_n (EZGA picks its seeds the same way, but runs one job). Committee scoring of the
# candidates lives in the skeleton (ActiveLearningWorkflow.predict), not
# in this module.
# ---------------------------------------------------------------------------


# The keys structure_generation.md_kwargs may hold (configs/schema.py):
# run_md's own settings, taken from its signature so a new one is known
# automatically, plus MD's seed selection block.
_RUN_MD_INTERNAL_PARAMS = {
    "structure_generation_job_dict",
    "initial_structure",
    "total_md_runs",
    "out_dir",
    "calculator",
}
_MD_KWARGS_SCHEMA: dict[str, Any] = {
    **dict.fromkeys(
        p
        for p in inspect.signature(run_md).parameters
        if p not in _RUN_MD_INTERNAL_PARAMS
    ),
    "max_volume_ratio": None,
    "structure_selection_kwargs": dict.fromkeys(
        ("num_of_md_starts", "enforce_chemical_diversity", "seed")
    ),
}
# md_kwargs read by generate() itself, never passed on to run_md.
_GENERATE_ONLY_KEYS = ("structure_selection_kwargs", "max_volume_ratio")


def _max_volume_ratio(md_kwargs: dict) -> float | None:
    """md_kwargs.max_volume_ratio: a finite number above 1, or None (off)."""
    ratio: float | None = resolve_ratio(
        md_kwargs.get("max_volume_ratio", _DEFAULT_MAX_VOLUME_RATIO),
        "structure_generation.md_kwargs.max_volume_ratio",
    )
    return ratio


def validate_kwargs(sg_config: dict, *, elements: list[str], seed: int) -> None:  # noqa: ARG001
    """Construction-time check (registry hook) of the md_kwargs that
    generate() reads itself."""
    _max_volume_ratio(sg_config.get("md_kwargs") or {})


def _cell_volume(atoms: Atoms) -> float:
    """|det(cell)|: 0 for a degenerate cell, where get_volume() raises."""
    with np.errstate(all="ignore"):
        return abs(float(np.linalg.det(atoms.cell.array)))


def _cut_expanded(frames: list[Atoms], ratio: float | None) -> int:
    """Index of a run's first frame whose volume per atom is above *ratio*
    times its seed's (frames[0]), or len(frames) if none is (or the
    filter is off, or the seed isn't a periodic cell with a finite,
    positive volume)."""
    if ratio is None or not frames or not frames[0].pbc.all():
        return len(frames)
    seed_volume = _cell_volume(frames[0])
    if not np.isfinite(seed_volume) or seed_volume <= 0:
        return len(frames)
    limit = ratio * seed_volume / len(frames[0])
    for index, frame in enumerate(frames[1:], start=1):
        volume = _cell_volume(frame) / len(frame)
        if not np.isfinite(volume) or volume > limit:
            return index
    return len(frames)


def _run_md_with_spec(
    structure_generation_job_dict: dict,
    initial_structure: Atoms,
    total_md_runs: int,
    out_dir: str,
    calculator_spec: CalculatorSpec,
    **run_md_kwargs: Any,
) -> None:
    """Per-seed remote worker for generate() below: builds the trained
    model's calculator on the node, through the trainer that trained it
    (``calculator_spec.build()``), then runs the dynamics. Only the spec
    crosses the ExPyRe boundary, never a live calculator."""
    run_md(
        structure_generation_job_dict=structure_generation_job_dict,
        initial_structure=initial_structure,
        total_md_runs=total_md_runs,
        out_dir=out_dir,
        calculator=calculator_spec.build(),
        **run_md_kwargs,
    )


def _candidates_path(base_name: str, name: str) -> Path:
    return Path(
        "results", base_name, "structure_generation", f"{name}_generated_candidates.xyz"
    )


def output_paths(config: dict, *, base_name: str, name: str) -> list[Path]:  # noqa: ARG001
    """Coarse restart check, mirroring the DFT evaluator's pattern: the one
    consolidated candidates file generate() writes once every selected seed
    has produced a trajectory. Fine-grained, per-seed reuse (n_existing) is
    already handled internally by generate() itself.
    """
    return [_candidates_path(base_name, name)]


def read_existing_result(config: dict, *, base_name: str, name: str) -> list[Atoms]:  # noqa: ARG001
    path = _candidates_path(base_name, name)
    if not path.exists():
        raise ValueError(f"No cached structure-generation result at {path}.")
    return list(read(path, ":", format="extxyz"))


def generate(
    seed_atoms: list[Atoms],
    calculator_spec: CalculatorSpec,
    config: dict,
    *,
    base_name: str,
    name: str,
    hpc: dict,
    max_time: str,
    elements: list[str] | None = None,  # noqa: ARG001 -- MD needs no species
    seed: int | None = None,  # noqa: ARG001 -- md_kwargs.structure_selection_kwargs.seed
) -> list[Atoms]:
    """Local orchestrator: select a diversity-maximizing subset of
    seed_atoms (via utils.seed_selection.select_diverse_seeds), then fan
    out one remote MD job per selected seed through the generic submit_n
    mechanism. Each job builds the trained model's calculator from
    *calculator_spec* (the trainer that trained it, training.trainer).

    config carries only generator-specific settings (md_kwargs);
    name/hpc/max_time are explicit kwargs. md_kwargs holds run_md's own
    direct kwargs (steps, temperature, ensemble, pressure, ...) -- defaults
    to _MD_KWARGS_DEFAULTS (steps=20000, temperature=300, timestep_fs=0.5)
    rather than run_md's own far-shorter defaults, merged with whatever the
    config overrides -- plus structure_selection_kwargs
    (``select_diverse_seeds``' own params -- num_of_md_starts, defaulting here to 10,
    enforce_chemical_diversity, seed), MD-specific so it lives under
    md_kwargs.
    structure_generation's own top-level structure_selection_kwargs is
    unrelated and generator-agnostic (filter_eligible_structures, called
    once by the skeleton before any generator dispatch).
    """
    candidates_path = _candidates_path(base_name, name)
    if candidates_path.exists():
        logger.info(
            "Structure generation already done for %s/%s, loading cached candidates.",
            base_name,
            name,
        )
        return list(read(candidates_path, ":", format="extxyz"))

    md_kwargs = dict(config.get("md_kwargs", {}))
    selection_kwargs = md_kwargs.pop("structure_selection_kwargs", {})
    max_volume_ratio = _max_volume_ratio(md_kwargs)
    md_kwargs.pop("max_volume_ratio", None)
    # Only run_md's own flat kwargs (steps, temperature, ...) get
    # ALomancy's defaults merged in here (deliberately different from
    # run_md's own steps=100 default, far too short for real production
    # MD); structure_selection_kwargs has its own defaults, resolved
    # separately.
    _run_md_kwargs_defaults = {
        k: v for k, v in _MD_KWARGS_DEFAULTS.items() if k not in _GENERATE_ONLY_KEYS
    }
    md_kwargs = {**_run_md_kwargs_defaults, **md_kwargs}
    md_dir = Path("results", base_name, "structure_generation")
    seeds_path = md_dir / _SEEDS_FILENAME
    target_file = f"{name}.xyz"
    selection_seed = selection_kwargs.get("seed", 803)

    # The chosen seeds are saved so a restart resumes the same MD runs
    # (run i always lives in md_output_i) instead of drawing new ones.
    if seeds_path.exists():
        seeds = list(read(seeds_path, ":", format="extxyz"))
    else:
        seeds = select_diverse_seeds(
            base_name=base_name,
            job_name=name,
            eligible_structures=seed_atoms,
            num_of_md_starts=selection_kwargs.get(
                "num_of_md_starts", _DEFAULT_NUM_OF_MD_STARTS
            ),
            enforce_chemical_diversity=selection_kwargs.get(
                "enforce_chemical_diversity", False
            ),
            seed=selection_seed,
        )
        md_dir.mkdir(parents=True, exist_ok=True)
        write(seeds_path, seeds, format="extxyz")
    # Replacement seeds don't change the sampling stride: run_md spaces its
    # snapshots by the number of MD runs originally planned.
    total_md_runs = sum(1 for a in seeds if "replaces" not in a.info)

    def out_dir(i: int) -> Path:
        return md_dir / f"md_output_{i}"

    def item(i: int) -> str:
        # A replacement fills its original's slot, so the report sees one
        # item whose retry succeeded (analysis/report/current_events.py).
        return f"md_run_{seeds[i].info.get('replaces', i)}"

    def n_frames(i: int) -> int:
        path = out_dir(i) / target_file
        if not path.exists():
            return 0
        try:
            return len(read(path, ":", format="extxyz"))
        except Exception:
            return 0

    remote_info = None

    def submit(indices: list[int]) -> None:
        nonlocal remote_info
        if remote_info is None:
            job_hpc = hpc
            if calculator_spec.engine == "lammps":
                # The profile's LAMMPS setup (module loads, library paths)
                # after its own pre_cmds (venv).
                from alomancy.mlip.lammps_engine import lammps_pre_cmds

                job_hpc = {
                    **hpc,
                    "pre_cmds": [*(hpc.get("pre_cmds") or []), *lammps_pre_cmds(hpc)],
                }
            remote_info = get_remote_info(
                {"hpc": job_hpc, "name": name, "max_time": max_time},
                input_files=[calculator_spec.model_path],
            )
        # run_md (unchanged, shared with the old production path) still
        # reads its own "name" out of structure_generation_job_dict rather
        # than taking it as an explicit kwarg -- config itself no longer
        # carries "name" (it's hardcoded by the skeleton, not user config),
        # so it's merged in here rather than changing run_md.
        structure_generation_job_dict = {**config, "name": name}
        # output_files is set explicitly per job (keyed by the run's own
        # index), since submit_n derives its positional job_id from the
        # position within job_configs, not from the run index.
        if calculator_spec.engine == "torchsim":
            # Every run in one job, stepped together on one GPU
            # (torchsim_md.py); each still writes its own md_output_<i>.
            from alomancy.structure_generation.md.torchsim_md import (
                run_md_batched_with_spec,
            )

            out_dirs = [str(out_dir(i)) for i in indices]
            batched_config = {
                "function_kwargs": {
                    "structure_generation_job_dict": structure_generation_job_dict,
                    "initial_structures": [seeds[i] for i in indices],
                    "total_md_runs": total_md_runs,
                    "out_dirs": out_dirs,
                    "calculator_spec": calculator_spec,
                    **md_kwargs,
                },
                "output_files": out_dirs,
                "item": "md_batch_" + "_".join(str(i) for i in indices),
                # Per-run items too, so a replacement run that succeeds in
                # this job resolves its original's md_no_steps warning.
                "items": [item(i) for i in indices],
            }
            logger.warning(
                "torch-sim engine: all %d MD run(s) of %s share one job, which "
                "gets the walltime of one run (max_time %s). If runs are cut "
                "short at the walltime, raise structure_generation.max_time.",
                len(indices),
                base_name,
                max_time,
            )
            submit_n(run_md_batched_with_spec, [batched_config], remote_info)
            return
        job_configs = [
            {
                "function_kwargs": {
                    "structure_generation_job_dict": structure_generation_job_dict,
                    "initial_structure": seeds[i],
                    "total_md_runs": total_md_runs,
                    "out_dir": str(out_dir(i)),
                    "calculator_spec": calculator_spec,
                    **md_kwargs,
                },
                "output_files": [str(out_dir(i))],
                "item": item(i),
            }
            for i in indices
        ]
        worker = _run_md_with_spec
        if calculator_spec.engine == "lammps":
            # One LAMMPS run per seed, as ASE's (lammps_md.py).
            from alomancy.structure_generation.md.lammps_md import (
                run_md_lammps_with_spec,
            )

            worker = run_md_lammps_with_spec
        submit_n(worker, job_configs, remote_info)

    # First pass: every run with no output directory yet (a fresh start, or
    # runs never submitted before an interruption).
    unsubmitted = [i for i in range(len(seeds)) if not out_dir(i).exists()]
    if unsubmitted:
        submit(unsubmitted)

    # One replacement round: a run that recorded only its starting
    # structure (or nothing) never completed an MD step, so its seed is
    # replaced once by a structure not used yet. Runs that did step are
    # kept, however short -- their frames are real candidates.
    replaced = {a.info["replaces"] for a in seeds if "replaces" in a.info}
    not_started = [
        i
        for i in range(len(seeds))
        if n_frames(i) < _MIN_FRAMES
        and "replaces" not in seeds[i].info
        and i not in replaced
    ]
    if not_started:
        logger.warning(
            "MD run(s) %s for %s completed no MD step; replacing their seeds once.",
            not_started,
            base_name,
            extra={
                "event": "md_no_steps",
                "data": {
                    "n": len(not_started),
                    "total": len(seeds),
                    "items": [item(i) for i in not_started],
                },
            },
        )
        replacements = _replacement_seeds(
            seed_atoms, seeds, len(not_started), seed=selection_seed + len(seeds)
        )
        new_indices = []
        for failed_index, replacement in zip(not_started, replacements, strict=True):
            replacement.info["replaces"] = failed_index
            seeds.append(replacement)
            new_indices.append(len(seeds) - 1)
        mark_structures_for_dft(replacements, base_name, name)
        write(seeds_path, seeds, format="extxyz")
        submit(new_indices)

    completed = [i for i in range(len(seeds)) if n_frames(i) >= _MIN_FRAMES]
    unfinished = [
        i
        for i in range(len(seeds))
        if i not in completed and not any(a.info.get("replaces") == i for a in seeds)
    ]
    if unfinished:
        logger.warning(
            "MD run(s) %s for %s still completed no MD step after replacement; "
            "continuing with the %d run(s) that did.",
            unfinished,
            base_name,
            len(completed),
            extra={
                "event": "md_unfinished",
                "data": {"n": len(unfinished), "items": [item(i) for i in unfinished]},
            },
        )
    if not completed:
        raise RuntimeError(
            f"No MD run for {base_name} completed a single MD step (seeds and "
            f"replacements all failed). Check the MD logs in {md_dir}/md_output_*. "
            "Nothing was cached, so a restart will retry."
        )

    # Each run's file is its whole (oversampled) trajectory and stays as
    # it is; the candidates are its physical frames, spread over the run.
    # A run is cut at its first frame past max_volume_ratio x its seed's
    # volume: once the cell has blown up, later frames are suspect too.
    frames_per_run = []
    expanded_per_run = []
    recorded: list[Atoms] = []
    for i in completed:
        frames = list(read(out_dir(i) / target_file, ":", format="extxyz"))
        frames_per_run.append(len(frames))
        cut = _cut_expanded(frames, max_volume_ratio)
        expanded_per_run.append(len(frames) - cut)
        for position, frame in enumerate(frames[1:cut], start=1):  # 0 = the seed
            frame.info["md_run"] = i
            frame.info.setdefault("md_frame", position)
            recorded.append(frame)
    expanded_runs = [i for i, n in zip(completed, expanded_per_run) if n]
    ensemble = str(md_kwargs.get("ensemble", "nvt")).lower()  # run_md's default
    if expanded_runs:
        logger.warning(
            "%d MD run(s) for %s expanded past %g x their starting volume "
            "(ensemble %s, pressure %g GPa); the %d frame(s) from that point "
            "on are not candidates. The model's stress lets the cell grow "
            "without bound: add a small positive pressure "
            "(structure_generation.md_kwargs.pressure, e.g. 0.1 GPa) to keep "
            "the cell compact%s.",
            len(expanded_runs),
            base_name,
            max_volume_ratio,
            ensemble,
            md_kwargs.get("pressure", 0.0),
            sum(expanded_per_run),
            ", or use ensemble 'nvt'" if ensemble != "nvt" else "",
            extra={
                "event": "md_volume_expanded",
                "data": {
                    "n_runs": len(expanded_runs),
                    "n_frames": sum(expanded_per_run),
                    "items": [item(i) for i in expanded_runs],
                },
            },
        )
    physical = filter_structures_by_min_bond_distance(recorded)
    by_run: dict[int, list[Atoms]] = {i: [] for i in completed}
    for frame in physical:
        by_run[frame.info["md_run"]].append(frame)
    valid_per_run = [len(by_run[i]) for i in completed]
    target = config.get("num_of_structures_to_generate") or sum(valid_per_run)
    shares = share_out(valid_per_run, target)
    structure_list: list[Atoms] = [
        frame
        for i, k in zip(completed, shares, strict=True)
        for frame in spread_frames(by_run[i], k)
    ]
    logger.info(
        "MD for %s: %d run(s) completed, %d frame(s) recorded, %d physical, "
        "%d candidate(s) picked.",
        base_name,
        len(completed),
        sum(frames_per_run),
        len(physical),
        len(structure_list),
        extra={
            "event": "md_summary",
            "data": {
                "runs": len(seeds),
                "completed": len(completed),
                "replaced": len(replaced) + len(not_started),
                "frames_per_run": frames_per_run,
                "valid_per_run": valid_per_run,
                "expanded_per_run": expanded_per_run,
                "max_volume_ratio": max_volume_ratio,
                "selected_per_run": shares,
                "candidates": len(structure_list),
            },
        },
    )

    if not structure_list:
        cause = (
            "every run expanded past max_volume_ratio before its first "
            "recorded frame; add a small positive "
            "structure_generation.md_kwargs.pressure (e.g. 0.1 GPa) or raise "
            "md_kwargs.max_volume_ratio"
            if not recorded
            else "no recorded frame passed the minimum bond-distance filter"
        )
        raise RuntimeError(
            f"MD for {base_name} produced no candidates: {cause}. Check the MD "
            f"logs in {md_dir}/md_output_*. Nothing was cached, so a restart "
            "will retry."
        )
    candidates_path.parent.mkdir(parents=True, exist_ok=True)
    write(candidates_path, structure_list, format="extxyz")
    return structure_list


def spread_frames(frames: list[Atoms], k: int) -> list[Atoms]:
    """*k* of a run's *frames* (in MD order), spread as far apart in MD step
    (``info["md_frame"]``) as possible: the first and last, and the rest
    nearest to evenly spaced steps between. All of them when k >= len."""
    if k <= 0:
        return []
    if k >= len(frames):
        return list(frames)
    steps = np.array(
        [float(f.info.get("md_frame", i)) for i, f in enumerate(frames)], dtype=float
    )
    chosen: set[int] = set()
    for target in np.linspace(steps[0], steps[-1], k):
        for j in np.argsort(np.abs(steps - target), kind="stable"):
            if int(j) not in chosen:
                chosen.add(int(j))
                break
    return [frames[j] for j in sorted(chosen)]


def share_out(available: list[int], total: int) -> list[int]:
    """How many candidates each run gives towards *total*: equal shares,
    capped at what a run has, with the remainder passed to runs that have
    more. Never more than a run's *available* frames."""
    shares = [0] * len(available)
    remaining = total
    open_runs = [i for i, n in enumerate(available) if n > 0]
    while remaining > 0 and open_runs:
        share = max(1, remaining // len(open_runs))
        still_open = []
        for i in open_runs:
            take = min(share, available[i] - shares[i], remaining)
            shares[i] += take
            remaining -= take
            if shares[i] < available[i]:
                still_open.append(i)
            if remaining == 0:
                break
        open_runs = still_open
    return shares


def _replacement_seeds(
    eligible: list[Atoms], used: list[Atoms], n: int, *, seed: int
) -> list[Atoms]:
    """*n* new MD seeds, preferring eligible structures not used yet (by
    geometry). If too few are unused, fills up by reusing structures; every
    replacement gets a fresh md_seed so repeats still diverge."""
    used_digests = {geometry_digest(a) for a in used}
    unused = [a for a in eligible if geometry_digest(a) not in used_digests]
    rng = np.random.default_rng(seed)
    if len(unused) >= n:
        picks = [unused[i] for i in rng.choice(len(unused), size=n, replace=False)]
    else:
        pool = unused or eligible
        picks = unused + [
            pool[i] for i in rng.choice(len(pool), size=n - len(unused), replace=True)
        ]
    next_md_seed = (
        max((int(a.info.get("md_seed", seed)) for a in used), default=seed) + 1
    )
    replacements = []
    for k, atoms in enumerate(picks):
        copy = atoms.copy()
        copy.info["md_seed"] = next_md_seed + k
        replacements.append(copy)
    return replacements


def report_section(stats: dict, **kwargs: Any) -> Any:
    """Loop-report section for this module (see analysis/report/sections.py)."""
    from alomancy.analysis.report.sections import md_section

    return md_section(stats, **kwargs)
