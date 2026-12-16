# ALomancy roadmap

Current release: **v1.5.0** (2026-12-14). What shipped, release by release, is in
[CHANGELOG.md](CHANGELOG.md); the one-line checklist is in [TODO.md](TODO.md).

Order of the work: the paper runs first, then reliable production runs, then plots and
setup for other groups, then the module refactor and DFT setup, then new scientific
scope. Within a release:

- **P1**: the release waits for it.
- **P2**: planned for the release; moves to the next one if it isn't ready.
- **P3**: if there is time.

## 1.6 — paper runs and production reliability

Goal: the ALomancy_paper runs produce correct results and figures, and long HPC runs
don't need babysitting.

### P1

- **Remote external property validation.** Implemented on branch 106, not committed yet.
  The validation runs as a remote job on structure_generation's profile, submitted
  when DFT starts. The loop never waits for it, and the report shows the latest
  finished results. Still to do: a real run with `running_for: every_loop`, checking
  the loop goes on into DFT while the job is queued.
- **Multihead MACE training plot.** The per-epoch training plot
  (`training_mae_al_loop_<n>.png`) is wrong for multihead MACE fits.
  - Cause: `_parse_training_jsonl` (`analysis/mlip_plots.py`) ignores the `head` field
    of MACE's `*_train.txt` eval records. With `multiheads_finetuning` there are two
    records per epoch (`pt_head`, `Default`), so one line zig-zags between the heads
    every epoch (it looks like bars). The y-limit is set by the small `pt_head`
    values, which cuts `Default` off the top.
  - Seen in ALomancy_paper all_c_omat loop 3 (the first OMAT-0 replay loop,
    2026-12-16). The visible rising curve was `pt_head` drifting from the foundation
    model (F 8 → 29 meV/Å), while `Default` fell from 284 to 163 meV/Å.
  - Fix:
    - plot `Default` (the trained head) as the training curve, and `pt_head` as its own
      panel or a dashed line (its drift is worth tracking);
    - check the other readers of `*_train.txt` for the same assumption: the best-model
      training curve in the report, and `_parse_used_epoch`;
    - test with a two-head `*_train.txt`.
- **AL picks hardcoded as `"high_sd"`.**
  - `selectable_configs` implicitly adds only `"high_sd"` (`utils/seed_selection.py`,
    `structure_generation/select_initial_structures.py`). So once `selectable_configs`
    is set, `random_selection` and `novelty_selection` picks (their
    `NEW_STRUCTURE_CONFIG_TYPE`) never re-enter the seed pool for MD or EZGA.
  - Fix: pass the workflow's `NEW_STRUCTURE_CONFIG_TYPE` instead.
  - `utils/recover_dft_labels.py` has the same problem: only `"high_sd"` structures are
    matched and recovered.
  - Correct the docs: "Structures picked in earlier loops are always eligible" in the
    Seeds section of `docs/ezga.md`, and the `seed_selection.py` docstring.
  - Add a test with a random and a novelty workflow.
- **viper_omat/ezga_committee loop 0 (ALomancy_paper).** It took its EZGA candidates
  from 406 of its 484 offspring (stale WAL, #99). Decide whether to redo the loop for
  the paper.

### P2

- **DFT failure triage.** yun_an logged 711 QE `srun` failures, and DFT yield swung
  between 1 and 38 of 50 structures per loop. The report already counts submitted and
  labelled structures, and shows the steps and wall-time histograms.
  - Classify each failure: srun, SCF not converged, walltime, missing forces.
  - Retry the retryable ones once.
  - Report the yield per loop, broken down by class.
- **Retry committee prediction jobs.** `predict` raises as soon as one prediction job
  fails. Retry it once, with a minimum, as training already does.
- **Read-only database opens for the remaining readers.** A read-write open of a live
  run's database makes sage_lib swap in empty files. `start_from.database` already
  opens read-only (1.2); `alomancy results --replot` (`cli/replot.py`) and the
  prediction-key migration (`database/migrate_mace_prediction_keys.py`) still open
  read-write. A read-only open of a held database fails with a lock error, so readers
  must catch it.
- **Guard ExPyRe internals.** We patch ExPyRe internals (`remote_submission/executor.py`)
  but accept any `expyre-wfl>=0.1.0`. Pin a tested range, and test that the patched
  attributes still exist.

### P3

- **Isolated-atom cell.** The atom now sits in a cube of at least 15 Å (1.3). MACE's
  guidance asks for a large asymmetric box, so the atom can break spherical symmetry.
  Check whether `IsolatedAtom` (`initialize/singles_dimers_trimers.py`) should be
  asymmetric, and whether smearing keeps the QE/VASP atom spherical.

## 1.7 — plots and HPC setup for other groups

Goal: one plotting structure, and an HPC setup that other groups can get working
without help.

### P1

- **Plotting overhaul.** Plotting is wired in several places today.
  - One dispatcher, shared by `general.plots`, the report and `alomancy results --replot`.
  - Run-level plots (timings) kept separate from module plots; each plug-in owns its
    plots.
  - `plot_loop` moved from `CommitteeUncertaintyWorkflow` to the base class, so random
    and novelty runs get training plots too.
- **`alomancy add-hpc` can set up a GPU profile whose torch can't see the GPU.**
  - Seen on Viper GPU (AMD MI300A APUs, `--constraint=apu`): every MACE fit failed with
    "AssertionError: No CUDA device available!" about 1 s after starting, after hours in
    the queue (viper_omat/ezga_committee loop 0, 2026-11-13).
  - The wizard's Slurm header and modules (`rocm/7.0`) were correct. But the remote
    venv `~/.venvs/alomancy` had the CUDA wheel `torch 2.12.0+cu130`
    (`torch.version.hip` is None), so `torch.cuda.is_available()` is False on AMD. A
    plain `pip install alomancy`, which the wizard runs, pulls that CUDA wheel from
    PyPI through `mace-torch`.
  - Fix in the wizard:
    - for a GPU system, ask the GPU vendor (NVIDIA or AMD), and install torch from the
      matching index before alomancy (e.g. `https://download.pytorch.org/whl/rocm6.4`
      for AMD);
    - then submit a short test job on the profile's GPU partition, with the profile's
      header, modules and venv. It checks `torch.cuda.is_available()` and the build
      (`torch.version.hip` or `torch.version.cuda`);
    - refuse to save the profile until the test passes.
  - Document ROCm installs for AMD HPCs in `docs/examples.md`.
  - Workaround until then: reinstall torch in the remote venv from the ROCm index by
    hand. A working venv, `~/.venvs/acs`, has `torch 2.9.1+rocm6.4`.

### P2

- **`add-hpc`: choose the software per profile.** 1.5 added the backend question and
  the profile's `extras`. Still to do:
  - offer torch-sim and LAMMPS in the same flow;
  - install with `uv pip` when the venv has no pip (`uv sync` venvs don't have one);
  - fold in the LAMMPS setup, which is now its own `alomancy setup-lammps`
    (`cli/setup_lammps.py`) that `add-hpc` only offers at its end.
- **LAMMPS setup gaps,** found setting up LAMMPS on fhi-raccoon (2026-12-14):
  - **The probe doesn't reproduce the job environment.** It runs the profile's
    `pre_cmds` and `lammps.pre_cmds`, but not the ExPyRe system's own commands, which
    jobs run first. On raccoon those load `cuda/12.6`, and a plain
    `module load cuda/13.1` is then ignored, so `lammps.pre_cmds` needs
    `module unload cuda` first. The probe passed without it. Fix: run the system's
    commands first.
  - **CUDA versions.** Record torch's CUDA version and LAMMPS's in the probe, and fail
    it on a major-version mismatch (two `libcudart` majors in one process). torch 2.14
    is `cu130`, so LAMMPS was built with `cuda/13.1` + `gcc/14`.
  - **`upgrade-hpc` knows nothing about LAMMPS.** It can install a torch on another CUDA
    version, and the pre-run recheck (no GPU) wouldn't notice. It should rerun the probe
    for profiles with a `lammps` block and save the result. It also calls
    `python -m pip`, which a uv venv doesn't have.
  - **The build script should print the run-time module commands** that
    `setup-lammps` needs (it knows what it loaded).
    - `liblammps.so` doesn't carry the CUDA or GCC 14 library paths: its RUNPATH has
      only Python's and the system GCC 13's. Building with the system compiler would
      remove the need for the run-time `gcc` module.
    - Decided against baking the CUDA path into the library: `LD_LIBRARY_PATH` still
      wins for `libstdc++`, and it hides a dependency on the cluster's software tree.
  - **Login-node lessons,** already handled in the build script:
    - nvcc's temporary files filled raccoon's 24 GB root `/tmp` (now `TMPDIR` in the
      build directory);
    - pip downloads there failed at 170 MB for the same reason (use `uv sync`);
    - a uv venv needs `ensurepip` before `install-python`.
- **HPC/local version mismatch.** The start-up check compares the local install with
  PyPI only. Also compare the HPC install with the local one:
  - warn on a minor mismatch, raise on a major one;
  - log a coded event, so the report suggests `alomancy upgrade-hpc` (e.g. "raven is on
    1.0.1, the submitter is on 1.0.2").

## 1.8 — module refactor, DFT setup, development infrastructure

Goal: a cleaner plugin architecture, and checks that catch problems before a release.

### P1

- **Module refactor.** Abstract base classes for generators and evaluators, like
  `ALomancyTrainer`, under one shared superclass for all base modules (trainer,
  generator, evaluator, initialiser). The registry keeps accepting the old
  function-style entries as shims until 2.0. The pseudopotential repository and the
  VASP check below are built on the new evaluator class.

### P2

- **Central pseudopotential repository** (design below).
- **VASP convergence check.** Detect a hit NELM limit from OSZICAR or OUTCAR.
- **CI gates.** mypy and the docs build both run with `continue-on-error` today, and the
  test suite ignores every `UserWarning` and `DeprecationWarning` (`pyproject.toml`
  `filterwarnings`). Clear the mypy backlog, make both gate CI, and stop filtering
  warnings, so upcoming torch and e3nn deprecations show.

### P3

- **GPU test tier.** CI and the local tiers run CPU-only, so GPU paths are tested only by
  hand (the LAMMPS ML-IAP engine on a raccoon A100, 2026-12-14: MACE and SevenNet,
  KOKKOS, CuPy).
  - Mark GPU tests with the existing `requires_gpu` marker (declared in
    `pyproject.toml`, used by no test yet) and the `skip_if_no_gpu` fixture
    (`tests/conftest.py`).
  - Cover the LAMMPS engine on KOKKOS/CUDA, MACE and SevenNet training and prediction
    on `cuda`, and torch-sim MD.
  - Add a `pytest -m requires_gpu` command and a Slurm script for a GPU partition (one
    per backend env), submitted by hand, or a self-hosted GPU runner in CI.
  - A run records the GPU, CUDA and torch versions.
- **Deprecation schedule.** List every remaining legacy shim in `docs/deprecations.md`,
  with removal planned for 2.0.

### Pseudopotential repository: design

- One repository per HPC, set up by `alomancy add-hpc`, which downloads SSSP by default.
  The HPC profile records its path.
- Files are named by lowercase element, e.g. `c_<SSSP file name>`.
- The run config picks a set and can override single elements:
  ```yaml
  pseudopotentials:
    set: sssp_efficiency
    overrides:
      c: c_custom.upf
  ```
- A pre-run check confirms every element is covered and its file exists, instead of a
  `KeyError` on the node.
- VASP: by default the user's own licensed POTCARs, as today. A user who points at
  alternatives gets the central directory, with the same naming.

## 1.9 — scientific scope

### P1

- **Force-bias workflow (#22).** Rewritten as an `ActiveLearningWorkflow` subclass; the
  old branch predates 1.0.

### P2

- **Surface construction.** Different terminations, target symmetry vs preserved
  stoichiometry, cuts.

### P3

- **Element-swap initialization.** Take known crystals and swap elements.

## 2.0 — breaking changes and long-term

- **P1. Remove legacy shims.** The legacy ExPyRe config path, `max_concurrent_jobs`, old
  QE/VASP kwargs names, `is_high_force`, and function-style generator/evaluator
  registration.
- **P2. More external validation properties.** PDF and XRD, added to the external
  property validation framework (EOS and elastic constants shipped in 1.5).
- **P3. torch-sim for MLIP training.** Running models through torch-sim shipped in 1.5.

## Ideas (no milestone)

- **Furthest-point sampling (#43)**, as a variant of novelty selection.
- **`alomancy init` and the HPC wizard (#48)** will probably move to an external tool.
