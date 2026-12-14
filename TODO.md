# TODO

Checklist by milestone; the reasons and design notes are in [ROADMAP.md](ROADMAP.md).

## 1.0.3 — patch
- [x] Timings plot: only DFT plus queue time visible (queue window, uncapped queue bar, missing generation start)
- [x] Bond-distribution title overlaps the subplot titles
- [x] Don't include the executable in `alomancy list-hpc`
- [x] Coverage badge (#24): codecov `files:`, fail visibly
- [x] Remove dead code (unused `RemoteInfo` fields, old `dft/__init__` registry, dead submitters)
- [x] README links go to the Read the Docs documentation, not the repo files
- [x] Outdated examples: `name:` keys (now warned about), MACE-only predictions section generalised, docs config blocks tested
- [x] Split CLAUDE.md into `docs/architecture/` per subsystem (replaces `remote_submission_architecture.md`), with a drift test
- [x] A `name:` key in a config section warns that it is ignored
- [x] Restore a database that sage_lib replaced under a live run on the next write (`database_recovered`)
- [x] Redundancy removal: deduplicate-lib >= 0.1.3 (keep one per group), finer sweep with a minimum plateau width and a flagged-fraction cap, `general.redundancy_kwargs`, training-set-only pool, filters and curation before redundancy
- [x] Replace redundant committee picks before DFT; an empty or short selection still writes `high_sd_structures.xyz` and logs `fewer_candidates`
- [x] `GlobalDatabase.clear_duplicate_flags`
- [x] `exempt_config_types` for `train_filter` / `test_filter`
- [x] Best-model relative (percentage) error plot in the report
- [x] `start_from`: any number of databases and xyz files, each key a path or a list, combined
- [x] Redundancy removal: a repeated pass changes nothing (flagged structures stay in the pool, flags rewritten each pass); the pre-DFT check reuses the loop's tolerance
- [x] 1.0.3 review fixes: empty-selection restart crash, novelty selection near database rows, relative energy error without formation energies, recovered WAL naming, `selection_redundant_shortfall` event, finite `tolerance`, committee selection cut, executable in the startup HPC table, guarded `clear()`/migration, per-test marks

## 1.1 — production reliability and paper plots
- [ ] DFT failure triage: classify, retry the retryable, report DFT yield per loop
- [ ] Retry failed committee prediction jobs once, with a minimum
- [x] Prediction jobs ending with "remote status done but no _succeeded or _error" (committee_mace_qe, loop 3): find the cause. `sacct`: Slurm 70468–70470 were `CANCELLED by 25303` while pending (2026-10-12 13:42, never started); ExPyRe's Slurm `status()` reports any job missing from `squeue` as `done`, hence the message. The duplicates seen around restarts had a real cause, fixed: a restart submitted structures read back from disk (MD seeds) or a new DFT batch, so ExPyRe couldn't reconnect (`docs/architecture/remote_submission.md`, "Reconnecting after a restart")
- [ ] Read-only database opens for readers (`alomancy results --replot`, `start_from.database` source, migration): a read-write open of a live run's DB makes sage_lib swap in empty files; an import from a live run records "0 imported" for good. A read-only open of a held DB fails with a lock error, so readers must catch it
- [ ] Redundancy plateau rule: on a pool without duplicates it still flags a few distinct structures (lowest non-all-kept plateau), and on a highly redundant pool the cap vetoes the plateau instead of picking a more persistent one
- [ ] Redundancy descriptor: `char_vec_128` has no usable plateau on amorphous data (the cap hits); try a per-atom-normalised RDF or SOAP
- [ ] Upstream sage_lib: don't treat an HDF5 lock error as corruption (it renames the live files)
- [ ] Pin a tested `expyre-wfl` range; test the patched expyre attributes exist
- [ ] Upstream expyre: optionally sync with `--delete` once a job is `done`, so files a job removed don't survive in the local copy (#99; ALomancy works around it per output type, see `docs/architecture/remote_submission.md`)
- [ ] viper_omat/ezga_committee loop 0 (ALomancy_paper) took its EZGA candidates from 406 of 484 offspring (stale WAL, #99): decide whether to redo the loop for the paper
- [x] Spin-polarised isolated atoms for E0s: `high_accuracy_evaluation.spin_polarisation` (`essential` default: isolated atoms, dimers, trimers), every evaluator. viper_omat loop 1 had started at 1087 meV/atom with `nspin: 1` atoms
- [ ] Isolated-atom cell: MACE's guidance asks for a large asymmetric box so the atom can break spherical symmetry; check `IsolatedAtom`'s cell (`initialize/singles_dimers_trimers.py`) and whether smearing keeps the QE/VASP atom spherical
- [ ] HPC setup wizard (`alomancy add-hpc`, `cli/add_hpc.py`) can set up a GPU profile whose torch cannot see the GPU. Seen on Viper GPU (AMD MI300A APUs, `--constraint=apu`): all MACE fits failed with "AssertionError: No CUDA device available!" about 1 s after starting, after hours in the queue (viper_omat/ezga_committee, loop 0, 2026-11-13). The wizard's SLURM header and modules (`rocm/7.0`) were correct, but the remote venv `~/.venvs/alomancy` had the CUDA wheel `torch 2.12.0+cu130` (`torch.version.hip` is None), so `torch.cuda.is_available()` is False on AMD. A plain `pip install alomancy` (what `run_remote_install` does) pulls that CUDA wheel from PyPI via `mace-torch`. Fix in the wizard: for a GPU system, ask the GPU vendor (NVIDIA/AMD); install torch from the matching index (e.g. `https://download.pytorch.org/whl/rocm6.4` for AMD) before alomancy; then submit a short test job on the profile's GPU partition with the profile's header, modules and venv that checks `torch.cuda.is_available()` and the build (`torch.version.hip` / `torch.version.cuda`), and refuse to save the profile until it passes. Also document ROCm installs for AMD HPCs in `docs/examples.md`. Workaround until then: reinstall torch in the remote venv from the ROCm index by hand (a working venv, `~/.venvs/acs`, has `torch 2.9.1+rocm6.4`)
- [ ] HPC setup wizard: choose the software per profile. `add-hpc` asks which software to set up on the profile (MACE or SevenNet, one per venv since their e3nn versions conflict; torch-sim; LAMMPS), installs the matching extras into the venv (with `uv pip` when the venv has no pip, as `uv sync` venvs don't), writes the profile's `extras`, and folds in the LAMMPS setup, now its own `alomancy setup-lammps` (`cli/setup_lammps.py`) that `add-hpc` only offers at its end. Gaps found setting up LAMMPS on fhi-raccoon (2026-12-14), to fix with it:
  - The LAMMPS probe doesn't reproduce the job environment: it runs the profile's `pre_cmds` and `lammps.pre_cmds` but not the ExPyRe system's own commands, which jobs run first. On raccoon those load `cuda/12.6`, and a plain `module load cuda/13.1` is then ignored, so `lammps.pre_cmds` needs `module unload cuda` first; the probe passed without it. Run the system's commands first.
  - Record torch's CUDA version and LAMMPS's in the probe, and fail it on a major-version mismatch (two `libcudart` majors in one process). torch 2.14 is `cu130`, so LAMMPS was built with `cuda/13.1` + `gcc/14`.
  - `upgrade-hpc` knows nothing about LAMMPS: it can install a torch on another CUDA version, and the pre-run recheck (no GPU) wouldn't notice. Rerun the probe for profiles with a `lammps` block and save it. It also calls `python -m pip`, which a uv venv doesn't have.
  - The build script should print the run-time module commands `setup-lammps` needs (it knows what it loaded). `liblammps.so` doesn't carry the CUDA or GCC 14 library paths (RUNPATH has only Python's and the system GCC 13's); building with the system compiler would drop the run-time `gcc` module. Decided against baking the CUDA path into the library: `LD_LIBRARY_PATH` still wins for `libstdc++`, and it hides a dependency on the cluster's software tree.
  - Login-node lessons, already in the build script: nvcc's temporary files filled raccoon's 24 GB root `/tmp` (now `TMPDIR` in the build directory), pip downloads there failed at 170 MB for the same reason (use `uv sync`), and a uv venv needs `ensurepip` before `install-python`.
- [ ] Plotting overhaul: each plot at the right level (run-level like timings at the top, plug-in plots with their plug-in); `plots: true` calls every relevant module's plotting; `plot_loop` in the base class
- [ ] Plot the distribution of committee uncertainty
- [ ] Add stresses to the parity plots when present
- [ ] AL-pick config_type hardcoded as "high_sd": `selectable_configs` implicitly adds only `"high_sd"` (`utils/seed_selection.py:45`, `structure_generation/select_initial_structures.py:51`), so `random_selection` / `novelty_selection` picks (their `NEW_STRUCTURE_CONFIG_TYPE`) never re-enter the seed pool for MD/EZGA once `selectable_configs` is set. Pass the workflow's `NEW_STRUCTURE_CONFIG_TYPE` (from `active_learning_workflow.py` ~3051) instead, or add every selector label. Same fix in `utils/recover_dft_labels.py` (lines 57-64, 124: only `"high_sd"` structures are matched/recovered). Correct the docs ("Structures picked in earlier loops are always eligible", `docs/ezga.md` Seeds section; `seed_selection.py` docstring) and add a test with a random/novelty workflow

## 1.2 — module refactor, users, dependencies, DFT setup
- [ ] Render the report's added-structures GIF (`analysis/report/structures_gif.py`) with sage_lib's renderer once it can run headless (offscreen/EGL, a scriptable export): it now needs a GLFW window and its GIF export is driven from its UI, so the report uses ASE's matplotlib renderer
- [ ] Extend the MLIP abstract-class structure to structure generation and high-accuracy evaluation; one superclass for all base modules (old functions kept as shims)
- [ ] Optional imports per module (mace core; sevennet, ezga extras)
- [ ] HPC/local version mismatch: warn on minor, raise on major, record in the report (e.g. "raven is on 1.0.1, the submitter is on 1.0.2; consider running `alomancy upgrade-hpc`")
- [ ] Catch ExPyRe/wfl output and replace it with a structure status line
- [ ] Sort out the pseudopotential setup: central repository (SSSP default, lowercase-element names, named set + per-element overrides)
- [ ] Manual check that VASP converged
- [ ] Example configs for VASP, NPT MD (EZGA done in 1.0.4: `docs/ezga.md`)
- [ ] Installation docs: dependency stack and pins
- [ ] `docs/deprecations.md`: legacy shims with removal planned for 2.0
- [ ] mypy and docs build gate CI; stop filtering all warnings in tests
- [ ] GPU test tier. CI and the local tiers run CPU-only, so GPU paths are only tested by hand (the LAMMPS ML-IAP engine on a raccoon A100, 2026-12-14: MACE and SevenNet, KOKKOS, CuPy). Mark GPU tests with the existing `requires_gpu` marker (declared in `pyproject.toml`, used by no test yet) and the `skip_if_no_gpu` fixture (`tests/conftest.py`): the LAMMPS engine on KOKKOS/CUDA, MACE/SevenNet training and prediction on `cuda`, torch-sim MD. Add a `pytest -m requires_gpu` command and a Slurm script for a GPU partition (one per backend env), submitted by hand, or a self-hosted GPU runner in CI; a run records the GPU, CUDA and torch versions

## 1.3 — scientific scope
- [ ] FHI-aims interface (or a better generic ASE interface)
- [ ] Surface construction: different terminations, target symmetry vs preserved stoichiometry, cuts
- [ ] Element-swap initialization: take known crystals and swap elements
- [ ] Force-bias workflow (#22)

## 2.0
- [ ] External validation beyond energy and forces (PDF, XRD), outside the loop
- [ ] torch-sim integration for MLIP training/running
- [ ] Remove legacy shims

## Ideas
- Furthest-point sampling (#43) as a novelty-selection variant
- `alomancy init` / HPC wizard (#48), probably an external tool

## Done
- [x] Isolated per-run `.expyre`, e3nn/sevenn pins, optional `initialization` (#82, 1.0.2)
- [x] Combined timings plot: integer x ticks, thinned; old timing plots removed
- [x] MAE-vs-loop plot: best model per loop, outside the loop folders
- [x] Gold star on the lowest-MAE energy and force parity subplots
- [x] Test parity plots restored (1.0)
- [x] MD trajectories saved
- [x] Redundancy descriptors cached in the database
- [x] `results/best_model/` holds the latest loop's best model
- [x] `alomancy list-hpc`
- [x] `general.start_from`: train/test xyz, single xyz, former database, cold start
- [x] Abstract `ActiveLearningWorkflow` parent; children only define `run()`
- [x] Per-loop report with stats, plots, warnings and suggestions (1.0)
- [x] Config picks the workflow; `ALomancy(config)` entry point (1.0)
- [x] pandas replaced by polars (1.0)
- [x] SevenNet interface (1.0)
- [x] Novelty-based selection (1.0)
