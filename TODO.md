# TODO

Checklist by release, highest priority first. The reasons, details and design notes are
in [ROADMAP.md](ROADMAP.md); what has shipped is in [CHANGELOG.md](CHANGELOG.md).

- **P1**: the release waits for it.
- **P2**: planned for the release; moves to the next one if it isn't ready.
- **P3**: if there is time.

Current release: v1.5.0. Add or update items with `/al-todo`.

## 1.6 — paper runs and production reliability
- [ ] P1 Remote external property validation (branch 106): commit, then check a real run with `running_for: every_loop`
- [ ] P1 Multihead MACE training plot: plot the `Default` head, `pt_head` separately; check the other `*_train.txt` readers
- [ ] P1 AL picks hardcoded as `"high_sd"` in seed selection and `recover_dft_labels`: use the workflow's `NEW_STRUCTURE_CONFIG_TYPE`; fix the docs
- [ ] P1 Decide whether to redo viper_omat/ezga_committee loop 0 for the paper (stale WAL, #99)
- [ ] P1 Documentation rework: adapt `DOC_STYLE_GUIDE.md`, Diátaxis folders (split `docs/examples.md`), furo, nitpicky build gating CI; README a short front door with a prominent docs link
- [ ] P2 DFT failure triage: classify (srun, SCF, walltime, missing forces), retry the retryable once, yield per loop by class in the report
- [ ] P2 Retry a failed committee prediction job once, with a minimum
- [ ] P2 Read-only database opens for `alomancy results --replot` and the prediction-key migration
- [ ] P2 Pin a tested `expyre-wfl` range; test that the patched ExPyRe attributes exist
- [ ] P3 Isolated-atom cell: asymmetric box (MACE guidance); does smearing keep the atom spherical?

## 1.7 — plots and HPC setup for other groups
- [ ] P1 Plotting overhaul: one dispatcher for `general.plots`, the report and `--replot`; run-level vs module plots; `plot_loop` in the base class
- [ ] P1 `add-hpc` GPU profiles: ask the GPU vendor, install the matching torch (ROCm for AMD), run a GPU test job before saving; document ROCm installs
- [ ] P2 `add-hpc`: torch-sim and LAMMPS in the same flow, `uv pip` for venvs without pip, fold in `setup-lammps`
- [ ] P2 LAMMPS setup gaps: probe runs the ExPyRe system's commands, CUDA-version check, `upgrade-hpc` reruns the probe and works in uv venvs, build script prints the run-time modules
- [ ] P2 HPC/local version mismatch: warn on minor, raise on major, coded event suggesting `alomancy upgrade-hpc`

## 1.8 — module refactor, DFT setup, development infrastructure
- [ ] P1 Base classes for generators and evaluators under one superclass for all modules (function-style entries kept as shims)
- [ ] P2 Central pseudopotential repository (SSSP default, lowercase-element names, named set + per-element overrides)
- [ ] P2 VASP convergence check (NELM hit, from OSZICAR/OUTCAR)
- [ ] P2 mypy gates CI; stop filtering all warnings in tests (docs build gate: 1.6 docs rework)
- [ ] P3 GPU test tier (`requires_gpu` marker, Slurm script or self-hosted runner)
- [ ] P3 `docs/deprecations.md`: every remaining shim, with removal in 2.0

## 1.9 — scientific scope
- [ ] P1 Force-bias workflow (#22)
- [ ] P2 Surface construction: terminations, target symmetry vs preserved stoichiometry, cuts
- [ ] P2 Initialization structures from any OPTIMADE database (`optimade_kwargs`, one config_type per database, metadata joined per provider); MP moved onto OPTIMADE, `mp_kwargs` deprecated
- [ ] P2 `results/reference.bib` written once at run start: methods (level of theory), trainers/foundation models/software, training data sources (`start_from` `citation` key), validation references
- [ ] P3 Element-swap initialization

## 2.0
- [ ] P1 Remove legacy shims
- [ ] P2 PDF and XRD in external property validation
- [ ] P3 torch-sim for MLIP training

## Ideas
- Furthest-point sampling (#43) as a novelty-selection variant
- `alomancy init` / HPC wizard (#48), probably an external tool
