# High-accuracy evaluation (reference labels)

`src/alomancy/high_accuracy_evaluation/`: the orchestrator (`high_accuracy_calc_interface.py`), the QE/VASP/FHI-aims backends (`dft/run_qe.py`, `dft/run_vasp.py`, `dft/run_aims.py`) and the ORCA backend (`orca/run_orca.py`), all registered under `dft_evaluator`, the level-of-theory record (`level_of_theory.py`), plus the shared remote workers in `utils/dft_utils.py`.

The category is still called `dft_evaluator` and the per-structure keys still say `dft_*` (`dft_input_digest`, `dft_wall_time_s`, `dft_converged`): restart files depend on those names. ORCA's wavefunction methods (MP2, coupled cluster) aren't DFT; read "DFT" in these names as "reference evaluator".

## Orchestrator: `high_accuracy_calc_interface.high_accuracy_evaluation`

Calculator-agnostic; resolves the backend's `sp`/`go` workers through `registry.resolve("dft_evaluator", evaluator)`. Before submission:
1. `filter_structures_by_min_bond_distance` drops anything with a pair closer than 0.5 Å (also covers initialization, which has no upstream filter);
2. `filter_blown_up_structures` drops periodic cells whose volume is above `high_accuracy_evaluation.max_vdw_volume_ratio` (default 10, null = off; `resolve_max_vdw_volume_ratio`, validated at construction) × the summed van der Waals sphere volumes of their atoms (`vdw_volume_ratio`; 1.5 × the covalent radius where ASE has no vdW radius), or non-finite. Non-periodic structures, `GAS_PHASE_CONFIG_TYPES` (IsolatedAtom, init_dimer, init_trimer: vacuum boxes by design, returned periodic by DFT) and the config types listed in `high_accuracy_evaluation.vdw_exempt_config_types` (`resolve_vdw_exempt_config_types`, for structures tagged as meant to have vacuum, e.g. molecules in a box) are exempt; the exemption is by config type, not geometry, since a geometric test would also pass the blown-up cells. Warning `blown_up_excluded`, suggesting a small positive MD pressure, a higher ratio for genuine low-density crystals, or exempting the config type. Both filters run **before** the restart check, which matches by digest (below), so a structure they exclude never shifts what counts as done. The ratio limits here and in MD (`md_kwargs.max_volume_ratio`) share `resolve_ratio` (a finite number above 1, or null). Why: in yun_an loop 45 such cells ran QE out of memory, timed it out or broke its symmetry analysis (`nsym == 0`); healthy cells sit near 1, molecular crystals (P4, Li2S8) up to about 10, the failed ones at 30 and far above;
3. `check_periodicity` raises `ValueError` before anything is submitted when the evaluator can't take the structures' periodicity (registry entry points `supports_periodic` / `supports_non_periodic`: ORCA has no periodic boundary conditions, so any `pbc` True raises), with counts per `config_type` and a pointer to the cluster initialisation blocks;
4. `filter_structures_by_atom_count` (`utils/clean_structures.py`) drops structures above the evaluator's size cap (entry point `max_num_of_atoms(config)`: ORCA returns `orca_kwargs.max_num_of_atoms_correlated`, default 20, for correlated and multireference methods only; QE/VASP return None), warning `too_many_atoms_for_method`. Like the other filters it runs before the restart check. `generate_candidates` applies the same cap to the candidates before selection, so no DFT slot goes to a structure the cap would drop;
5. `wrap_structures_into_cell` (`utils/clean_structures.py`) wraps the survivors into their cell (MD drifts atoms out; QE/VASP expect positions in the reference cell). `Atoms.wrap()` is called unconditionally: it mutates in place, keeps `info`/`arrays`/the calculator, and is a no-op on non-periodic axes.

**GO and SP share one batch**: one `ase_remote_submitter` call per batch; new structures go to batch dir `batch_N` (`N` = number of existing `batch_*` dirs). A restart puts each structure still to label back in its old `(batch, slot)` from the batches' `submitted.json` manifests, if that slot's output folder doesn't exist yet, so ExPyRe reconnects to the job still queued instead of submitting it twice; one submission can mix such slots with a new batch (`_batch_and_slots`; `remote_submission.md`, "Reconnecting after a restart"). `per_structure_function` picks `run_go` or `run_sp` from each structure's `needs_relaxation`; job names carry a `go_`/`sp_` prefix. If any structure needs relaxation, the shared walltime comes from `max_go_time` instead of `max_time` (an SP job finishing early under a long walltime is harmless; a GO job under an SP walltime is not).

**Small single points can be bundled** (`high_accuracy_evaluation.bundle_small_structures`, off by default; `bundles.py`). `plan_bundles` groups the pending single points (no relaxation, or `allow_relaxation` false) of at most `max_atoms` (default 3) atoms, in order, up to `max_per_job` (default 20) per job; a lone leftover stays a single job. Each bundle is one job running the module-level `run_sp_bundle`, which calls the evaluator's `run_sp_*` on each structure in turn, each with the whole node as before (no srun or memory changes). Why: initialisation's isolated atoms, dimers and trimers (n + 10·n(n+1)/2 + 5·C(n+2,3): 204 for 4 elements) each took a whole-node job, about ten queue rounds behind a concurrency cap of 20. Why sequential rather than several codes side by side on one node: `_build_srun_command` assumes one step owns the node (`--mem=0`), and in QE/VASP an isolated atom's cost and memory follow its ≥ 15 Å box, not its atom count.
- Every structure keeps its own `ase_output_<slot>` (its index when its batch was first submitted), registered as its job's `output_files` (`common_output_pattern` is off when a batch has bundles or reused slots, since job positions no longer match output slots). Digest restart and `_salvage_partial_output` therefore work per structure: a bundle killed by its walltime keeps the structures it finished, and only the rest are submitted again.
- A structure that raises inside a bundle writes its traceback to `ase_output_<i>/bundle_error.txt` and the bundle goes on; the job fails only when every structure in it failed.
- Walltime: the section's `max_time`, not scaled by the bundle's size (set `max_time` to cover a whole bundle; a bundle cut off at its walltime keeps what it finished, and the rest are resubmitted). It is passed as the job's own `resources` (`RemoteJobExecutor.submit_job(resources=...)`, `remote_submission.md`), so bundles never take `max_go_time`, and they no longer count toward the "any GO in the batch" walltime rule.
- A bundle job carries each structure's own report item (`structure_<job_id>`) as `items`, so the loop report resolves per-structure warnings as for single jobs.
- `run_sp_bundle` is remote code: changing it needs `alomancy upgrade-hpc`.

**A restart matches results to structures by digest, not position.** Before submission each structure gets `atoms.info["dft_input_digest"]` (`dft_input_digest`: sha256 of the numbers, `pbc`, and the positions and cell formatted `%.8f`, as extxyz writes them, so the digest of a structure held in memory equals that of the same structure read back from file; `dataset_curation.geometry_digest` rounds floats and changes for most structures after one round trip). The workers keep `atoms.info`, so every `<name>.xyz` names its input. `_still_to_evaluate` submits only the structures with no result: jobs finish in any order, and the old rule (`structures[len(found):]`) resubmitted finished structures and skipped unfinished ones whenever a middle job was still running when the run stopped. Results matching no current structure (filter or DFT settings edited between restarts, which isn't supported) are kept, with warning `dft_inputs_changed`. Results without a digest (written before this) fall back to the positional rule.

Results are collected from `results/<base>/high_accuracy_evaluation/batch_*/`. The section name is fixed to `high_accuracy_evaluation`, so the submit path and the collection glob always agree (a user-set name that differed used to make the glob find nothing and mark the phase done with zero structures).

**Every result carries its level of theory** (`stamp_level_of_theory`, §"Level of theory" below): the results, the consolidated `high_accuracy_eval_results.xyz` and the GO starting frames. Stamped on the driver side, so changing it needs no remote reinstall.

**Failures are classified, and transient ones retried once** (`_triage_and_retry`, `failures.py`). `ase_remote_submitter` returns each failed job's output directories with the executor's `failure_signature` (a bundle's job lists all of its directories; a structure that failed inside a bundle whose job succeeded has only its `bundle_error.txt`). `classify_dft_failure(failure, output_dir)` reads that text and the tails of the text outputs salvaged into `ase_output_<slot>/` (`*.err`, `*.out`, `*.pwo`, `*.log`, `*.txt`, `OUTCAR`) and returns, first match wins: `walltime` (Slurm "DUE TO TIME LIMIT", QE "Maximum CPU time exceeded"), `srun` ("srun: error", "Unable to create step", ...), `scf_not_converged` (our `refresh_dft_labels` message, QE "convergence NOT achieved", ORCA "SCF NOT CONVERGED", FHI-aims "SCF cycle not converged"), `missing_forces`, `died` (an `ExPyReJobDiedError` matching nothing else) or `other`. The exception type alone can't do it: QE, FHI-aims and ORCA report an srun failure and an SCF abort alike as `CalledProcessError`. A new evaluator adds its own wording to `_PATTERNS`. Only `RETRYABLE` (`srun`, `died`) are submitted again, once, in the same call and before the phase is marked done: the others would fail again with the same input. The retried structures' failed slots are created first (`mkdir`), so `_batch_and_slots` puts them in a new batch: a new job, never ExPyRe reattaching to the failed one. Every structure that failed is written to `high_accuracy_evaluation/failures.json` (class, failure text, output dir, retried, recovered), with events `dft_retry` (`by_class`, `items`) and `dft_failures` (`submitted`, `failed`, `by_class`, `retried`, `recovered`, `items`; logged at INFO when nothing is left failed). The report's DFT section, trends table and the `dft_scf_failures` / `dft_walltime_failures` / `dft_srun_failures` suggestions read the latest `dft_failures`. All of it runs locally: no remote reinstall. Why: yun_an logged 711 QE srun failures and a DFT yield between 1 and 38 of 50 per loop, with no way to tell node trouble from SCF trouble.

**It never marks itself done with zero results after submitting jobs**: if structures were submitted and no results exist at all (this batch or earlier), it raises `RuntimeError` instead of writing `high_accuracy_eval.done` and an empty `high_accuracy_eval_results.xyz`; a partial failure completes normally.

## Workers (`utils/dft_utils.py`, run remotely)

- `_run_go` reads `fmax` (`job_dict.get("fmax", 0.05)`; AL loops inject `force_ceiling`, see `core_workflow.md`) and `max_num_of_relax_steps` (default 200) for its BFGS budget. Not converging within the budget isn't a failure: it warns and keeps the best structure found with `atoms.info["geometry_converged"] = False`; `train_filter.max_force` is the backstop.
- **`_run_go` keeps the starting frame.** Step 0 of the BFGS is a full DFT calculation of the unrelaxed geometry. `_run_go` computes it before `opt.run` (BFGS reuses the cached result, so it costs nothing) and `_snapshot` copies it from `calc.results` only: asking the live calculator for a property it didn't compute (QE stress with `tstress: false`) would rerun pw.x. If the GO moved the structure (`opt.nsteps > 0`), it is written to `<out_dir>/<name>_initial.xyz` with `geometry_step = 0` and `geometry_initial = True`, and without the run statistics below (so the report doesn't count it twice); the final frame gets `geometry_step = opt.nsteps`. The orchestrator collects these files into `results/<base>/high_accuracy_eval_initial_frames.xyz` (`_collect_initial_frames`, read back by `read_initial_frames`); results from before this change have none. `add_to_dataset` adds them to the split of their final frame (matched by `job_id`), initialization adds them with its structures, and the train/test filters decide whether they are used (most exceed the default `train_filter.max_force`, since GO only starts above `force_ceiling`). `*opt.traj` still holds every frame (energy and forces only); nothing reads it.
- Both workers record `geometry_steps`, `geometry_max_steps`, `geometry_fmax_target` and `dft_wall_time_s` in `atoms.info` for the loop report.
- `refresh_dft_labels` rejects a calculator reporting `converged is False`.
- `_build_srun_command` launches the binary with `srun --mem=0` (see `remote_submission.md`).

## QE (`dft/run_qe.py`)

- **`qe_kwargs` merges into QE's defaults per namelist** (`get_qe_input_data`), key by key. A whole-dict merge used to let `qe_kwargs: {control: {tstress: false}}` drop `control.tprnfor`/`calculation`; QE then printed no forces and every DFT job of a production loop failed with `forces not present in this calculation`. Runs remotely: changes need a reinstall.
- `scf_must_converge=True` by default; `tstress: True` by default (stress harvesting).
- Pseudopotentials come from the HPC profile (`pp_path`, `pseudo_dict`); a missing key fails as a `KeyError` on the node (roadmap: a central pseudopotential repository with a pre-run check).
- QE's `Espresso` handles non-periodic cells natively.

## VASP (`dft/run_vasp.py`)

- ASE's `Vasp` reads POTCAR locations only from `VASP_PP_PATH`; `create_vasp_calc_object` sets `os.environ["VASP_PP_PATH"] = hpc["pp_path"]` before building the calculator. `pp_path` must contain `potpaw_PBE`/`potpaw_LDA`. Elements without a `pseudo_dict` override use the unsuffixed POTCAR; a missing element fails with `No pseudopotential for <element>!`.
- **VASP needs full periodicity**: `_ensure_fully_periodic` pads non-periodic structures (isolated atoms, dimers, trimers) with vacuum and sets `pbc=True` before building the calculator. It uses the shared `pad_non_periodic_axes` (`utils/dft_utils.py`), which resizes only the open axes: centring along all three used to resize a slab's periodic in-plane cell too. A symmetry-broken isolated atom (below) is the exception: it keeps its own asymmetric box, since padding would make it a 20 Å cube.

## FHI-aims (`dft/run_aims.py`)

All-electron, numeric atom-centred basis: no pseudopotentials. Settings in `aims_kwargs`, merged over `AIMS_KWARGS_DEFAULTS`:
- defaults: `species_defaults: intermediate`, `xc pbe`, `relativistic atomic_zora scalar`, `occupation_type gaussian 0.01`, `sc_accuracy_rho 1e-6`, `sc_accuracy_eev 1e-3`, `sc_accuracy_etot 1e-6`, `sc_iter_limit 500`;
- any other key is a `control.in` keyword passed through to ASE.

Runs remotely: changes need a reinstall.

- **Species defaults** (basis and grids): the HPC profile's `aims_species_dir` (the `species_defaults/defaults_2020` folder on the HPC) plus `aims_kwargs.species_defaults` (`light`/`intermediate`/`tight`/`really_tight`; `tier` optional). ASE copies the species files into `control.in` on the compute node. A missing element fails in the initialisation phase's isolated-atom runs, minutes into a run.
- **Boundary conditions**: FHI-aims is fully periodic or fully non-periodic. `prepare_structure` handles the rest:
  - `IsolatedAtom` always runs without a cell (the exact free atom, no k-points; the stored result is non-periodic);
  - mixed pbc is padded with `pad_non_periodic_axes` and run fully periodic;
  - clusters get no `k_grid` and no stress.
- **k-points per structure** from `aims_kwargs.k_spacing` (default the shared 0.15 Å⁻¹) or `aims_kwargs.k_grid_density` (points per Å⁻¹, read as spacing 1/density; check the definition against your FHI-aims manual; giving both raises). A fixed `k_grid`/`kpts` raises at construction: one grid can't fit cells of different sizes, and it can't follow the slab rule below.
- **One SCF per structure**: `compute_forces` is always written, and `compute_analytical_stress` for periodic cells (unless set false). ASE adds them only for the property requested, and the workers ask for the energy first.
- ASE's aims reader returns `energy = free_energy`. The default 0.01 eV Gaussian smearing makes −TS negligible.
- `validate_kwargs` raises on:
  - `species_dir` (comes from the profile);
  - `plus_u` (ASE's writer can't write it);
  - `compute_forces: false`;
  - `xc hse06` without `hse_unit`;
  - a missing `aims_path`/`aims_species_dir`.

  It warns `aims_stack_limit` when the profile's `pre_cmds` don't run `ulimit -s unlimited` (FHI-aims segfaults on a small stack; `alomancy add-hpc` adds it; `OMP_NUM_THREADS=1` goes on the aims launch command itself, not in `pre_cmds`, which every job on the profile runs), and `aims_meta_gga_stress` for a meta-GGA with analytical stress (check that your version supports it).
- Launched through srun like QE/VASP (launcher model). The geometry optimisation is the shared ASE-BFGS `_run_go`; no wavefunction restart between steps, as with QE. For large periodic cells, set `use_local_index`/`load_balancing` yourself (their syntax depends on the aims version).
- Total energies are all-electron, on another scale than any pseudopotential code: see the database check below.

## ORCA (`orca/run_orca.py`)

A molecular code: no periodic boundary conditions (the orchestrator's `check_periodicity`, and `create_orca_calc_object` again on the node), DFT plus wavefunction methods. Settings in `orca_kwargs` (keys `ORCA_KWARGS_DEFAULTS`; anything else raises at construction): `orcasimpleinput` (required, the `!` line), `orcablocks` (extra `%` blocks), `charge` (default 0), `nprocs`, `maxcore` (MB per process), `max_num_of_atoms_correlated` (default 20, null = no cap). Runs remotely: changes need a reinstall.

- **Parallelism is in the input**, the "in-input" model (below): ORCA must be started by its absolute path (`hpc.orca_path`, no srun) and starts its own `mpirun`, so OpenMPI comes from the profile's `pre_cmds`. `build_orca_input` writes exactly one `%pal nprocs` and one `%maxcore`. Their values come from `resolve_parallel_resources`: the user's if set (`orca_kwargs.nprocs`/`maxcore`, a `%pal`/`%maxcore` block in `orcablocks`, or a `PALn` keyword; the same setting given twice with different values raises), else the profile's. A user value wins over the profile but raises when the job can't hold it.
- `EnGrad` (forces, read by ASE from `orca.engrad`) and `SCFConvergenceForced` (an unconverged SCF aborts instead of labelling) are added when missing.
- **Charge and multiplicity per structure** (`structure_charge_and_multiplicity`). Charge: `atoms.info["charge"]`, else `orca_kwargs.charge`. Multiplicity: `atoms.info["spin_multiplicity"]`; else, for a neutral single atom, its ground state (`ase.data.ground_state_magnetic_moments` + 1: H 2, O 3, N 4); else the lowest the electron count allows. An impossible combination raises. ORCA's default `mult=1` would abort on every odd-electron atom.
- **Method classes** (`classify_orca_method`, from the keywords): `semi_empirical` (xTB), `mean_field` (HF, DFT, `-3c` composites), `correlated` (MP2/CC families with `RI-`/`DLPNO-`/`SCS-`/`F12` affixes, and double hybrids, which cost about as much as MP2), `multireference` (CASSCF, NEVPT2, MRCI; also from a `%casscf`/`%mrci` block). The atom cap applies to the last two. `validate_kwargs` warns `orca_method_unrecognised` when no method keyword is known (no cap applied), and `numerical_gradients` for CC and multireference methods, whose forces may need finite differences (about 6N energies per structure; check the manual for the ORCA version in use).
- `run_go_orca` uses the shared ASE-BFGS `_run_go`, like QE/VASP.

## Spin polarisation (`spin.py`)

`high_accuracy_evaluation.spin_polarisation`, one setting for every evaluator (schema key; `validate_kwargs` of each evaluator checks it):

| mode | which structures | default |
|---|---|---|
| `essential` | `IsolatedAtom`, `init_dimer`, `init_trimer` spin-polarised; every other structure as before (spin-polarised only when it carries initial moments, e.g. a magnetic MP cell) | yes |
| `all` | every structure | |
| `none` | none (initial moments cleared) | |

Why: a free atom is open-shell (C is a triplet). A spin-restricted isolated atom sits about 1 eV above its ground state, and through the E0s that error shifts every structure's energy per atom. viper_omat (QE, `nspin: 1` atoms) started a MACE fine-tune 1.1 eV/atom off for all bulk-like structures, with a spread of 30–60 meV. Dimers and trimers dissociate towards the atom and need the same treatment to reach 2 × E0 and 3 × E0. MACE's fine-tuning guidance (Tompa et al. 2026, arXiv:2606.12704) asks for spin-polarised isolated-atom E0s.

Per structure (`spin_polarised`, `hund_moment`, `starting_moments`): an isolated atom's moment is fixed to its Hund's-rule ground state (`ase.data.ground_state_magnetic_moments`); dimers and trimers start ferromagnetic (the structure's own initial moments if it has any) and relax freely.

| code | spin on | isolated atom | spin off | owned keys (raise) |
|---|---|---|---|---|
| QE (`run_qe.apply_spin_polarisation`) | `nspin=2`, initial moments → `starting_magnetization` 0.5 per open-shell atom | `tot_magnetization` | moments cleared, `nspin=1` | `qe_kwargs.system` `nspin`, `starting_magnetization(i)`, `tot_magnetization` |
| VASP (`run_vasp.apply_spin_polarisation`) | `ISPIN=2`, `MAGMOM` from initial moments (μB) | `NUPDOWN` | `ISPIN=1` | `ispin`, `magmom`, `nupdown` |
| FHI-aims (`run_aims.apply_spin_polarisation`) | `spin collinear`, per-atom `initial_moment` | `fixed_spin_moment` | `spin none` | `spin`, `default_initial_moment`, `fixed_spin_moment` |
| ORCA (`structure_charge_and_multiplicity`) | Hund's-rule multiplicity for single atoms, lowest otherwise (`essential` = `all`: ORCA's spin is the multiplicity) | — | lowest multiplicity for atoms too | — |

QE detail: ASE's writer turns on `nspin=2` for any structure with non-zero initial moments, and then writes every species' `starting_magnetization` from those moments, overwriting the input data. So spin can't be switched on through `qe_kwargs` alone: with zero moments the atom stays non-magnetic. `apply_spin_polarisation` therefore works through the moments. QE reads `starting_magnetization` as a fraction of valence charge in [−1, 1], not in Bohr magnetons, hence 0.5.

`LevelOfTheory.spin_treatment` records the mode, and it's an identity field: labels made under different modes don't share an id. A run importing a database labelled before this setting existed gets a `level_of_theory_mismatch` warning naming `spin_treatment`; re-label its isolated atoms, dimers and trimers.

## Symmetry-broken isolated atom (`isolated_atom.py`)

An open-shell atom (C, O, Si, transition metals) computed in a cubic box, with symmetry on and the dataset's smearing (QE cold 0.01 Ry, VASP Methfessel-Paxton 0.1 eV) comes out spherical: its degenerate p or d orbitals share their electrons fractionally. Its DFT ground state is not spherical and lies lower, and the isolated-atom energies are the per-element reference energies. So, with `initialization.isolated_atom_kwargs.break_symmetry` (default true, validated in `initialiser_interface.validate_kwargs`):
- `create_single_atoms_list` (`initialize/singles_dimers_trimers.py`) builds the atom in a box with three different edges (`MIN_ISOLATED_ATOM_BOX` + `ASYMMETRIC_BOX_STEPS`: 15 × 16 × 17 Å) and sets `atoms.info["break_symmetry"] = True`. The switch travels with the structure, so the evaluators read no initialisation config.
- Each runner's `apply_symmetry_breaking`, after `apply_spin_polarisation`, for `breaks_symmetry(atoms)` (an `IsolatedAtom` carrying the flag):
  - QE: `nosym`, Gaussian smearing of `SMEARING_EV` (0.01 eV) as `degauss`, replacing the dataset's occupations;
  - VASP: `ISYM = 0`, `ISMEAR = 0`, `SIGMA = 0.01` (any spelling of these keys in `vasp_kwargs` is replaced), in its own box (`_ensure_fully_periodic`);
  - FHI-aims: `occupation_type gaussian 0.01`; the free atom already has no symmetry and no box;
  - ORCA: nothing to change (molecular SCF, integer occupations, no symmetry by default).
- `stamp_level_of_theory` records `{"scheme": "gaussian", "width_eV": 0.01}` as the flagged atom's smearing when the evaluator smears at all. Smearing is a precision field, so the atom's level-of-theory id is the dataset's.

Atoms without the flag (switched off, written before this, or from `start_from` files) run as before: a cubic box, symmetry on, the dataset's smearing. `break_symmetry: false` keeps a run's new atoms consistent with reference energies computed before; existing database atoms are never re-labelled. A new evaluator that uses symmetry or smearing applies `breaks_symmetry` in its calculator builder. The runners changed, so this needs `alomancy upgrade-hpc`.

## Cell relaxation, constraints and slabs (`utils/dft_utils.py`, `slab.py`)

- **Cell relaxation:** a structure with `atoms.info["relax_cell"]` (`RELAX_CELL_KEY`; set by initialisation on `init_MP`, `init_surface_bulk` and the `surface_energy` reference bulk) is relaxed by `_run_go` with BFGS on `FrechetCellFilter`, cell and ions. The stress comes from the code (QE `tstress`, on by default; VASP `ISIF`; FHI-aims analytical stress for periodic cells). Plane-wave codes need converged cutoffs for a reliable stress (Pulay stress).
- **Constraints never reach the code:** `_run_go` and `_run_sp` wrap the calculator in `ConstraintFreeCalculator`, which computes on a constraint-free copy. BFGS still applies a `FixAtoms` (the frozen centre of a slab), but no code sees it in its input (ASE writes `FixAtoms` into QE's `if_pos`, which zeroes those forces), so frozen atoms keep their full forces as labels.
- **Dipole correction** (`slab.py`): a structure flagged `dipole_correction` (`DIPOLE_CORRECTION_KEY`; surface initialisation's slabs, normal along z) gets it in each runner's calculator builder, after any padding:
  - VASP: `LDIPOL`, `IDIPOL = 3`, `DIPOL` at the slab's centre (`slab_centre`); a user spelling of these keys is replaced;
  - QE: `tefield`, `dipfield`, `edir = 3`, `eamp = 0`, with `emaxpos`/`eopreg` in the middle of the vacuum (`qe_dipole_window`; raises with less than `MIN_DIPOLE_VACUUM`, 5 Å);
  - FHI-aims: `use_dipole_correction` (`apply_dipole_correction`). Not yet checked against a real FHI-aims run;
  - ORCA: never sees a slab (periodic structures raise).
- `stamp_level_of_theory` records `numerical_settings["dipole_correction"] = "z"` on a flagged slab, a precision field: the level-of-theory id is the dataset's.
- These run remotely: changing them needs `alomancy upgrade-hpc`.

## k-points (`utils/dft_utils.py`)

`kpoint_grid(atoms, k_spacing)` builds every backend's grid (QE, VASP, FHI-aims): `ceil(2π / (|a_i| · k_spacing))` along each periodic axis (the former `generate_kpts` formula), **1 along each non-periodic axis**. It is called on the structure's own pbc, **before** padding: a slab (`T T F`) gets `n × m × 1`, a molecule or isolated atom Γ only (VASP's padded 20 Å atom box used to get 3×3×3).

A user density overrides the default spacing (0.15 Å⁻¹, `KSPACING` in each backend) and is recorded as the level of theory's `k_spacing`:
- QE `qe_kwargs.k_spacing` (taken out before the namelists merge, `split_k_spacing`);
- VASP `vasp_kwargs.kspacing` (removed from the INCAR, since ALomancy writes KPOINTS, which VASP reads instead of KSPACING; `kgamma: true` gives a Γ-centred grid);
- FHI-aims `k_spacing` or `k_grid_density`.

An explicit grid raises in the backend's `validate_kwargs` (VASP `kpts`; FHI-aims `k_grid`/`kpts`). Runs remotely: changes need a reinstall.

## Parallel resources (`utils/dft_utils.py`)

`resolve_parallel_resources(node_info, *, nprocs=None, mem_per_proc_mb=None)` is where a backend turns the profile's `node_info` (and the user's overrides) into a `ParallelResources` (`nprocs`, `mem_per_proc_mb`, `threads_per_proc`). Defaults: `ranks_per_system` processes, 75% of `max_mem_per_node` (`parse_memory_mb`: `"120GB"`, `"90G"`, MB as a number) split between them. An override raises when it can't fit: jobs always run on one node (`configs/remote_info.py`), so at most `ranks_per_node × threads_per_rank` processes, and together within `max_mem_per_node`.

Backends follow one of two models; the ASE calculator stays the stock one either way:
- **launcher**: resources go in the command. QE, VASP and FHI-aims through `_build_srun_command`; CASTEP, CP2K (`mpiexec … cp2k_shell`) and DFTB+ would too.
- **in-input**: resources go in the input file and the binary starts bare. ORCA (`%pal`, `%maxcore`); Gaussian would use `%nprocshared`/`%mem`.

## Level of theory and adding an evaluator

`level_of_theory.py`'s `LevelOfTheory` records how a label was made, in fields that fit any electronic-structure code ASE drives. Each backend's entry point `level_of_theory(config, hpc)` fills it from its *effective* settings. A field it can't determine is None (unspecified), never a guess. The orchestrator stores it as `atoms.info["REF_level_of_theory"]` (canonical JSON) and `atoms.info["REF_level_of_theory_id"]` (`lot-` and 12 hex characters of the sha256 of the identity fields; the prefix keeps it a string through extxyz, which reads all-digit values as numbers). The run summary shows `label()`.

Identity fields (everything but the precision row) decide which labels can share a training set. Precision fields are recorded but don't change the id. On every start (before initialisation, and when resuming after finished loops, so switching evaluator on a restart is caught too), `ActiveLearningWorkflow._check_database_against_evaluator` makes one pass over the database. It compares ids recomputed from each stored record (`stored_identity_id`), so the id's format can't make the same level look different:
- **labels from another code raise**: their absolute energies never share a scale (all-electron vs pseudopotential, different pseudopotentials). `general.allow_mixed_level_of_theory: true` turns this into the warning below;
- ids from the same code that differ from the evaluator's warn `level_of_theory_mismatch`, naming the differing fields;
- precision-only differences are logged at info;
- unstamped (older or imported) structures warn `level_of_theory_unknown` while nothing in the database carries the current level (a new run, or one that just switched evaluator), and are logged at info after that.

 With a non-periodic evaluator it raises when the database holds periodic structures, which would seed periodic candidates.

Where each code's settings go (QE, VASP, ORCA, FHI-aims implemented; the other columns are a starting point taken from their ASE calculators, to check against each code's manual when it is added):

| field | QE | VASP | ORCA | FHI-aims | CASTEP | CP2K | Gaussian | DFTB+ |
|---|---|---|---|---|---|---|---|---|
| `method_class` | dft (hf for `input_dft: hf`) | dft | from keywords | dft / hf | dft | dft / hf | from route | semi_empirical |
| `method` | `input_dft` (else from the PPs: None) | `xc`, else `LHFCALC`+`HFSCREEN` (HSE06/HSE03/PBE0), `METAGGA`, `GGA` tag, else the POTCAR set | method keyword | `xc` | `xc_functional` | `xc` | `method` | DFTB2 / DFTB3 (`ThirdOrderFull`) |
| `rung` | `functional_rung` | `functional_rung` | `functional_rung` | `functional_rung` | `functional_rung` | `functional_rung` | `functional_rung` | None |
| `dispersion` | `vdw_corr` + `dftd3_version`; nonlocal `input_dft` | `IVDW`, `LUSE_VDW` | `D3BJ`/`D3ZERO`/`D4` keywords, `-D3BJ` suffix, built into `-3c` | `many_body_dispersion` (MBD), `many_body_dispersion_nl` (MBD-NL), `vdw_correction_hirshfeld` (TS) | `sedc_apply`/`sedc_scheme` | `&VDW_POTENTIAL` | `EmpiricalDispersion` | `Dispersion` block |
| `hubbard_u` | `Hubbard_*` / `lda_plus_u` | `LDAU*` | {} | {} (`plus_u` rejected: ASE can't write it) | `hubbard_u` block | `&DFT_PLUS_U` | — | — |
| `basis_type` | plane_wave | plane_wave | gaussian | numeric_atom_centred | plane_wave | gaussian_plane_wave | gaussian | slater_koster |
| `basis` | None | None | basis keyword | species folder + setting (`defaults_2020/intermediate`) + `tier` | None | `basis_set` | `basis` | SK set (`3ob-3-1`) |
| `cutoff_eV` / `density_cutoff_eV` | `ecutwfc` / `ecutrho` (Ry → eV) | `ENCUT` / None | None | None | `cut_off_energy` (or `basis_precision`) | None / `cutoff` | None | None |
| `core_treatment` | from the PP file names (paw/ultrasoft/norm_conserving) | paw | all_electron; ecp with def2 (Z > 36) | all_electron | from the pspots (usually ultrasoft, on the fly) | from `pseudo_potential` (GTH: norm_conserving) | all_electron / ecp | in_parametrisation |
| `pseudopotentials` | `pseudo_dict` | `pp` set + `pseudo_dict` (`setups`) | `{"Z>36": "def2-ECP"}` with def2 | None | pspot names | `pseudo_potential` | ECP names | None |
| `relativity` | in_pseudopotential, spin_orbit (`lspinorb`) | in_pseudopotential, spin_orbit (`LSORBIT`) | `ZORA`/`DKH`/`X2C`, else none | `relativistic` (`atomic_zora scalar` → atomic_ZORA, `zora scalar` → scalar_ZORA) | in_pseudopotential, `spin_orbit_coupling` | in_pseudopotential | `DKH`/`X2C` | none |
| `spin_treatment` | `spin_polarisation` (none → restricted, all → collinear, essential → essential), `noncolin` | `spin_polarisation` as QE, `LNONCOLLINEAR` | per_structure (by multiplicity; `per_structure_lowest_multiplicity` under `spin_polarisation: none`), or `UKS`/`RKS`/`ROKS` | `spin_polarisation` as QE | `spin_polarized` | `uks` | from route / multiplicity | `SpinPolarisation` |
| `solvation` | none | VASPsol (`LSOL`) | `CPCM(...)`/`SMD(...)` | MPE (`solvent mpe`) | none | SCCS | `SCRF` | none |
| `approximations` | [] | [] | RI/COSX keywords, aux bases, PNO thresholds, unknown keywords | — | — | `&QS` method | density fitting | — |
| *precision* `k_spacing`, `smearing`, `scf_threshold`, `numerical_settings` | `KSPACING`, `degauss`/`smearing`, `conv_thr` | `KSPACING`, `SIGMA`/`ISMEAR`, `EDIFF`, `PREC`/`LREAL` | —, —, `TightSCF`…, grid | `k_spacing` (per-structure `k_grid`), `occupation_type`/`smearing`, `sc_accuracy_rho` | `kpoints_mp_spacing`, `smearing_width`, `elec_energy_tol` | `&KPOINTS`, `&SMEAR`, `EPS_SCF` | —, —, `SCF=Tight`, `Int=` grid | `KPointsAndWeights`, `Filling`, `SCCTolerance` |

`functional_rung` knows the common functionals by name (LDA through double hybrids, several spellings each) and ignores a trailing dispersion suffix; extend `_FUNCTIONALS` as needed.

**Adding an evaluator** (a module under `high_accuracy_evaluation/`, registered in `registry.py` under `dft_evaluator`). `register` raises when an entry point in `REQUIRED_ENTRY_POINTS["dft_evaluator"]` is missing (`sp`, `go`, `max_output_dir_len`, `supports_periodic`, `supports_non_periodic`, `max_num_of_atoms`, `level_of_theory`, `resolve_effective_kwargs`); `validate_kwargs` and `report_section` are optional:
1. `sp`/`go` workers: module-level functions wrapping `_run_sp`/`_run_go` with a `create_<code>_calc_object(atoms, job_dict, out_dir)`;
2. constants `SUPPORTS_PERIODIC`, `SUPPORTS_NON_PERIODIC`, `MAX_OUTPUT_DIR_LEN`;
3. the parallel model: launcher (`_build_srun_command`) or in-input (`resolve_parallel_resources`), with user overrides that raise when they can't fit;
4. `max_num_of_atoms(config)` (None for no cap), `level_of_theory(config, hpc)` from the table above, `resolve_effective_kwargs`, `report_section`, and optionally `validate_kwargs(config, hpc)` for construction-time checks;
5. its HPC profile key in `configs/hpc_profiles.py` (`_EXECUTABLE_KEYS`) and `alomancy add-hpc`;
6. if the code uses symmetry or smearing: the symmetry-broken isolated atom (`breaks_symmetry`, section above);
7. the changelog: "Remote reinstall needed".

## After DFT: `clean_structures` (`utils/clean_structures.py`)

Sets `config_type` and `al_loop` and removes bad structures. **Stress is harvested by default** into `atoms.info["REF_stresses"]` (Voigt 6-vector, `Atoms.get_stress()`'s shape, what MACE's `stress_key` reader expects) whenever available; capture failures (e.g. non-periodic structures) are tallied into one summary line and never raise. Training on stress is a separate opt-in (`mlip.md`).

## Labels

Energies and forces are `atoms.info["REF_energy"]` and `atoms.arrays["REF_forces"]`. **Never use a bare `"energy"` info key**: ASE moves it to the calculator on extxyz read and it disappears from `info`.
