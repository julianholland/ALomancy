# Deprecations and planned breaking changes

This page tracks deprecated features and breaking changes planned for future
ALomancy releases, so you can migrate ahead of time. See the
[changelog](changelog.md) for changes that have already shipped.

## Deprecated (unreleased)

### `initialization.amorphous_kwargs.seed`

- **Status**: deprecated; accepted with a warning (`config_key_deprecated`) and ignored.
- **What changed**: the amorphous cells (and the molecule boxes, which used the
  same seed) are seeded by `general.seed`, like every other random choice.
  `amorphous_kwargs.seed` (default 803) is no longer read. With the defaults
  nothing changes in which seed is used (`general.seed` also defaults to 803),
  but the cells themselves differ from earlier versions, since their densities
  are now drawn at random within `density_range`.
- **Migrate**: remove `amorphous_kwargs.seed`; set `general.seed` to change the
  cells.

### `initialization.amorphous_kwargs.densities_list`

- **Status**: deprecated; still read, with a warning (`config_key_deprecated`).
- **What changed**: amorphous densities are a range, `density_range: [min, max]`
  (g/cm³), each structure's density drawn uniformly at random from it, the same
  form as `molecules_in_box_kwargs.box_compositions[].density_range`. A
  `densities_list` is read as `[min(list), max(list)]`; it used to split the
  structures equally between the listed densities.
- **Migrate**: replace `densities_list: [1.0, 2.0, 3.0]` with
  `density_range: [1.0, 3.0]`.

## Shipped in 1.0.4

### `structure_generation.ezga_kwargs` is EZGA's own config

- **Status**: changed in 1.0.4.
- **What changed**: `ezga_kwargs` used to hold five ALomancy settings that
  ALomancy translated into a fixed EZGA config (with Pd hard-coded). It now is
  EZGA's own config, the dict EZGA's YAML file holds; ALomancy adds only what it
  owns (the trained model as calculator, seeds, paths, `resume`, `rng`). The old
  keys raise with their new home:
  - `population_size` → `multiobjective.size`;
  - `mutation_operators` → `mutation_funcs` (EZGA's list of mutation
    factories);
  - `min_atoms` / `max_atoms` → the `min_atoms` / `max_atoms` arguments of
    `alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove` /
    `bounded_mutation_add`, or `structure_generation.structure_selection_kwargs.atom_number_range`
    (which also bounds the default mutations).
- **Migrate**: drop the old keys. The defaults (population 100,
  `max_generations` derived from `num_of_structures_to_generate`, mutations for
  every element in `general.elements`) need nothing else. To set them yourself,
  `max_generations × multiobjective.size` must be at least
  `num_of_structures_to_generate`, and mutations are EZGA `mutation_funcs`
  entries (see `examples/ezga_use/input_files/standard_config.yaml`). EZGA now
  runs on `structure_generation.hpc` (`local: true` keeps it in the driver
  process), so run `alomancy upgrade-hpc` first.

## Shipped in 1.0.0

### `max_batch_size` job-dict key removed

- **Status**: removed in 1.0.0 (deprecated since v0.4.8).
- **What changed**: the `max_batch_size` key on `high_accuracy_evaluation` (and
  any other job-dict section) is no longer read at all. Concurrency is governed
  entirely by `max_num_of_concurrent_jobs`, which lives on the **HPC profile**
  (`~/.alomancy/hpc_config.yaml`), not a per-workflow-phase job dict, since it's
  a property of the HPC system/account, not of any one phase.
- **Migrate**: re-run `alomancy add-hpc` for each profile (or hand-edit
  `~/.alomancy/hpc_config.yaml`) to add `max_num_of_concurrent_jobs: <N>` under
  the relevant profile's `hpc:` dict, then delete `max_batch_size` from your job
  YAML; it is now ignored rather than used as a fallback. Profiles written
  before the rename, which use `max_concurrent_jobs`, are still read, with a
  warning asking you to rename the key.

### `ActiveLearningStandardMACE` and `BaseActiveLearningWorkflow` removed

- **Status**: removed in 1.0.0.
- **What changed**: `src/alomancy/core/standard_active_learning.py` and
  `src/alomancy/core/base_active_learning.py` have been deleted. Workflows now
  subclass `ActiveLearningWorkflow` (`core/active_learning_workflow.py`;
  `CommitteeUncertaintyWorkflow`, `RandomSelectionWorkflow`,
  `NoveltySelectionWorkflow`) and resolve their
  trainer/structure-generator/DFT-evaluator/initialiser from config via the
  shared module registry instead of a different Python subclass per backend
  combination. The config, through `general.al_workflow`, picks the workflow.
- **Migrate**: replace `ActiveLearningStandardMACE(...)` with
  `ALomancy("config.yaml").run()` (`from alomancy import ALomancy`) or
  `alomancy run config.yaml`; every former constructor kwarg is a `general` key
  in the config. The job-dict schema changed too:
  - `workflow` is renamed `general` (holding `al_workflow`, `elements`, and a
    `committee_uncertainty_kwargs` dict for committee-specific settings like
    `num_of_models_in_committee`, formerly `size_of_committee`);
  - `mlip_committee` is renamed `training` and gains a `trainer` key;
  - `initialization.creation_kwargs` is flattened: its sub-namespaces
    (`isolated_atom_kwargs`, `dimer_kwargs`, etc.) are now direct children of
    `initialization`.

  See `examples/configs/` for complete, tested configs of every workflow, and
  the [configuration reference](configuration/index.md) for each section's
  settings.

### Config keys renamed or moved

- **Status**: changed in 1.0.0.
- **What changed**: an old key raises a `ValueError` at construction naming its
  replacement, so nothing is ignored without warning.
  - Counts follow one `num_of_*` convention (full table in the
    [changelog](changelog.md)), for example `number_of_al_loops` →
    `num_of_al_loops`.
  - `structure_generation.desired_num_of_structures` is split in two:
    `general.num_of_structures_per_loop` (how many structures the selector sends
    to DFT each loop) and `structure_generation.num_of_structures_to_generate`
    (the candidate pool, default 10x per loop; it must be at least the per-loop
    count).
  - The start-up keys (`initial_train_file_path`/`initial_test_file_path`,
    `initialization.extra_datasets`, `skip_initialization`) are replaced by
    `general.start_from` (see
    [Migrate from the removed keys](../how-to/start_from_existing_data.md#migrate-from-the-removed-keys)).
  - `general.high_force_threshold` is replaced by
    `high_accuracy_evaluation.force_ceiling` (relax AL structures before DFT)
    and `general.train_filter.max_force` (exclude high-force training
    structures).
  - Split settings (`test_ratio`, `target_config_types`, ...) moved from
    `general.committee_uncertainty_kwargs` to `general.dataset_kwargs`.
- **Migrate**: run your config once; the error lists every old key with its new
  name or location.
