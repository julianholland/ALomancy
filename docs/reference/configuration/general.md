# General settings

The `general` section holds the settings shared across the whole workflow: which
AL skeleton runs, the elements, the train/test split and the quality filters. This
page describes each of its keys.

How a run starts from existing data (`general.start_from`) is covered in
[Start from existing data](../../how-to/start_from_existing_data.md), and
`general.external_property_validation` in
[External property validation settings](external_property_validation.md).

## `al_workflow`

Selects which AL skeleton `ALomancy(config)` builds:

- `"committee_uncertainty"` (default): trains a committee and selects by committee
  uncertainty (force standard deviation across the committee);
- `"random_selection"`: trains one model and selects at random;
- `"novelty_selection"`: trains one model and selects by novelty.

Settings for a skeleton go in its own block, such as
[`committee_uncertainty_kwargs`](#committee_uncertainty_kwargs).

## `elements`

The atomic symbols of the run, such as `["C", "O"]` (symbols, not atomic numbers).
It is the single shared source of element identity: initialization, the trainer and
the multihead fine-tune all take their elements from it.

## `num_of_structures_per_loop`

How many structures the selector sends to DFT each loop. Default: 50.

## `num_of_al_loops`

How many active-learning loops the run has in total. Default: 5. It counts every
loop in `results/`, not the loops a single run adds: raising it later continues the
run from its last completed loop. When every loop is already done, the run logs the
warning `no_loops_to_run` with the number of completed loops it found. After the last
loop, a final training run fits models on all the data (see [How ALomancy
works](../../explanation/how_alomancy_works.md)).

## `start_loop`

The first loop to run. Default: 0. A run starts at whichever is later: `start_loop`,
or the loop after the last completed one.

## `start_from`

Where the first structures come from: a pair of train and test xyz files, one xyz
file, a former run's database, or nothing for a cold start. Every mode and its keys
are described in [Start from existing data](../../how-to/start_from_existing_data.md).

## `train_only`

Default: `false`. With `true`, the run stops after the first loop's training,
before any structure generation.

## `verbose` and `log_file`

`verbose` sets how much the terminal shows: `0` (default) only warnings, `1` progress
(INFO), `2` everything (DEBUG). The full DEBUG log is always written to `log_file`
(default `results/alomancy.log`), whatever `verbose` is. See [Monitor and stop a
run](../../how-to/monitor_and_stop_a_run.md).

## `db_path`

Where the global database lives. Default: `results/global_database`.

## `plots`

Default: `true`. Draw each loop's plots (parity plots, errors per loop, training
curves, timings). `alomancy results --replot` redraws them later (see the
[command-line reference](../cli.md)).

## `report` and `report_suggestions`

`report` (default `true`) writes a report for each loop. `report_suggestions` (default
none) is the path of a YAML file whose entries replace the packaged suggestions, one
trigger at a time. See [Loop reports](../reports.md) and [Customise report
suggestions](../../how-to/customise_report_suggestions.md).

## `dataset_kwargs`

Sets the train/test split, for every workflow:

| Key | Meaning |
|---|---|
| `target_config_types` | Which config types count toward the split, that is, which structures can go to the test set |
| `test_ratio` | The fraction that goes to the test set, such as `0.1` |

`target_config_types` also decides which initialization structures are stretched,
compressed and rattled (see
[Target structures and the test set](initialization.md#target-structures-and-the-test-set)).
How the split works is explained in
[Train/test split](../../explanation/train_test_split.md).

## `remove_redundancy` and `redundancy_kwargs`

`remove_redundancy` (default `true`) flags near-duplicate training structures.
`redundancy_kwargs` tunes how its tolerance is chosen:

| Key | Default | Meaning |
|---|---|---|
| `tolerance` | `null` (chosen automatically) | Set the tolerance directly |
| `max_flagged_fraction` | `0.5` | If the automatic choice would flag more than this fraction, nothing is flagged |
| `min_plateau_width` | `0.0025` | Tunes the automatic choice |
| `probe_steps_per_structure` | `10` | Tunes the automatic choice |

## `committee_uncertainty_kwargs`

Settings specific to one AL skeleton go in that skeleton's own block. For
`committee_uncertainty`:

- `num_of_models_in_committee`: how many committee members are trained in parallel.
  Default and minimum: 3.

## `seed`

Seeds every random choice of the run (default 803): for example the placement,
compositions and densities of amorphous cells, the placement of molecules in boxes,
and each committee member's seed (`seed` + fit index).

## `allow_mixed_level_of_theory`

Every label records its level of theory. At start-up, ALomancy stops if the database
already holds labels from another code, whose energies are on another scale.
`allow_mixed_level_of_theory: true` turns this stop into a warning. Labels from the
same code at different settings only give a warning (`level_of_theory_mismatch`).

## `train_filter` and `test_filter`

Keep poor-quality DFT structures, such as near-collision MD frames with huge forces,
out of the training or test split without deleting them from the database. Both
filters take the same keys:

| Key | `train_filter` default | `test_filter` default |
|---|---|---|
| `max_force` | `100.0` eV/Å | off |
| `formation_energy_per_atom` | `null` (off) | off |
| `exempt_config_types` | `[]` (plus `init_crystal`, always) | `[]` |
| `exclude_config_types` | `[]` | `[]` |

The whole `test_filter` is off by default. A task-oriented walkthrough is in
[Filter the training and test sets](../../how-to/filter_training_data.md).

### `max_force`

Excludes structures whose largest per-atom force is at or above the value, in eV/Å.
`null` disables it.

### `formation_energy_per_atom`

Keeps only structures inside `[min, max]` (inclusive), in eV/atom; a `null` bound is
open. It is measured against the database's `IsolatedAtom` energies:
`(E − Σ E_isolated) / n_atoms`, the same definition as the parity plots. Structures
containing an element without an `IsolatedAtom` energy are not energy-filtered, and a
warning says so.

### `exempt_config_types`

The config types the whole filter skips (both criteria), for example the
initialization's dimers and stretched/compressed crystals, whose large forces are the
short-range data MD needs. Exempt structures are counted in the filter's log line,
and removing an exemption filters them again in the next loop.

`init_crystal` (the competing crystal phases, far above the ground state by design) is
always exempt from the train filter, added to your list rather than replaced by it.

### `exclude_config_types`

The config types the filter always drops, whatever their forces and energies, for
example a dataset you want out of training for now (reason `excluded_config_type`).
They stay in the database, and removing them from the list brings them back in the
next loop. A config type can't be both exempt and excluded.

### What happens to excluded structures

Excluded structures are flagged (`is_quality_filtered`, with the reason in
`quality_filter_reasons`) and left out of `train_set.xyz`/`test_set.xyz`, training and
test metrics. The flags are recomputed every loop, so loosening or removing a filter
brings them back.
