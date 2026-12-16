# Starting data and the train/test split

This page explains what ALomancy does with the starting data after the import,
whichever [start mode](../how-to/start_from_existing_data.md#choose-a-start-mode)
you chose, and how it splits structures into training and test sets. Read it
to understand where a run's first training set and test set come from.

## What every start mode does next

After the import, every mode follows the same path:

1. **Import into this run's database** (`results/global_database`). Imports are
   idempotent. Each xyz file's SHA-256 (and a database's path) is recorded on its
   structures, so restarting a run never imports the same data twice. Structures
   containing any element not in `general.elements` are dropped at import, with
   one warning per source giving the count (event `start_from_elements_excluded`).
   This happens before redundancy removal and the train/test filters run.
   Because imports are idempotent, adding an element to `general.elements` later
   does not bring back structures that an earlier import excluded. To get them,
   start a fresh run.
2. **Fill the gaps.** ALomancy counts what the database already holds against
   the [`initialization`](../reference/configuration/initialization.md) targets
   (isolated atoms, dimers, trimers, amorphous, Materials Project, molecules, ...).
   It generates and DFT-evaluates **only what is missing**. Imported data counts
   towards those targets. To skip a structure type entirely, set its
   `enabled: false` in the `initialization` section. Leave the `initialization`
   section out entirely to use the imported data as is, with nothing generated.
   A cold start needs the section; it may be empty (`initialization: {}`) to use
   the defaults.
3. **Split into train/test** (see
   [How the train and test sets are split](#how-the-train-and-test-sets-are-split)) and
   write `results/initialization/train_set.xyz` and `test_set.xyz`.
4. **Start the AL loop.** After the last loop (`general.num_of_al_loops`), the
   run trains once more, in `results/al_loop_<num_of_al_loops>/`, so the
   structures DFT labelled in the last loop reach a model. `results/best_model/`
   then holds that final model.

`num_of_al_loops` is the total number of loops in the results directory, not the
number a run adds: to carry on after a run with 10 loops, set it to 15 for 5
more. If it is already reached, the run ends at once with the warning
`no_loops_to_run`, saying how many loops `results/` already holds. See
[general settings](../reference/configuration/general.md#num_of_al_loops) for `num_of_al_loops`
and `elements`.

Once any AL loop has finished, a restart resumes from the database.
`start_from` is not consulted again, and neither is the initialization step.

## How the train and test sets are split

The split is set by `test_ratio` and `target_config_types` in
[`general.dataset_kwargs`](../reference/configuration/general.md#dataset_kwargs). Each mode
splits as follows:

| Mode | Split |
|---|---|
| Pre-split files | As given: `train_xyz` → train, `test_xyz` → test. |
| Former database | The imported database's own `split` tags are kept (its quality-filter flags are recomputed by this run's `train_filter`/`test_filter`). |
| Single file | `test_ratio` of the structures whose `config_type` is in `target_config_types` (or that were stretched, compressed or rattled from them: `init_stretch_compress`, `init_rattle`) go to test; everything else trains. At least one structure of each targeted type stays in training. |
| Combined | Each structure follows the rule of the source it came from: database and pre-split structures keep their split, `xyz` structures are split by `test_ratio` together. |
| Cold start | Same rule as a single file. |

Structures generated to fill gaps have no split yet, so they follow the
single-file rule in every mode.

## A single bulk structure on a cold start

On a cold start with a single bulk structure (for example one fcc metal from
Materials Project), list it in `target_config_types` and keep
`stretch_compress_targets_kwargs` on, or enable `rattle_target_structures`
(see [`stretch_compress_targets_kwargs`](../reference/configuration/initialization.md#stretch_compress_targets_kwargs) and [`rattle_target_structures`](../reference/configuration/initialization.md#rattle_target_structures)):
their copies make the test set. The run stops before any DFT when fewer than 2
structures could go to the test set, and warns below 5.

## A single file with no usable `config_type`

If none of a single file's structures has a `config_type` (or an equivalent
key), they all become `"external"`. `"external"` is not a target type unless you
list it, so no test set could be formed and ALomancy stops with an error. Fix it
in one of two ways:

- Give some structures a `config_type` (in the file, or point
  `start_from.metadata_map.config_type` at an existing key) and list those types
  in `target_config_types`.
- Add `"external"` to `target_config_types` to hold out a random `test_ratio` of
  the whole file.
