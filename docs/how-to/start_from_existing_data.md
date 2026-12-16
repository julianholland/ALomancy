# Start a run from existing data

Every ALomancy run needs an initial set of DFT-labelled structures before the
first committee can be trained. This page shows how to start from data you
already have (xyz files or an earlier run's database) with
[`general.start_from`](../reference/configuration/general.md#start_from), or from nothing.

Each source key under `start_from` takes one path or a list of paths, and you
can combine sources: everything listed goes into the starting dataset. The
start mode is named after the keys you give.

## Choose a start mode

| Keys under `general.start_from` | Mode | What happens |
|---|---|---|
| `train_xyz` + `test_xyz` | Pre-split files | Both files are imported. Every structure in `train_xyz` is training data and every structure in `test_xyz` is test data, exactly as given. |
| `xyz` (one path or a list) | Single file | The file(s) are imported, then split into train/test by `test_ratio` (see [Starting data and the train/test split](../explanation/train_test_split.md#how-the-train-and-test-sets-are-split)). |
| `database` | Former ALomancy database | A **copy** of a previous run's `global_database` is imported, keeping its `config_type`, train/test split and duplicate flags. The old database is never modified. |
| More than one of the above | Combined | Every source is imported (order below), each keeping the split rule of its kind. |
| *(no `start_from`)* | Cold start | Nothing is imported. ALomancy generates and DFT-evaluates the whole initial dataset itself. |

Use each mode when:

- **Pre-split files:** you already have a train/test split you want to keep, for example from a paper or from another ALomancy run's `results/initialization/train_set.xyz` and `test_set.xyz`.
- **Single file:** you have one pile of DFT data and want ALomancy to hold out a test set.
- **Former database:** you are starting a new run (new settings, new results directory) on top of everything an earlier run computed.
- **Combined:** you want several of these at once, for example two earlier runs' databases plus a published dataset.
- **Cold start:** you have no data yet.

Sources are imported in this order: every `database`, then `train_xyz`/`test_xyz`,
then `xyz`, each list in the order given. Structures of the exactly deduplicated
types (`IsolatedAtom`, `init_MP`) are kept from the first source that has them,
so a former run's isolated-atom energies win over an xyz file's. Giving only one
of `train_xyz`/`test_xyz` is an error at start-up.

What happens after the import (gap filling, the split, the loops) is the same
in every mode; see
[Starting data and the train/test split](../explanation/train_test_split.md).

## Start from a pre-split pair of files

Use this for ALomancy-written files, or any extxyz with DFT labels. The split
settings are in [`general.dataset_kwargs`](../reference/configuration/general.md#dataset_kwargs).

```yaml
general:
  elements: ["C"]
  start_from:
    train_xyz: "data/train.xyz"
    test_xyz: "data/test.xyz"
  dataset_kwargs:
    test_ratio: 0.1
    target_config_types: ["init_MP", "init_amorphous"]
```

## Start from a single file

A single file from another code, whose keys don't match ALomancy's, with
`metadata_map` naming them:

```yaml
general:
  elements: ["C"]
  start_from:
    xyz: "data/carbon_dft.xyz"        # or a list of files
    metadata_map:                    # only needed for non-standard keys
      config_type: "phase"            # info key holding the structure label
      energy: "energy_pbe"            # info key holding the DFT energy (eV)
      forces: "forces_pbe"            # per-atom array holding DFT forces (eV/Å)
  dataset_kwargs:
    test_ratio: 0.1
    target_config_types: ["liquid", "amorphous"]   # values of the "phase" key
```

`xyz` also takes a list of files, here with a full `general` section:

```yaml
general:
  al_workflow: "committee_uncertainty"
  elements: ["H", "O"]
  start_from:
    xyz:
      - "path/to/external_structures.xyz"
      - "path/to/another_dataset.xyz"
  dataset_kwargs:
    test_ratio: 0.1
    target_config_types: ["liquid"]
```

Structures don't need ALomancy's own keys: `config_type`, `REF_energy` and
`REF_forces` are mapped from common equivalents, or named explicitly with
`start_from.metadata_map` (see [Map the labels of xyz files](#map-the-labels-of-xyz-files)).

## Start from a former ALomancy database

```yaml
general:
  elements: ["C"]
  start_from:
    database: "../previous_run/results/global_database"
  dataset_kwargs:
    test_ratio: 0.1
    target_config_types: ["init_MP", "init_amorphous"]
```

## Combine several sources

Two former runs' databases plus two xyz files, the xyz files split by `test_ratio`:

```yaml
general:
  elements: ["C"]
  start_from:
    database:
      - "../init_run/results/global_database"
      - "../other_run/results/global_database"
    xyz: ["data/carbon_dft.xyz", "data/carbon_extra.xyz"]
  dataset_kwargs:
    test_ratio: 0.1
    target_config_types: ["init_MP", "init_amorphous", "external"]
```

## Start from nothing

For a cold start, leave `start_from` out. A cold start needs an
[`initialization`](../reference/configuration/initialization.md) section; it
may be empty (`initialization: {}`) to use the defaults.

```yaml
general:
  elements: ["C"]
  dataset_kwargs:
    test_ratio: 0.1
    target_config_types: ["init_MP", "init_amorphous"]
```

## Map the labels of xyz files

ALomancy stores DFT labels as `atoms.info["REF_energy"]`,
`atoms.arrays["REF_forces"]`, optionally `atoms.info["REF_stresses"]`, and a
provenance label `atoms.info["config_type"]`. Files that already use these keys
pass through unchanged. For other files, each label is looked up in this order,
and the first match wins:

| Label | 1. Already set | 2. `metadata_map` | 3. Auto-detected keys | 4. Calculator | If nothing matches |
|---|---|---|---|---|---|
| `config_type` | `config_type` | `metadata_map.config_type` | `type`, `label`, `config`, `config_type_name` | — | set to `"external"` |
| `REF_energy` | `REF_energy` | `metadata_map.energy` | `energy`, `dft_energy`, `total_energy` | energy stored with the structure | **error** |
| `REF_forces` | `REF_forces` | `metadata_map.forces` | `forces`, `dft_forces` | forces stored with the structure | **error** |
| `REF_stresses` | `REF_stresses` | `metadata_map.stress` | `stress`, `dft_stress` | stress stored with the structure | left out (stress is optional) |

"Calculator" covers the common case where ASE's extxyz reader has already moved
plain `energy`/`forces` keys into a single-point calculator.

Labels are checked **before** anything is imported or sent to DFT. One summary
line in the log says which key each label came from and how many structures
became `"external"`.

Metadata that belongs to the run that wrote the file is dropped on import:
train/test `split` tags, `global_db_id`, duplicate and quality-filter flags, and
per-loop model predictions (`model_*`, `mace_*`). This run recomputes all of
these. Provenance keys such as `al_loop` are kept. Pre-split files then get
their split from which file they came from.

## Migrate from the removed keys

The old start-up keys now stop the run with an error that names the replacement
(see also [Deprecations](../reference/deprecations.md#config-keys-renamed-or-moved)):

| Old key | Replacement |
|---|---|
| `general.initial_train_file_path` | `general.start_from.train_xyz` |
| `general.initial_test_file_path` | `general.start_from.test_xyz` |
| `initialization.extra_datasets` | `general.start_from.xyz` (a list is allowed) |
| `general.skip_initialization` | Not needed. A warm start only generates what the imported data doesn't cover; use `enabled: false` on a structure type to skip it. |
| `initialization.reset_extra_splits` | Not needed. Imported files always drop the old run's splits and flags. |

One behavior differs from the old fast path. `initial_train_file_path` and
`initial_test_file_path` used to be loaded as-is, with no gap filling. The same
files under `train_xyz`/`test_xyz` now also get missing initialization
structures generated. Set `enabled: false` on the structure types you don't want.
