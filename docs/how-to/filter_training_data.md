# Filter the training and test sets

This page shows how to keep poor-quality DFT structures, such as near-collision MD
frames with huge forces, out of the training or test split without deleting them from
the database. Every key used here is described under
[`train_filter` and `test_filter`](../reference/configuration/general.md#train_filter-and-test_filter).

## Set the filters

[`general.train_filter` and `general.test_filter`](../reference/configuration/general.md#train_filter-and-test_filter)
take the same keys:

```yaml
general:
  train_filter:
    max_force: 100.0                  # eV/Å; the default. null disables it
    formation_energy_per_atom: null   # off by default
    exempt_config_types: ["init_dimer", "init_trimer", "init_stretch_compress"]
  test_filter:                        # off by default
    max_force: 20.0
    formation_energy_per_atom: [null, 1.0]   # eV/atom; null bound = open
```

This config:

- Keeps structures whose largest per-atom force is 100 eV/Å or more out of training
  ([`max_force`](../reference/configuration/general.md#max_force)), and those at
  20 eV/Å or more out of the test set.
- Keeps test structures with a formation energy above 1.0 eV/atom out of the test set
  ([`formation_energy_per_atom`](../reference/configuration/general.md#formation_energy_per_atom)).
- Exempts the initialization's dimers, trimers and stretched/compressed crystals from
  the train filter
  ([`exempt_config_types`](../reference/configuration/general.md#exempt_config_types)),
  since their large forces are the short-range data MD needs.

## Leave a whole dataset out

To take every structure of some config types out of a split, whatever their labels,
list them under `exclude_config_types`:

```yaml
general:
  train_filter:
    exclude_config_types: ["CNa_dataset"]
  test_filter:
    exclude_config_types: ["CNa_dataset"]
```

Also remove them from `dataset_kwargs.target_config_types`, or new test structures
will still be drawn from them.

## Check what was excluded

Excluded structures are flagged in the database (`is_quality_filtered`, with the
reason in `quality_filter_reasons`) and left out of `train_set.xyz`/`test_set.xyz`,
training and test metrics. Exempt structures are counted in the filter's log line.

The flags are recomputed every loop, so loosening or removing a filter brings the
structures back in the next loop, and removing an exemption filters them again.

## Related settings

These settings also control which labels are kept, but are not filters:

- [`high_accuracy_evaluation.force_ceiling`](../reference/configuration/high_accuracy_evaluation.md#force_ceiling)
  (default `100.0` eV/Å) controls how far AL-generated structures are relaxed before
  their DFT labels are kept.
- [`high_accuracy_evaluation.spin_polarisation`](../reference/configuration/high_accuracy_evaluation.md#spin_polarisation)
  decides which structures are computed spin-polarised.
