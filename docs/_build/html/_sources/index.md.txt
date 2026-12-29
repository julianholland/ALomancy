# ALomancy

ALomancy runs active learning for machine-learned interatomic potentials (MLIPs): it
trains a model, explores new structures with it, picks the ones worth labelling,
labels them with DFT on your HPC system, and repeats. You describe the whole run in
one YAML config.

```console
$ pip install 'alomancy[mace]'
$ alomancy add-hpc          # once per HPC system
$ alomancy run config.yaml
```

New to ALomancy? Start with [Run your first active-learning
loop](tutorials/first_run.md). It walks through a complete config and what a run
does with it.

## Find your way around

| You want to | Go to |
|---|---|
| Learn by running a complete example | [Tutorials](#tutorials) |
| Do one specific thing: use VASP, start from your own data, fine-tune a foundation model | [How-to guides](#how-to-guides) |
| Look up a setting, a command or a report section | [Configuration reference](reference/configuration/index.md), [command-line reference](reference/cli.md), [loop reports](reference/reports.md) |
| Understand how a run works and why | [How ALomancy works](explanation/how_alomancy_works.md) |
| See what changed in a release | [Changelog](reference/changelog.md) |

The source code, issues and tested example configs are on
[GitHub](https://github.com/julianholland/ALomancy).

## Tutorials

```{toctree}
:maxdepth: 2
:caption: Tutorials

tutorials/first_run
tutorials/bulk_metal_cold_start
tutorials/explore_with_ezga
tutorials/molecules_on_surfaces
```

## How-to guides

```{toctree}
:maxdepth: 2
:caption: How-to guides

how-to/install
how-to/set_up_an_hpc
how-to/swap_modules
how-to/start_from_existing_data
how-to/monitor_and_stop_a_run
how-to/fix_common_errors
how-to/label_with_vasp
how-to/label_with_fhi_aims
how-to/label_with_orca
how-to/fine_tune_a_foundation_model
how-to/filter_training_data
how-to/validate_external_properties
how-to/add_surfaces
how-to/read_model_predictions
how-to/curate_formation_energies
how-to/customise_report_suggestions
how-to/write_a_workflow
how-to/add_an_mlip_trainer
```

## Reference

```{toctree}
:maxdepth: 2
:caption: Reference

reference/configuration/index
reference/cli
reference/modules
reference/reports
reference/glossary
reference/deprecations
reference/changelog
reference/api/index
```

## Explanation

```{toctree}
:maxdepth: 2
:caption: Explanation

explanation/how_alomancy_works
explanation/train_test_split
```

## Contributing

```{toctree}
:maxdepth: 2
:caption: Contributing

contributing/index
contributing/writing_docs
```
