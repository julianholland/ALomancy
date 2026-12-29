# Configuration reference

A config is the YAML file that defines every stage of an active-learning run. This
page shows how a config is laid out; the section pages below describe every setting,
its default and its allowed values.

## Run a config from Python

`ALomancy(config)` reads the config and builds the whole run from it:

```python
from alomancy import ALomancy

# The config picks everything: the AL skeleton (general.al_workflow) and
# every module (training.trainer, structure_generation.generator,
# high_accuracy_evaluation.evaluator). Every run setting (start_from,
# num_of_al_loops, verbose, ...) lives under the YAML's `general:` section.
ALomancy("standard_config.yaml").run()
```

## Layout of a config

A config has one section per stage of the workflow:

| Section | What it does | Reference |
|---|---|---|
| `general` | Settings shared across the whole workflow: the AL skeleton, the elements, the train/test split, filters | [General settings](general.md) |
| `initialization` | Builds the starting training and test sets on a cold start | [Initialization settings](initialization.md) |
| `training` | Trains the interatomic potential(s) | [Training settings](training.md) |
| `structure_generation` | Generates candidate structures for labelling | [Structure generation settings](structure_generation.md) |
| `high_accuracy_evaluation` | Labels the selected structures with DFT (or another reference method) | [High-accuracy evaluation settings](high_accuracy_evaluation.md) |

External property validation is set under `general`, and has its own page:
[External property validation settings](external_property_validation.md).

Each stage section (`initialization`, `training`, `structure_generation`,
`high_accuracy_evaluation`) takes two common keys:

- `hpc`: the name of an HPC profile in `~/.alomancy/hpc_config.yaml`, which says
  where the section's jobs run. See [Set up an HPC system](../../how-to/set_up_an_hpc.md).
- `max_time`: the walltime of each of the section's jobs, such as `"30m"`, `"2H"` or
  `"10H"`.

How many jobs run at once is not a section setting: it is
`max_num_of_concurrent_jobs` on the HPC profile (see
[Concurrency](high_accuracy_evaluation.md#concurrency)).

## A complete config

The config below sets every section:

```yaml
general:
  al_workflow: "committee_uncertainty"
  elements: ["H", "O"]   # atomic symbols, not atomic numbers
  num_of_structures_per_loop: 50   # structures selected for DFT each loop
  dataset_kwargs:
    target_config_types:
      - "IsolatedAtom"
      - "init_dimer"
    test_ratio: 0.1
  committee_uncertainty_kwargs:
    num_of_models_in_committee: 5

initialization:
  max_time: "2H"
  mp_kwargs:
    max_num_of_atoms: 20
    mp_max_energy_above_hull: 0.1
  dimer_kwargs:
    num_of_dimers_per_combo: 10
  trimer_kwargs:
    num_of_trimers_per_combo: 5
  amorphous_kwargs:
    num_of_amorphous_structures: 300
    num_of_atoms_per_amorphous: 20
  stretch_compress_targets_kwargs:
    num_of_stretch_compress_per_target: 5
  hpc: 'my_hpc'

training:
  trainer: "mace"
  max_time: "5H"
  hpc: 'my_gpu_hpc'

structure_generation:
  generator: "md"   # "md" (default) or "ezga"
  num_of_structures_to_generate: 500   # candidate pool; default 10x per loop
  max_time: "10H"
  hpc: 'my_gpu_hpc'

high_accuracy_evaluation:
  evaluator: "qe"   # "qe" (default) or "vasp"
  max_time: "30m"
  hpc: 'my_cpu_hpc'   # concurrency is set on the HPC profile (max_num_of_concurrent_jobs)
```

Complete, tested configs for each workflow and backend are in `examples/configs/`.

## Section pages

```{toctree}
:maxdepth: 1

general
initialization
training
structure_generation
high_accuracy_evaluation
external_property_validation
```
