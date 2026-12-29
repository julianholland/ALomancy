# Swap any stage of the workflow

Every stage of a run is a module chosen by name, so changing the MLIP, the way
candidates are made, the DFT code or the selection strategy is a one-line edit to the
config. Each change below is an edit to the config in [Run your first
active-learning loop](../tutorials/first_run.md); nothing else needs to change.
[Modules](../reference/modules.md) lists every option.

## Use a different MLIP

Train SevenNet instead of MACE. SevenNet needs its own environment, locally and on
the HPC system (see [Install ALomancy](install.md)):

```yaml
training:
  trainer: "sevennet"
```

## Explore with a genetic algorithm

Search for candidates with EZGA instead of MD:

```yaml
structure_generation:
  generator: "ezga"
  ezga_kwargs:            # EZGA's own config; ALomancy adds the model and paths
    max_generations: 20
    multiobjective:
      size: 50            # 20 x 50 structures, at least num_of_structures_to_generate
```

[Explore structures with EZGA and HiSE](../tutorials/explore_with_ezga.md) covers
EZGA's settings.

## Run MD at constant pressure

Keep MD, but let the cell change shape and volume:

```yaml
structure_generation:
  md_kwargs:
    ensemble: "npt"
    pressure: 1.0                    # GPa
```

## Label with a different DFT code

Use VASP instead of Quantum ESPRESSO:

```yaml
high_accuracy_evaluation:
  evaluator: "vasp"
```

Each code has its own settings and HPC requirements: see [Label structures with
VASP](label_with_vasp.md), [FHI-aims](label_with_fhi_aims.md) and
[ORCA](label_with_orca.md).

## Change how structures are selected

Random selection is a baseline to measure the other strategies against. Novelty
selection picks the candidates least like each other and like the data you already
have. Both train a single model, so remove `committee_uncertainty_kwargs`:

```yaml
general:
  al_workflow: "novelty_selection"   # or "random_selection"
```

## Start from data you already have

Import your own labelled structures instead of a cold start. Imported labels are
normalised, and only the starting structures your data doesn't already cover are
generated:

```yaml
general:
  start_from:
    xyz: "my_dft_data.xyz"           # or train_xyz + test_xyz, or a former run's database
```

See [Start from existing data](start_from_existing_data.md) for every start mode.

## Set the DFT budget

Choose how many structures to label per loop, and how large a pool of candidates to
choose them from:

```yaml
general:
  num_of_structures_per_loop: 20
structure_generation:
  num_of_structures_to_generate: 400
```
