# Fine-tune a MACE foundation model

This page shows how to fine-tune a pretrained MACE foundation model on a run's DFT
data instead of training each committee member from scratch. A fine-tuned model is
usable after the first loop and needs far less data.

## Choose a foundation model

Set [`training.mace_kwargs.foundation_model`](../reference/configuration/training.md#fine-tuning-a-foundation-model)
to:

- `"small"`, `"medium"` or `"large"`: MACE-MP, downloaded and cached by MACE; or
- a path to a `.model` file.

## Choose naive or multihead fine-tuning

- **Naive fine-tuning** is the default. With a foundation model and no replay data,
  ALomancy switches to the recommended fine-tune settings (learning rate, EMA, loss
  weights); the table of these is under
  [Fine-tuning a foundation model](../reference/configuration/training.md#fine-tuning-a-foundation-model).
- **Multihead (replay) fine-tuning** is opt-in: set `multiheads_finetuning: true`
  (MACE-MP models) or a `pt_train_file` (required for any other foundation model).
  MACE then trains a second head on replay data, so the model stays close to the
  foundation's coverage.

## Write the config

The config below fine-tunes MACE-MP medium for Cu-O with QE labels and a 3-model
committee (also `examples/configs/finetune_mace_foundation.yaml`):

```yaml
general:
  al_workflow: "committee_uncertainty"
  elements: ["Cu", "O"]
  num_of_al_loops: 5
  num_of_structures_per_loop: 50
  verbose: 1
  dataset_kwargs:
    target_config_types: ["init_MP", "init_rattle"]
    test_ratio: 0.1
  committee_uncertainty_kwargs:
    num_of_models_in_committee: 3

initialization:
  max_time: "2H"
  hpc: "my_cpu_hpc"
  mp_kwargs:
    max_num_of_atoms: 20
  rattle_target_structures:
    enabled: true
    num_of_rattled_per_target: 5

training:
  trainer: "mace"
  max_time: "3H"
  hpc: "my_gpu_hpc"
  mace_kwargs:
    foundation_model: "medium"       # small / medium / large, or a .model path
    max_num_epochs: "dynamic"
    batch_size: 8
    # Naive fine-tuning defaults, shown for clarity; delete or change any.
    lr: 1.0e-3
    ema: true
    ema_decay: 0.999
    energy_weight: 10
    forces_weight: 10
    # Multihead replay instead (keeps the foundation's own head anchored):
    # multiheads_finetuning: true
    # pt_train_file: "mp"            # needed for a foundation other than small/medium/large

structure_generation:
  generator: "md"
  num_of_structures_to_generate: 500
  max_time: "10H"
  hpc: "my_gpu_hpc"
  md_kwargs:
    steps: 20000
    temperature: 800
    structure_selection_kwargs:
      num_of_md_starts: 10

high_accuracy_evaluation:
  evaluator: "qe"
  spin_polarisation: "essential"     # the default: isolated atoms, dimers, trimers
  max_time: "30m"
  max_go_time: "4H"
  force_ceiling: 100.0
  hpc: "my_cpu_hpc"
```

The fine-tune uses the DFT energies of the isolated atoms as its reference energies,
as a from-scratch fit does. Isolated atoms, dimers and trimers are labelled
spin-polarised by default
([`high_accuracy_evaluation.spin_polarisation: "essential"`](../reference/configuration/high_accuracy_evaluation.md#spin_polarisation)):
a spin-restricted free atom sits about 1 eV too high, and that offset reaches every
structure's energy per atom.

## Check the fine-tune

The MACE log in each `fit_<i>/` prints `Using foundation model ... as initial
checkpoint`, the learning rate and the loss weights. The loss in the first epoch
shows how far the foundation starts from your labels.

## Things to watch

- **Committee diversity**: every member starts from the same foundation weights and
  differs only by its seed (`general.seed` + fit index) and the data order. If the
  committee disagrees too little to rank candidates, raise
  [`num_of_models_in_committee`](../reference/configuration/general.md#committee_uncertainty_kwargs)
  or `lr`.
- **Level of theory**: MACE-MP was trained on PBE/PBE+U. Fine-tuning to another
  functional works, but needs more data before the energy scale settles.
