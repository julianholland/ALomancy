# Modules

The modules a config can choose, by the key that chooses them. To change one, see
[Swap any stage of the workflow](../how-to/swap_modules.md).

| Stage | Config key | Options |
|---|---|---|
| Active-learning strategy | `general.al_workflow` | `committee_uncertainty` (default), `random_selection`, `novelty_selection` |
| MLIP trainer | `training.trainer` | `mace` (default), `sevennet` |
| Model engine | `training.engine` | `ase` (default), `torchsim`, `lammps` (MD only) |
| Structure generation | `structure_generation.generator` | `md` (default), `ezga` |
| Labelling | `high_accuracy_evaluation.evaluator` | `qe` (default), `vasp`, `aims`, `orca` |
| Starting data | `general.start_from` | none (cold start), `xyz`, `train_xyz` + `test_xyz`, `database` |
| Starting structures | `initialization.<type>_kwargs` | isolated atoms, dimers, trimers, amorphous cells, Materials Project structures, crystal structures, molecules, stretched, compressed and rattled copies of target structures |

## Active-learning strategies

`committee_uncertainty`
: Trains a committee of models (three by default) and selects the candidates with
  the largest disagreement in predicted forces.

`random_selection`
: Trains one model and selects candidates uniformly at random, seeded for
  reproducibility. A baseline to compare the other strategies with.

`novelty_selection`
: Trains one model and selects the candidates furthest, in a structural descriptor
  space, from each other and from every structure already in the database.

## Trainers

`mace`
: MACE committees with stage-two (SWA) models, an energy-only or energy and stress
  loss, an epoch count that scales with the dataset, and fine-tuning of foundation
  models. See [Training settings](configuration/training.md) and [Fine-tune a MACE
  foundation model](../how-to/fine_tune_a_foundation_model.md).

`sevennet`
: SevenNet's own `model`, `train` and `data` settings, with the same evaluation,
  best-model selection and plots as MACE.

## Engines

`ase`
: Runs the trained model through ASE, one structure at a time.

`torchsim`
: Runs prediction, evaluation, relaxation and MD with torch-sim, many structures per
  model call, with all of a loop's MD in one GPU job. Needs the `torchsim` extra.

`lammps`
: Runs MD in LAMMPS through its ML-IAP interface; everything else stays on ASE. Set it
  up with `alomancy setup-lammps`.

## Generators

`md`
: Langevin MD at constant volume (NVT) or constant pressure (NPT, variable cell),
  with reproducible seeds per run and optional full trajectories.

`ezga`
: A genetic-algorithm structure search (mutations such as rattle, strain, add and
  remove), with optional HiSE supercell escalation. See [Explore structures with
  EZGA and HiSE](../tutorials/explore_with_ezga.md).

## Evaluators

`qe`
: Quantum ESPRESSO: single points, or geometry optimisation above a force ceiling.

`vasp`
: VASP, with the same single-point and relaxation logic. See [Label structures with
  VASP](../how-to/label_with_vasp.md).

`aims`
: FHI-aims, all-electron. See [Label structures with
  FHI-aims](../how-to/label_with_fhi_aims.md).

`orca`
: ORCA, for molecules and clusters (no periodic cells). See [Label structures with
  ORCA](../how-to/label_with_orca.md).
