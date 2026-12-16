# Training settings

The `training` section trains the interatomic potential(s) the workflow needs and
picks the engine that runs them. This page describes each of its keys.

The workflow decides how many models are trained: a committee for
`committee_uncertainty` (see
[`general.committee_uncertainty_kwargs`](general.md#committee_uncertainty_kwargs)),
one model for `random_selection` and `novelty_selection`. Complete, tested configs for
each workflow and backend are in `examples/configs/`.

## `trainer`

Selects the registered `mlip_trainer` backend:

- `"mace"` (default);
- `"sevennet"`: requires `sevenn` on the training nodes.

MACE and SevenNet can't share one environment, so each needs its own venv (see
[Set up an HPC system](../../how-to/set_up_an_hpc.md#mlip-backends-and-extras)).

## `mace_kwargs` and `sevennet_kwargs`

Backend-specific settings go under the selected trainer's own block:

- `mace_kwargs`: MACE's training settings, such as `max_num_epochs`, `batch_size`,
  `lr` and `foundation_model` (below).
- `sevennet_kwargs`: SevenNet's own `model`, `train` and `data` input sections.

Settings for the trainer you didn't select are reported at start-up and ignored.

### Fine-tuning a foundation model

Instead of training each committee member from scratch, MACE can fine-tune a
pretrained foundation model on the run's DFT data. Set `foundation_model` to
`"small"`, `"medium"`, `"large"` (MACE-MP, downloaded and cached by MACE) or a path to
a `.model` file. The task is walked through in
[Fine-tune a MACE foundation model](../../how-to/fine_tune_a_foundation_model.md).

**Naive fine-tuning (the default).** With a foundation model and no replay data,
ALomancy switches to the settings recommended for a naive fine-tune (Tompa et al.,
arXiv:2606.12704, 2026). They replace the from-scratch defaults:

| Setting | Fine-tune | From scratch |
|---|---|---|
| `lr` | 1e-3 | 1e-2 |
| `ema` / `ema_decay` | true / 0.999 | off |
| `clip_grad` | 1.0 | 10.0 |
| `weight_decay` | 0 | 5e-7 |
| `energy_weight` / `forces_weight` | 10 / 10 | 1 / 10 |
| stage two (SWA) | same weights and `lr` as stage one | 1000 / 100 |

Any of these can be overridden in `mace_kwargs`, and the start-up config summary shows
the resolved values. A force-then-energy schedule in stage two can destabilise a
fine-tune, so stage two keeps the stage-one weights and learning rate unless you set
`swa_energy_weight`, `swa_forces_weight` or `swa_lr` yourself.

**Isolated-atom reference energies.** The fine-tune uses the DFT energies of the
isolated atoms as its reference energies, as a from-scratch fit does (see
[`high_accuracy_evaluation.spin_polarisation`](high_accuracy_evaluation.md#spin_polarisation)).

**Multihead (replay) fine-tuning** is opt-in:

- `multiheads_finetuning: true` (MACE-MP models), or
- `pt_train_file`: `"mp"`, `"omat"`, `"matpes_pbe"`, `"matpes_r2scan"` or a replay
  `.xyz`; required for any other foundation model.

MACE then trains a second head on replay data so the model stays close to the
foundation's coverage. Its elements come from `general.elements`, and dynamic epochs
count the replay structures (breakdown in `resolved_mace_epochs.json`). MACE uses its
own multihead learning rate (1e-4) and EMA decay (0.99999). A non-MACE-MP foundation
without `pt_train_file` logs `multihead_finetuning_disabled` and fine-tunes a single
head.

## `engine`

Which engine runs the trained model: `"ase"` (default), `"torchsim"` or `"lammps"`.

### `"torchsim"`

Runs the trained model with [torch-sim](https://github.com/TorchSim/torch-sim) instead
of ASE. Committee predictions, fit evaluation, MLIP relaxation and MD then handle many
structures per model call, and all MD runs of a loop go to one GPU job.

- Works with both trainers.
- Needs Python ≥ 3.12 and the `torchsim` extra (`pip install 'alomancy[torchsim]'`),
  on the HPC too.
- Results match the ASE engine (MACE exactly, SevenNet to float32 precision). MD
  trajectories differ in their random numbers, and NPT keeps the cell from shearing
  (see `docs/architecture/structure_generation.md` in the repository).

### `"lammps"`

Runs only the MD in LAMMPS through ML-IAP (MACE and SevenNet); prediction, evaluation
and relaxation stay on ASE. As with ASE, it runs one GPU job per seed.

- Run `alomancy setup-lammps <profile>` first for the `structure_generation` profile.
  It checks (or helps build) a LAMMPS with KOKKOS, PYTHON and ML-IAP there.
- LAMMPS takes the same
  [`structure_generation.md_kwargs`](structure_generation.md#md_kwargs) as ASE (no
  LAMMPS commands of its own).
- A complete config is `examples/configs/committee_mace_lammps.yaml`.

## `torchsim_kwargs`

Settings for `engine: "torchsim"`:

- `max_atoms_per_batch`: atoms per model call, such as `2048`
  (`torchsim_kwargs: {max_atoms_per_batch: 2048}`). Raise it on large GPUs.

## `lammps_kwargs`

Settings for `engine: "lammps"`:

- `cueq: true`: uses cuEquivariance kernels when the cluster's venv has them.
