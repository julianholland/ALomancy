# Glossary

The terms the documentation uses, each defined once. Other pages link here on first
use.

```{glossary}
Active learning
  Growing a training set by letting the current model choose which new structures
  to label: train, explore, select the most useful candidates, label them, repeat.

Loop
  One active-learning iteration: train, generate candidates, select, label, add to
  the training set. Its results are in `results/al_loop_<n>/`. Set the number with
  `general.num_of_al_loops`.

Config
  The run's YAML file. Its sections are `general`, `initialization`, `training`,
  `structure_generation` and `high_accuracy_evaluation`. See the
  [configuration reference](configuration/index.md).

HPC profile
  A named entry in `~/.alomancy/hpc_config.yaml`, written by `alomancy add-hpc`:
  the HPC system, its partitions, how to activate ALomancy's environment there, how
  many jobs may run at once, and where its DFT codes are. A config section names
  the profile it runs on with `hpc:`.

Workflow
  The active-learning strategy, chosen with `general.al_workflow`:
  `committee_uncertainty`, `random_selection` or `novelty_selection`. It decides
  how candidates are selected; the modules below do the rest.

Trainer
  The module that trains the machine-learned interatomic potential (MLIP), chosen
  with `training.trainer`: `mace` or `sevennet`.

Generator
  The module that makes candidate structures with the current model, chosen with
  `structure_generation.generator`: `md` (molecular dynamics) or `ezga` (a genetic
  algorithm).

Evaluator
  The module that labels structures with a reference method, chosen with
  `high_accuracy_evaluation.evaluator`: `qe` (Quantum ESPRESSO), `vasp`, `aims`
  (FHI-aims) or `orca`.

Engine
  What runs the trained model for prediction, relaxation and MD, chosen with
  `training.engine`: `ase` (default), `torchsim`, or `lammps` (MD only).

Committee
  Several models trained on the same data from different random seeds. Under
  `committee_uncertainty`, the candidates the committee disagrees on most are
  selected.

Candidate
  A structure made by the generator in a loop, from which the workflow selects the
  ones to label. `structure_generation.num_of_structures_to_generate` sets how many.

Label
  A reference energy, force or stress, stored as `atoms.info["REF_energy"]`,
  `atoms.arrays["REF_forces"]` and `atoms.info["REF_stresses"]`. Model predictions
  use `model_*` keys instead.

Level of theory
  The method behind a label: code, functional, dispersion, basis, pseudopotentials,
  spin treatment and the other settings that change the energy. ALomancy records it
  on every label and refuses to mix labels from different codes.

config_type
  The `atoms.info["config_type"]` tag saying where a structure came from:
  `IsolatedAtom`, `init_dimer`, `init_trimer`, `init_amorphous`, `init_MP`,
  `init_stretch_compress`, `init_rattle`, or the selecting workflow's own type such
  as `high_sd`. The loop number is in `atoms.info["al_loop"]`, never in the
  config_type.

Cold start
  A run with no `general.start_from`: ALomancy builds and labels its own starting
  data in the `initialization` phase. See [Start from existing
  data](../how-to/start_from_existing_data.md) for the alternatives.

Global database
  The single database of every labelled structure, at `results/global_database/`.
  Near-duplicates and low-quality structures are flagged, never deleted.

Best model
  The committee member (or single model) with the lowest validation error in the
  latest loop, copied to `results/best_model/`. MD and EZGA run with it.

Remote reinstall
  Upgrading ALomancy on the HPC systems with `alomancy upgrade-hpc`. The changelog
  says "Remote reinstall needed" when a release changes code that runs there.
```
