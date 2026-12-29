# How ALomancy works

This page explains what happens during a run: the phases of a loop, how the modules
fit together, how restarts work, and what a run leaves behind. Read it to understand
a run's behaviour; to set it up, start with [Run your first active-learning
loop](../tutorials/first_run.md).

## The active-learning loop

A machine-learned interatomic potential is only as good as its training data, and
labelling data with DFT is expensive. {term}`Active learning` spends that DFT budget
on the structures the current model handles worst. A run first builds a starting
dataset, then repeats one {term}`loop` per iteration:

1. **Train.** The {term}`trainer` fits one model, or a {term}`committee` of models
   from different seeds, on the current training set. The model with the lowest
   validation error becomes the {term}`best model`.
2. **Generate.** The {term}`generator` uses the best model to make
   {term}`candidates <candidate>`: snapshots from MD runs, or offspring of a genetic
   algorithm. With `structure_generation.mlip_relaxation`, the candidates are relaxed
   with the model first.
3. **Select.** The {term}`workflow` picks `general.num_of_structures_per_loop`
   candidates to label. `committee_uncertainty` picks those the committee disagrees
   on most, `novelty_selection` those least like each other and the existing data,
   and `random_selection` picks at random.
4. **Label.** The {term}`evaluator` computes reference energies, forces and, where
   available, stresses for the selected structures on the HPC system. Structures far
   from equilibrium are relaxed first (see [Relaxation before
   labelling](#relaxation-before-labelling)).
5. **Grow the dataset.** The labelled structures go into the {term}`global
   database`, and into the training or test set (see [How the train/test split is
   built](train_test_split.md)).

After the last loop, a final training run fits models on everything, so the last
loop's labels reach a model too.

The figure follows one run from the user's input to the final model: bromobenzene
on Pd surfaces, explored with the EZGA genetic algorithm. The walkthrough is
[Explore molecules on a metal surface with
EZGA](../tutorials/molecules_on_surfaces.md).

![A workflow: the user input (bulk element Pd, molecule bromobenzene, target structures adsorbates on a slab) gives ten initial structures (an isolated Br atom, a Pd–Br dimer, a C–H–Br trimer, fcc Pd bulk, bcc Pd, a stretched and a rattled Pd cell, a Pd(111) slab, a bromobenzene molecule and a bromobenzene pair), which feed the initial training set, labelled with DFT. A loop follows: train an MLIP committee, with or without foundation-model fine-tuning, and check whether it has converged; if it has, it is the final model; if not, EZGA's mutations give candidates such as a Pd(111) slab with vacancies, an adatom and a bromobenzene, the high-SD structures are kept, DFT labels them, and the committee is trained again.](../_static/surface_adsorbates/workflow.png)

ALomancy doesn't judge convergence itself: a run stops after
`general.num_of_al_loops` loops. You decide from the test errors and committee SD in
the [report](../reference/reports.md) whether to stop or add loops (see [Monitor and
stop a run](../how-to/monitor_and_stop_a_run.md)).

## Modules are chosen by name

Each stage is a module chosen in the config: `training.trainer`,
`structure_generation.generator`, `high_accuracy_evaluation.evaluator`, and the
workflow itself with `general.al_workflow`. The workflow only orders the steps; the
modules do the work, and they don't depend on each other. That is why any one of
them can be [swapped with one line](../how-to/swap_modules.md), and why a new MLIP or
DFT code works with every workflow (see [Add an MLIP
trainer](../how-to/add_an_mlip_trainer.md)).

## The starting dataset

`general.start_from` decides where the first structures come from: a pair of train
and test xyz files, a single xyz file, a former ALomancy database, or nothing (a
{term}`cold start`). In every mode, ALomancy then:

1. imports the starting data into the global database;
2. generates only the starting structures still missing: isolated atoms, dimers,
   trimers, amorphous cells, Materials Project and other crystal structures,
   stretched and rattled copies, surface slabs, and molecules and molecular
   clusters, each block if it is switched on;
3. labels them;
4. builds the train/test split from the database.

See [Start from existing data](../how-to/start_from_existing_data.md) and
[Initialization settings](../reference/configuration/initialization.md).

## Relaxation before labelling

Candidates from MD at high temperature, or from an early, poor model, can have huge
forces. The training filter (`general.train_filter.max_force`) would discard them,
so labelling them as they are wastes DFT time. Instead, the evaluator relaxes every
candidate whose largest force is above `high_accuracy_evaluation.force_ceiling`
until it is below it, and labels the relaxed structure. The starting frame of each
relaxation is kept too, since it is a full DFT calculation.

## Remote jobs

Every remote step (training, MD, DFT) is submitted to the HPC system named by its
section's `hpc:` {term}`HPC profile`, through
[ExPyRe](https://github.com/libAtoms/ExPyRe). The profile caps how many jobs run at
once, and transient connection or copy failures are retried instead of losing the
job. Each run keeps its own job state, so several runs can share a machine.

## Restarts

Every step writes a marker file when it finishes, and checks for its outputs before
submitting anything. So a crashed, cancelled or stopped run resumes where it left
off when you run the same command again: finished training, MD and DFT are reused,
down to the step within a loop. A job still queued or running on the HPC system is
reconnected to rather than submitted again.

This is also why `general.num_of_al_loops` is the total number of loops in
`results/`, not the number a run adds: raising it continues the run from its last
loop.

## What a run leaves behind

Everything is written under `results/`:

- **A report per loop** (`results/reports/al_loop_<n>/report.md`): error trends,
  dataset composition, DFT statistics, a section per module, and a list of issues
  with suggested fixes. Rebuild them at any time with `alomancy report`. See [Loop
  reports](../reference/reports.md).
- **Plots**: parity plots per committee member, error per loop, training curves and
  a timing breakdown of every phase.
- **The latest best model** in `results/best_model/` (`ALomancy_best_model.model`
  for MACE, `.pth` for SevenNet), with its metadata and errors.
- **One database** of every labelled structure, `results/global_database/`.
  Near-duplicates and low-quality structures are flagged rather than deleted, so any
  filter can be loosened later.
- **The config the run used**, with its HPC profiles resolved, as
  `results/run_config.yaml`. `alomancy report` reads it to rebuild reports.
