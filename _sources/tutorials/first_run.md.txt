# Run your first active-learning loop

This tutorial takes you from an empty directory to a running active-learning
workflow for carbon and oxygen. It uses a cold start: ALomancy builds and labels its
own starting dataset, then runs ten loops of training, MD exploration, selection and
DFT labelling.

You need:

- ALomancy installed with the MACE backend (see [Install ALomancy](../how-to/install.md));
- an ssh login to an HPC system with Slurm, a GPU partition for training and MD, and
  Quantum ESPRESSO on a CPU partition;
- a [Materials Project API key](../how-to/install.md#set-your-materials-project-api-key),
  because the starting dataset includes Materials Project structures.

## Register your HPC system

ALomancy needs to know, once per machine, how to submit jobs to your cluster. The
`alomancy add-hpc` wizard asks for the scheduler, partitions, memory, how to
activate Python there and how many jobs may run at once, then installs ALomancy on
the cluster:

```console
$ alomancy add-hpc
$ alomancy list-hpc
```

Run the wizard twice, to make two {term}`HPC profiles <HPC profile>`: `my_gpu_hpc`
for a GPU partition and `my_cpu_hpc` for a CPU partition. The config below refers to
them by these names. [Set up an HPC system](../how-to/set_up_an_hpc.md) walks
through the wizard's questions.

## Write the config

Save this as `config.yaml` in a new directory. It's also in the repository as
`examples/configs/committee_mace_cold_start.yaml`.

```{literalinclude} ../../examples/configs/committee_mace_cold_start.yaml
:language: yaml
```

Each section configures one phase of the run, and every setting you leave out takes
its default:

- **`general`** sets the run as a whole: the active-learning strategy
  (`committee_uncertainty`), the elements, ten loops, and 50 structures labelled per
  loop. `dataset_kwargs` chooses which structures form the test set. See [General
  settings](../reference/configuration/general.md).
- **`initialization`** builds the starting dataset: isolated atoms, dimers, trimers,
  50 amorphous cells and Materials Project structures, all labelled with DFT. See
  [Initialization settings](../reference/configuration/initialization.md).
- **`training`** trains a committee of three MACE models on a GPU, with an epoch count
  scaled to the size of the training set. See [Training
  settings](../reference/configuration/training.md).
- **`structure_generation`** runs MD at 800 K with the best model from 10 starting
  structures, and keeps 500 snapshots as candidates. See [Structure generation
  settings](../reference/configuration/structure_generation.md).
- **`high_accuracy_evaluation`** labels the selected structures with Quantum
  ESPRESSO. Structures whose largest force is above `force_ceiling` are relaxed
  first, so DFT time isn't spent on structures the training filter would discard.
  See [High-accuracy evaluation
  settings](../reference/configuration/high_accuracy_evaluation.md).

Each section's `hpc:` names the profile it runs on, and `max_time` is the walltime of
each of its jobs.

```{tip}
Name the modules (`trainer`, `generator`, `evaluator`) and HPC profiles in every
config, even where the default would do. The run then doesn't depend on defaults
that may change, and the config records what the run did.
```

## Start the run

```console
$ alomancy run config.yaml
```

The terminal shows a live panel of the run and its remote jobs. The first time, the
`initialization` phase labels the starting dataset, which can take a few hours
depending on your queue. Then each loop:

1. trains three MACE models, and keeps the one with the lowest validation error as
   the best model;
2. runs MD with the best model and collects 500 candidate structures;
3. predicts forces on every candidate with all three models, and selects the 50
   where they disagree most;
4. labels those 50 with Quantum ESPRESSO and adds them to the training set.

## Look at the results

Everything is written under `results/` in the run's directory:

- `results/reports/al_loop_<n>/report.md`: a report per loop, with error trends,
  dataset composition, DFT statistics and a list of issues with suggested fixes (see
  [Loop reports](../reference/reports.md));
- `results/best_model/`: the latest loop's best model, with its errors;
- `results/global_database/`: every labelled structure.

## Stop and restart

Stop the run at any time with Ctrl-C, or with `alomancy cancel` in the run's
directory, which also cancels its queued HPC jobs. To continue, run the same command
again:

```console
$ alomancy run config.yaml
```

The run picks up where it left off, down to the step within a loop: finished
training, MD and DFT are not repeated. See [Monitor and stop a
run](../how-to/monitor_and_stop_a_run.md).

## Next steps

- Change the MLIP, the generator, the DFT code or the selection strategy with one
  line each: [Swap any stage of the workflow](../how-to/swap_modules.md).
- Start from DFT data you already have instead of a cold start: [Start from existing
  data](../how-to/start_from_existing_data.md).
- See a smaller, single-element run: [Train a bulk metal from a cold
  start](bulk_metal_cold_start.md).
- Learn what happens inside a loop: [How ALomancy
  works](../explanation/how_alomancy_works.md).
