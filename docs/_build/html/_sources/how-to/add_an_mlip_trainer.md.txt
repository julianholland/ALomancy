# Add an MLIP trainer

This guide shows how to add a new MLIP backend to ALomancy as a trainer, and how
other pluggable modules (generators, evaluators, initialisers) are registered. It
is for contributors who want ALomancy to train a model it doesn't support yet.

## How modules are picked

Users never pick a workflow class in Python. `ALomancy(config)` builds the
skeleton named by `general.al_workflow` (to write a new one, see
[Write a workflow](write_a_workflow.md)). Each pluggable category
(`mlip_trainer`, `structure_generator`, `dft_evaluator`, `initialiser`) is a
module registered against a name in
[`src/alomancy/registry.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/registry.py),
resolved lazily from the config at runtime: `training.trainer`,
`structure_generation.generator` and `high_accuracy_evaluation.evaluator`. These
keys are described in the [training](../reference/configuration/training.md),
[structure generation](../reference/configuration/structure_generation.md) and
[high-accuracy evaluation](../reference/configuration/high_accuracy_evaluation.md)
settings references.

Trainers are separate from workflows: any workflow trains through
`train_models`, which runs whichever trainer `training.trainer` names.

## Write the trainer class

A trainer subclasses {class}`~alomancy.mlip.base.ALomancyTrainer`
([`src/alomancy/mlip/base.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/mlip/base.py)),
declares the packages it needs, and implements three methods: `fit`, `model_path`
and `get_calculator`. Evaluation, restart checks, isolated-atom energies and
clean-up are inherited.

The example below is a sketch for a made-up backend, `my_mlip`. The real trainers,
[`mlip/mace/trainer.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/mlip/mace/trainer.py)
and
[`mlip/sevennet/trainer.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/mlip/sevennet/trainer.py),
show complete versions.

```python
# my_package/trainer.py
from pathlib import Path

from alomancy.mlip.base import ALomancyTrainer


class MyTrainer(ALomancyTrainer):
    NAME = "my_mlip"  # training.trainer value
    REQUIRES = ("my_mlip",)  # packages checked at construction
    INSTALL_EXTRA = None  # the alomancy extra that installs them, if any
    KWARGS_KEY = "my_mlip_kwargs"  # its settings: training.my_mlip_kwargs
    KWARGS_DEFAULTS = {"epochs": 100, "batch_size": 8}
    # The backend's own setting for per-element isolated-atom energies.
    # ALomancy fills it from the database's IsolatedAtom energies unless the
    # user sets it; None if the backend doesn't use them.
    ISOLATED_ATOM_ENERGIES_KWARG = "atomic_energies"

    def model_path(self, fit_dir: Path) -> Path:
        return Path(fit_dir) / f"{self.name}_my_mlip.pt"

    def get_calculator(self, model_path, *, device=None):
        from my_mlip import MyCalculator

        return MyCalculator(str(model_path), device=device or "cpu")

    def fit(
        self,
        train_path,
        valid_path,
        test_path,
        seed,
        fit_dir,
        *,
        isolated_atom_energies,
        elements=None,
    ):
        from my_mlip import train

        train(
            train_path,
            valid_path,
            out=self.model_path(fit_dir),
            seed=seed,
            atomic_energies=isolated_atom_energies,
            **self.kwargs,
        )
        return self.model_path(fit_dir)  # or None if no model was produced
```

## Register the trainer

Register it in
[`src/alomancy/registry.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/registry.py):

```python
register(
    "mlip_trainer",
    "my_mlip",
    "my_package.trainer",
    trainer_class="MyTrainer",
)
```

## Follow the trainer contract

- **`train` (inherited) is the same for every backend:** split paths and a seed in, the
  model's path (or `None`) out. Metrics are read back from the
  `evaluation_metrics.json` that `evaluate()` writes, never returned.
- **Override only what differs:**
  - `format_isolated_atom_energies`: MACE converts the dict to its own string
  - `deployable_model_path`: what `results/best_model/` gets; MACE uses its
    compiled model
  - `cleanup_paths`: files to delete after a fit
  - `report_section`: the loop report
- **`get_calculator` is how every other part of ALomancy uses your model**:
  evaluation, committee prediction and structure generation. Generators get a
  {class}`~alomancy.mlip.base.CalculatorSpec` (trainer name, config, model path)
  and call `spec.build()` on the HPC node, so MD and EZGA work with any
  registered trainer without changes.

```{warning}
Training runs remotely through the module-level `run_training`, which builds the
trainer on the HPC node from its registry name. Changes to a trainer need
`alomancy upgrade-hpc` before the next run.
```

## Add another kind of backend

A backend of another category is a module that provides the category's entry
points, registered in `registry.py`:

- **Generators and the initialiser** provide `output_paths(config, *, base_name,
  name, ...)` and `read_existing_result(config, *, base_name, name, ...)`, for the
  restart checks, plus their worker function (`generate`).
- **Evaluators** must name every entry point in `REQUIRED_ENTRY_POINTS` in
  `registry.py`, or `register` raises: `sp`, `go`, `max_output_dir_len`,
  `supports_periodic`, `supports_non_periodic`, `max_num_of_atoms`,
  `level_of_theory` and `resolve_effective_kwargs`.
- **Trainers** are a class, as above; `output_paths`, `read_existing_result` and
  `train` are methods of {class}`~alomancy.mlip.base.ALomancyTrainer`.

Follow the pattern of an existing module:

- MLIP trainers under `mlip/`: for example
  [`mlip/mace/trainer.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/mlip/mace/trainer.py)
- Structure generators under `structure_generation/`:
  [`structure_generation/md/md_wfl.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/structure_generation/md/md_wfl.py),
  [`structure_generation/ezga/generate_structures.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/structure_generation/ezga/generate_structures.py)
- Evaluators under `high_accuracy_evaluation/dft/`
  ([`run_qe.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/high_accuracy_evaluation/dft/run_qe.py),
  [`run_vasp.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/high_accuracy_evaluation/dft/run_vasp.py))
  and `high_accuracy_evaluation/orca/`
  ([`run_orca.py`](https://github.com/julianholland/ALomancy/blob/master/src/alomancy/high_accuracy_evaluation/orca/run_orca.py))

A new evaluator's checklist (periodicity, parallel model, level of theory, atom
cap) is in the contributor notes,
[`docs/architecture/high_accuracy_evaluation.md`](https://github.com/julianholland/ALomancy/blob/master/docs/architecture/high_accuracy_evaluation.md).
