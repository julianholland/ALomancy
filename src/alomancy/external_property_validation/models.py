"""Which trained models the external property validation computes the QoIs
with: the deployed best model and, for the committee spread,
every fit of the loop it came from. Only CalculatorSpecs are built here;
the runner loads one model at a time with ``spec.build(device)``."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from alomancy.mlip.base import CalculatorSpec, get_trainer

logger = logging.getLogger(__name__)

_BEST_MODEL_DIR = "best_model"
_METADATA_FILE = "model_metadata.json"
# Fewer fits than this give no meaningful spread.
_MIN_COMMITTEE = 2


@dataclass(frozen=True)
class ValidationModel:
    """One model to validate. *label* names it in results and plots
    ("best", "fit_0", ...)."""

    label: str
    spec: CalculatorSpec
    is_best: bool


def validation_models(
    results_dir: Path,
    trainer: str,
    training_config: dict,
    *,
    committee: bool,
) -> list[ValidationModel]:
    """The models to validate: the deployed best model
    (results/best_model/), then, if *committee*, every fit of the loop it
    came from (results/al_loop_<n>/training/fit_<i>/). The best model is
    also one of those fits; it is listed once as "best" and once as its
    fit, so the committee spread is over the N fits, none counted twice.

    Raises FileNotFoundError when there is no best model yet. A fit without
    a model is left out with a warning; with fewer than two fits left, only
    the best model is returned (with a warning)."""
    results_dir = Path(results_dir)
    metadata_path = results_dir / _BEST_MODEL_DIR / _METADATA_FILE
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"No best model to validate: {metadata_path} does not exist "
            "(validation runs after a successful training)."
        )
    metadata = json.loads(metadata_path.read_text())

    # The fit's file name is the backend's (MACE compiled .model, SevenNet
    # .pth): ask the trainer, as _update_best_model does.
    trainer_obj = get_trainer(trainer, training_config)
    training_dir = results_dir / f"al_loop_{metadata['al_loop']}" / "training"
    # best_model/ holds a copy of the best fit's model. The fit's own file is
    # used when it's there: the validation runs as a remote job in the
    # background, and the next loop's training replaces best_model/.
    best_path = results_dir / _BEST_MODEL_DIR / metadata["model_file"]
    if metadata.get("fit_idx") is not None:
        fit_model = trainer_obj.deployable_model_path(
            training_dir / f"fit_{metadata['fit_idx']}"
        )
        if fit_model is not None and Path(fit_model).is_file():
            best_path = Path(fit_model)
    best = ValidationModel(
        label="best",
        spec=CalculatorSpec(trainer, training_config, str(best_path)),
        is_best=True,
    )
    if not committee:
        return [best]

    fit_dirs = sorted(
        (p for p in training_dir.glob("fit_*") if p.is_dir()),
        key=_fit_index,  # numeric: fit_10 after fit_9, not after fit_1
    )

    fits = []
    for fit_dir in fit_dirs:
        model_path = trainer_obj.deployable_model_path(fit_dir)
        if model_path is None:
            logger.warning(
                "external property validation: %s has no model; left out of the committee.",
                fit_dir,
                extra={
                    "event": "external_property_validation_fit_missing",
                    "data": {"fit": fit_dir.name},
                },
            )
            continue
        fits.append(
            ValidationModel(
                label=fit_dir.name,
                spec=CalculatorSpec(trainer, training_config, str(model_path)),
                is_best=False,
            )
        )

    if len(fits) < _MIN_COMMITTEE:
        logger.warning(
            "external property validation: committee_uncertainty needs at least %d fits, found "
            "%d in %s; validating the best model only.",
            _MIN_COMMITTEE,
            len(fits),
            training_dir,
            extra={
                "event": "external_property_validation_committee_too_small",
                "data": {"n_fits": len(fits)},
            },
        )
        return [best]
    return [best, *fits]


def _fit_index(fit_dir: Path) -> int:
    """3 for .../fit_3."""
    return int(fit_dir.name.rsplit("_", 1)[1])
