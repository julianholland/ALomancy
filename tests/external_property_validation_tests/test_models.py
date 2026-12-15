"""Unit tests for external_property_validation/models.py -- which models the validation
runs with (best model + committee fits), read from a results/ tree.

The trees are built in tmp_path with empty model files: validation_models
only resolves paths, it never loads a model. The MACE trainer is the real
one (it decides the fit's file name); one test builds a calculator through
a tiny EMT trainer registered for the test."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from ase.build import bulk

from alomancy import registry
from alomancy.external_property_validation.models import (
    ValidationModel,
    validation_models,
)

from . import _trainers

_TRAINING = {"trainer": "mace"}
# MaceTrainer's file names for a fit trained under the default name.
_FIT_MODEL = "training_stagetwo_compiled.model"
_BEST_FILE = "ALomancy_best_model.model"


def _results(
    tmp_path: Path,
    *,
    al_loop: int = 2,
    best_fit: int = 1,
    fits: tuple[int, ...] = (0, 1, 2, 3, 4),
    without_model: tuple[int, ...] = (),
) -> Path:
    """A results/ tree as ALomancy leaves it after training loop *al_loop*:
    best_model/ (copied from fit *best_fit*) and one directory per fit,
    with its compiled model unless the fit is in *without_model*."""
    results = tmp_path / "results"
    best_dir = results / "best_model"
    best_dir.mkdir(parents=True)
    (best_dir / _BEST_FILE).write_bytes(b"")
    (best_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "al_loop": al_loop,
                "fit_idx": best_fit,
                "model_file": _BEST_FILE,
                "trainer": "mace",
            }
        )
    )
    training = results / f"al_loop_{al_loop}" / "training"
    for i in fits:
        fit_dir = training / f"fit_{i}"
        fit_dir.mkdir(parents=True)
        if i not in without_model:
            (fit_dir / _FIT_MODEL).write_bytes(b"")
    return results


@pytest.fixture
def warnings_seen() -> Iterator[list[str]]:
    """Warning messages logged by alomancy (caplog doesn't see them:
    propagate=False on the "alomancy" logger)."""
    messages: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                messages.append(record.getMessage())

    al_logger = logging.getLogger("alomancy")
    handler = _Collector()
    al_logger.addHandler(handler)
    try:
        yield messages
    finally:
        al_logger.removeHandler(handler)


@pytest.mark.unit
def test_best_model_only_without_committee(tmp_path):
    results = _results(tmp_path)
    models = validation_models(results, "mace", _TRAINING, committee=False)
    assert models == [
        ValidationModel(
            label="best",
            spec=models[0].spec,
            is_best=True,
        )
    ]
    # The best fit's own file: the next loop replaces best_model/, and the
    # validation runs in the background.
    expected = results / "al_loop_2" / "training" / "fit_1" / _FIT_MODEL
    assert Path(models[0].spec.model_path) == expected
    assert models[0].spec.trainer == "mace"


@pytest.mark.unit
def test_best_model_dir_is_used_when_the_fit_has_no_model(tmp_path):
    results = _results(tmp_path, best_fit=1, without_model=(1,))
    models = validation_models(results, "mace", _TRAINING, committee=False)
    assert Path(models[0].spec.model_path) == results / "best_model" / _BEST_FILE


@pytest.mark.unit
def test_committee_is_the_best_then_every_fit_of_its_loop(tmp_path):
    results = _results(tmp_path, al_loop=2)
    models = validation_models(results, "mace", _TRAINING, committee=True)

    assert [m.label for m in models] == [
        "best",
        "fit_0",
        "fit_1",
        "fit_2",
        "fit_3",
        "fit_4",
    ]
    assert [m.is_best for m in models] == [True] + [False] * 5
    for model in models[1:]:
        expected = results / "al_loop_2" / "training" / model.label / _FIT_MODEL
        assert Path(model.spec.model_path) == expected


@pytest.mark.unit
def test_best_fit_is_listed_once_among_the_fits(tmp_path):
    """The best model is fit_1 here: the committee spread must be over the
    five fits, so fit_1 appears exactly once next to "best"."""
    results = _results(tmp_path, best_fit=1)
    labels = [
        m.label for m in validation_models(results, "mace", _TRAINING, committee=True)
    ]
    assert labels.count("fit_1") == 1
    assert len(labels) == 1 + 5


@pytest.mark.unit
def test_fits_come_from_the_best_models_loop_only(tmp_path):
    """Fits of other loops (here an older al_loop_0) are never mixed in."""
    results = _results(tmp_path, al_loop=3)
    old = results / "al_loop_0" / "training" / "fit_7"
    old.mkdir(parents=True)
    (old / _FIT_MODEL).write_bytes(b"")

    models = validation_models(results, "mace", _TRAINING, committee=True)
    assert "fit_7" not in [m.label for m in models]
    assert all("al_loop_3" in m.spec.model_path for m in models[1:])


@pytest.mark.unit
def test_fits_are_in_numeric_order(tmp_path):
    results = _results(tmp_path, fits=(10, 2, 1, 9))
    labels = [
        m.label for m in validation_models(results, "mace", _TRAINING, committee=True)
    ]
    assert labels == ["best", "fit_1", "fit_2", "fit_9", "fit_10"]


@pytest.mark.unit
def test_fit_without_model_is_left_out_with_a_warning(tmp_path, warnings_seen):
    results = _results(tmp_path, without_model=(3,))
    labels = [
        m.label for m in validation_models(results, "mace", _TRAINING, committee=True)
    ]
    assert labels == ["best", "fit_0", "fit_1", "fit_2", "fit_4"]
    assert any("fit_3 has no model" in m for m in warnings_seen)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fits", "without_model"),
    [((0,), ()), ((0, 1), (1,)), ((), ())],
    ids=["one-fit", "one-left-after-skip", "no-fit"],
)
def test_too_small_committee_validates_the_best_only(
    tmp_path, warnings_seen, fits, without_model
):
    results = _results(tmp_path, fits=fits, without_model=without_model)
    models = validation_models(results, "mace", _TRAINING, committee=True)
    assert [m.label for m in models] == ["best"]
    assert any("needs at least 2 fits" in m for m in warnings_seen)


@pytest.mark.unit
def test_no_best_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="No best model to validate"):
        validation_models(tmp_path / "results", "mace", _TRAINING, committee=True)


@pytest.mark.unit
def test_results_dir_may_be_a_string(tmp_path):
    results = _results(tmp_path)
    models = validation_models(str(results), "mace", _TRAINING, committee=False)
    fit = results / "al_loop_2" / "training" / "fit_1" / _FIT_MODEL
    assert Path(models[0].spec.model_path) == fit


@pytest.mark.unit
def test_validation_model_is_immutable(tmp_path):
    model = validation_models(_results(tmp_path), "mace", _TRAINING, committee=False)[0]
    with pytest.raises(AttributeError):
        model.label = "fit_0"  # type: ignore[misc]


@pytest.mark.unit
def test_spec_builds_a_working_calculator(tmp_path, monkeypatch):
    """End to end with a backend-free trainer: the spec's build() returns
    the trainer's calculator, which evaluates a structure."""
    monkeypatch.setitem(
        registry._REGISTRY.setdefault("mlip_trainer", {}),
        "emt_test",
        {
            "module": _trainers.__name__,
            "entry_points": {"trainer_class": "EMTTrainer"},
        },
    )
    results = _results(tmp_path)
    best = validation_models(
        results, "emt_test", {"trainer": "emt_test"}, committee=False
    )[0]

    atoms = bulk("Pd", "fcc", a=3.89, cubic=True)
    atoms.calc = best.spec.build("cpu")
    assert isinstance(atoms.get_potential_energy(), float)
