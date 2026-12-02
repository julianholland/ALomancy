"""The validation: section at workflow construction
(ActiveLearningWorkflow.__init__): resolved always, checked only when
enabled, and a bad config fails at build_workflow, not hours into a run."""

import copy

import pytest
from tests.test_example_configs import (
    _README_FULL,
    _config_warnings,
    _with_inline_hpc,
)

from alomancy.core.active_learning_workflow import build_workflow

# The README config's elements are C and O.
_VALIDATION = {
    "enabled": True,
    "structures": [{"name": "C_diamond", "bulk": "C", "crystalstructure": "diamond"}],
    "test": {"eos": None, "elastic_constants": {"strain": 0.005}},
    "reference": {"materials_project": False},
}


def _config(validation: dict | None = None, *, drop: tuple[str, ...] = ()) -> dict:
    """The README config with inline HPC profiles, *validation* as its
    validation section (none if None) and the *drop* sections removed."""
    config = _with_inline_hpc(copy.deepcopy(_README_FULL[0]))
    if validation is not None:
        config["validation"] = copy.deepcopy(validation)
    for section in drop:
        config.pop(section)
    return config


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    """Construction writes results/ (log file): keep it out of the repo."""
    monkeypatch.chdir(tmp_path)


@pytest.mark.unit
def test_no_validation_section_is_disabled():
    workflow = build_workflow(_config())
    assert workflow.validation_config["enabled"] is False


@pytest.mark.unit
def test_enabled_section_builds_without_warnings():
    """Resolved defaults reach the workflow, and the schema knows every key
    (no unread-key warning)."""
    config = _config(_VALIDATION)
    assert _config_warnings(config) == []

    workflow = build_workflow(_config(_VALIDATION))
    eos = workflow.validation_config["test"]["eos"]
    assert eos["structures"] == ["C_diamond"]
    assert eos["n_steps"] == 9
    assert workflow.validation_config["test"]["elastic_constants"]["strain"] == 0.005


@pytest.mark.unit
def test_bad_enabled_section_fails_at_construction():
    with pytest.raises(ValueError, match=r"validation\.running_for"):
        build_workflow(_config({**_VALIDATION, "running_for": "sometimes"}))


@pytest.mark.unit
def test_disabled_section_is_not_checked():
    """A switched-off section with a bad value doesn't stop the run."""
    workflow = build_workflow(
        _config({**_VALIDATION, "enabled": False, "running_for": "sometimes"})
    )
    assert workflow.validation_config["enabled"] is False


@pytest.mark.unit
def test_dft_eos_without_high_accuracy_evaluation_raises():
    validation = {
        **_VALIDATION,
        "reference": {"materials_project": False, "dft_eos": True},
    }
    config = _config(validation, drop=("high_accuracy_evaluation",))
    with pytest.raises(ValueError, match="dft_eos"):
        build_workflow(config)


@pytest.mark.unit
def test_dft_eos_with_high_accuracy_evaluation_builds():
    validation = {
        **_VALIDATION,
        "reference": {"materials_project": False, "dft_eos": True},
    }
    workflow = build_workflow(_config(validation))
    assert workflow.validation_config["reference"]["dft_eos"] is True
