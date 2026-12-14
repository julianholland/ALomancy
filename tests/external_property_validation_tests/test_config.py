"""Unit tests for external_property_validation/config.py: defaults, merging,
and the construction-time checks of general.external_property_validation."""

import pytest

from alomancy.external_property_validation.config import (
    EXTERNAL_PROPERTY_VALIDATION_DEFAULTS,
    TEST_DEFAULTS,
    recalculate_pairs,
    resolve_external_property_validation_config,
    validate_external_property_validation_config,
)
from alomancy.registry import registered


def _cfg(**section) -> dict:
    base = {
        "enabled": True,
        "config_types": ["init_MP"],
        "test": {"eos": {}},
    }
    return resolve_external_property_validation_config({**base, **section})


def _check(**section) -> None:
    validate_external_property_validation_config(_cfg(**section))


@pytest.mark.unit
@pytest.mark.parametrize("section", [None, {}])
def test_empty_section_gives_disabled_defaults(section):
    cfg = resolve_external_property_validation_config(section)
    assert cfg["enabled"] is False
    assert cfg["running_for"] == "final"
    assert cfg["config_types"] == []
    assert cfg["recalculate"] == {}
    assert cfg["test"] == {}


@pytest.mark.unit
def test_resolve_never_modifies_the_section():
    section = {"relaxation": {"fmax": 0.01}, "test": {"eos": {"n_steps": 7}}}
    copy = {"relaxation": {"fmax": 0.01}, "test": {"eos": {"n_steps": 7}}}
    resolve_external_property_validation_config(section)
    assert section == copy


@pytest.mark.unit
def test_nested_blocks_merge_one_level_down():
    cfg = _cfg(relaxation={"fmax": 0.01}, dispersion={"damping": "zero"})
    assert cfg["relaxation"] == {
        **EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["relaxation"],
        "fmax": 0.01,
    }
    assert cfg["dispersion"]["damping"] == "zero"
    assert cfg["dispersion"]["xc"] == "pbe"


@pytest.mark.unit
def test_tests_get_their_defaults_and_every_config_type():
    cfg = _cfg(config_types=["init_MP", "init_crystal"], test={"eos": {"n_steps": 7}})
    assert cfg["test"]["eos"] == {
        **TEST_DEFAULTS["eos"],
        "n_steps": 7,
        "config_types": ["init_MP", "init_crystal"],
    }


@pytest.mark.unit
def test_strings_become_lists():
    cfg = _cfg(
        config_types="init_MP",
        recalculate={"init_MP": "eos"},
        test={"eos": {"config_types": "init_MP"}},
    )
    assert cfg["config_types"] == ["init_MP"]
    assert cfg["recalculate"] == {"init_MP": ["eos"]}
    assert cfg["test"]["eos"]["config_types"] == ["init_MP"]
    assert recalculate_pairs(cfg) == [("init_MP", "eos")]


@pytest.mark.unit
def test_a_valid_config_passes():
    _check(
        config_types=["init_MP", "init_crystal"],
        recalculate={"init_crystal": ["eos", "elastic_constants"]},
        test={"eos": {}, "elastic_constants": {"strain": 0.02}},
    )


@pytest.mark.unit
def test_test_defaults_match_the_registered_qois():
    assert set(TEST_DEFAULTS) == set(registered("external_property_qoi"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({"running_for": "sometimes"}, "running_for"),
        ({"config_types": []}, "no config_type is listed"),
        ({"config_types": [3]}, "config_types: must be a list"),
        ({"test": {}}, "no test is listed"),
        ({"test": {"phonons": {}}}, r"test\.phonons: unknown test"),
        ({"test": {"eos": {"config_types": ["other"]}}}, r"\['other'\] not in"),
        ({"test": {"eos": {"n_steps": 6}}}, "odd integer"),
        ({"test": {"eos": {"volume_range": [1.0, 1.1]}}}, "0 < min < 1 < max"),
        ({"test": {"eos": {"eos_type": "nope"}}}, "eos_type"),
        ({"test": {"eos": {"n_stpes": 7}}}, r"unknown key\(s\) \['n_stpes'\]"),
        ({"test": {"elastic_constants": {"strain": 0.2}}}, "linear regime"),
        ({"test": {"elastic_constants": {"n_points": 2}}}, "n_points"),
        ({"recalculate": {"init_crystal": ["eos"]}}, "init_crystal: not in"),
        ({"recalculate": {"init_MP": ["elastic_constants"]}}, "not a listed test"),
        ({"recalculate": {"init_MP": []}}, "non-empty list"),
        ({"recalculate": ["eos"]}, "must map config_type"),
        ({"reference_fmax": 0}, "reference_fmax"),
        ({"relaxation": {"optimizer": "SD"}}, "optimizer"),
        ({"dispersion": {"config_types": ["graphite"]}}, r"\['graphite'\] not in"),
        ({"surprise": 1}, r"unknown key\(s\) \['surprise'\]"),
    ],
)
def test_bad_settings_raise_naming_the_key(section, match):
    with pytest.raises(ValueError, match=match):
        _check(**section)


@pytest.mark.unit
def test_recalculated_test_must_run_on_that_config_type():
    with pytest.raises(ValueError, match="does not run on 'init_crystal'"):
        _check(
            config_types=["init_MP", "init_crystal"],
            test={"eos": {"config_types": ["init_MP"]}},
            recalculate={"init_crystal": ["eos"]},
        )


@pytest.mark.unit
def test_bad_dispersion_damping_raises():
    with pytest.raises(ValueError, match="damping"):
        _check(dispersion={"config_types": ["init_MP"], "damping": "d4"})
