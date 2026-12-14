"""Unit tests for external_property_validation/config.py: defaults, the
per-config_type property layout, merging, and the construction-time checks
of general.external_property_validation."""

import pytest

from alomancy.external_property_validation.config import (
    EXTERNAL_PROPERTY_VALIDATION_DEFAULTS,
    PROPERTY_OPTIONS,
    TEST_DEFAULTS,
    config_types_with,
    properties_for,
    recalculate_pairs,
    resolve_external_property_validation_config,
    validate_external_property_validation_config,
)
from alomancy.registry import registered


def _cfg(**section) -> dict:
    base = {"enabled": True, "config_types": {"init_MP": ["eos"]}}
    return resolve_external_property_validation_config({**base, **section})


def _check(**section) -> None:
    validate_external_property_validation_config(_cfg(**section))


def _defaults(name: str, **changed) -> dict:
    return {**TEST_DEFAULTS[name], **PROPERTY_OPTIONS, **changed}


@pytest.mark.unit
@pytest.mark.parametrize("section", [None, {}])
def test_empty_section_gives_disabled_defaults(section):
    cfg = resolve_external_property_validation_config(section)
    assert cfg["enabled"] is False
    assert cfg["running_for"] == "final"
    assert cfg["config_types"] == {}
    assert recalculate_pairs(cfg) == []


@pytest.mark.unit
def test_config_types_with_nothing_under_them_are_empty():
    cfg = resolve_external_property_validation_config({"config_types": None})
    assert cfg["config_types"] == {}


@pytest.mark.unit
def test_resolve_never_modifies_the_section():
    section = {
        "relaxation": {"fmax": 0.01},
        "config_types": {"init_MP": [{"eos": {"n_steps": 7}}]},
    }
    copy = {
        "relaxation": {"fmax": 0.01},
        "config_types": {"init_MP": [{"eos": {"n_steps": 7}}]},
    }
    resolve_external_property_validation_config(section)
    assert section == copy


@pytest.mark.unit
def test_nested_blocks_merge_one_level_down():
    cfg = _cfg(relaxation={"fmax": 0.01}, d3_settings={"damping": "zero"})
    assert cfg["relaxation"] == {
        **EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["relaxation"],
        "fmax": 0.01,
    }
    assert cfg["d3_settings"]["damping"] == "zero"
    assert cfg["d3_settings"]["xc"] == "pbe"


@pytest.mark.unit
def test_each_config_type_gets_its_own_property_settings():
    """The layout from the docs: a name takes the defaults, {name:
    {...}} changes only what it lists, per config_type."""
    cfg = _cfg(
        config_types={
            "init_MP": ["eos", {"elastic_constants": {"strain": 0.02}}],
            "my_stuff": [{"eos": {"n_steps": 21, "recalculate": True}}],
        }
    )
    assert cfg["config_types"] == {
        "init_MP": {
            "eos": _defaults("eos"),
            "elastic_constants": _defaults("elastic_constants", strain=0.02),
        },
        "my_stuff": {"eos": _defaults("eos", n_steps=21, recalculate=True)},
    }
    validate_external_property_validation_config(cfg)
    assert properties_for(cfg, "my_stuff")["eos"]["n_steps"] == 21
    assert properties_for(cfg, "unlisted") == {}
    assert config_types_with(cfg, "eos") == ["init_MP", "my_stuff"]
    assert config_types_with(cfg, "elastic_constants") == ["init_MP"]
    assert recalculate_pairs(cfg) == [("my_stuff", "eos")]


@pytest.mark.unit
@pytest.mark.parametrize(
    "properties",
    [
        "eos",
        {"eos": None},
        {"eos": {}},
        [{"eos": None}],
    ],
)
def test_other_spellings_of_one_property(properties):
    cfg = _cfg(config_types={"init_MP": properties})
    assert cfg["config_types"] == {"init_MP": {"eos": _defaults("eos")}}


@pytest.mark.unit
def test_test_defaults_match_the_registered_qois():
    assert set(TEST_DEFAULTS) == set(registered("external_property_qoi"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({"running_for": "sometimes"}, "running_for"),
        ({"config_types": {}}, "no config_type is listed"),
        ({"config_types": ["init_MP"]}, "config_types: must map each config_type"),
        ({"config_types": {"init_MP": []}}, r"init_MP: lists no property"),
        ({"config_types": {"init_MP": ["eos", "eos"]}}, "no name twice"),
        ({"config_types": {"init_MP": [3]}}, r"init_MP: must list properties"),
        (
            {"config_types": {"init_MP": [{"eos": {}, "elastic_constants": {}}]}},
            r"init_MP: must list properties",
        ),
        ({"config_types": {"init_MP": ["phonons"]}}, r"init_MP\.phonons: unknown"),
        ({"config_types": {"init_MP": [{"eos": {"n_steps": 6}}]}}, "odd integer"),
        (
            {"config_types": {"init_MP": [{"eos": {"volume_range": [1.0, 1.1]}}]}},
            "0 < min < 1 < max",
        ),
        ({"config_types": {"init_MP": [{"eos": {"eos_type": "x"}}]}}, "eos_type"),
        (
            {"config_types": {"init_MP": [{"eos": {"n_stpes": 7}}]}},
            r"init_MP\.eos: unknown key\(s\) \['n_stpes'\]",
        ),
        (
            {"config_types": {"init_MP": [{"elastic_constants": {"strain": 0.2}}]}},
            "linear regime",
        ),
        (
            {"config_types": {"init_MP": [{"elastic_constants": {"n_points": 2}}]}},
            "n_points",
        ),
        (
            {"config_types": {"init_MP": [{"eos": {"recalculate": "yes"}}]}},
            r"init_MP\.eos\.recalculate: must be true or false",
        ),
        (
            {"config_types": {"init_MP": [{"eos": {"d3": 1}}]}},
            r"init_MP\.eos\.d3: must be true or false",
        ),
        ({"reference_fmax": 0}, "reference_fmax"),
        ({"relaxation": {"optimizer": "SD"}}, "optimizer"),
        ({"d3_settings": {"damping": "d4"}}, "damping"),
        ({"d3_settings": {"cutoff": -1}}, "cutoff"),
        ({"d3_settings": {"config_types": ["x"]}}, r"d3_settings: unknown key"),
        ({"surprise": 1}, r"unknown key\(s\) \['surprise'\]"),
    ],
)
def test_bad_settings_raise_naming_the_key(section, match):
    with pytest.raises(ValueError, match=match):
        _check(**section)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "where"),
    [
        ("test", "list the properties per config_type"),
        ("recalculate", "recalculate: true"),
        ("dispersion", "d3_settings"),
    ],
)
def test_keys_of_the_earlier_layout_say_where_they_went(key, where):
    with pytest.raises(ValueError, match=where):
        _check(**{key: {}})
