"""Unit tests for validation/config.py -- the validation: section of
init.yaml (defaults, merging, construction-time checks)."""

import logging
import re
from collections.abc import Iterator

import pytest

from alomancy.configs.schema import check_config_keys
from alomancy.validation.config import (
    RELAX_OPTIMIZERS,
    TEST_DEFAULTS,
    VALIDATION_DEFAULT_KWARGS,
    resolve_validation_config,
    validate_validation_config,
)

_ELEMENTS = ["Pd"]


def _section(**overrides) -> dict:
    """An enabled section with one Pd fcc structure and every test on its
    defaults; *overrides* replace top-level keys."""
    section = {
        "enabled": True,
        "structures": [{"name": "Pd_fcc", "bulk": "Pd"}],
        "test": dict.fromkeys(TEST_DEFAULTS),
    }
    section.update(overrides)
    return section


def _check(section: dict | None, elements: list[str] = _ELEMENTS) -> dict:
    """resolve + validate, as the workflow does; returns the resolved config."""
    cfg = resolve_validation_config(section)
    validate_validation_config(cfg, elements)
    return cfg


def _with_test(name: str, **kwargs) -> dict:
    """A section running only test *name*, with *kwargs* over its defaults."""
    return _section(test={name: kwargs})


@pytest.fixture
def warnings_seen() -> Iterator[list[str]]:
    """Warning messages logged by alomancy. caplog doesn't see them
    (propagate=False on the "alomancy" logger), so a handler is attached."""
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


@pytest.fixture
def mp_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MP_API_KEY", "dummy-key")


@pytest.fixture
def no_mp_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MP_API_KEY", raising=False)


# --------------------------------------------------------------------------
# resolve_validation_config
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("section", [None, {}])
def test_empty_section_gives_disabled_defaults(section):
    assert resolve_validation_config(section) == VALIDATION_DEFAULT_KWARGS
    assert resolve_validation_config(section)["enabled"] is False


@pytest.mark.unit
def test_nested_blocks_merge_one_level_down():
    cfg = resolve_validation_config(
        {"relaxation": {"fmax": 1e-4}, "reference": {"dft_eos": True}}
    )
    assert cfg["relaxation"] == {"fmax": 1e-4, "steps": 400, "optimizer": "FIRE"}
    assert cfg["reference"]["dft_eos"] is True
    assert cfg["reference"]["materials_project"] is True


@pytest.mark.unit
def test_only_listed_tests_run_and_get_their_defaults():
    cfg = resolve_validation_config(_with_test("eos", n_steps=11))
    assert list(cfg["test"]) == ["eos"]
    assert cfg["test"]["eos"]["n_steps"] == 11
    assert cfg["test"]["eos"]["eos_type"] == TEST_DEFAULTS["eos"]["eos_type"]


@pytest.mark.unit
def test_empty_test_block_means_all_defaults():
    """ "eos:" with nothing under it is None in YAML."""
    cfg = resolve_validation_config(_section(test={"eos": None}))
    assert cfg["test"]["eos"]["volume_range"] == TEST_DEFAULTS["eos"]["volume_range"]


@pytest.mark.unit
def test_test_structures_default_to_every_structure():
    structures = [
        {"name": "Pd_fcc", "bulk": "Pd"},
        {"name": "Pd_bcc", "bulk": "Pd", "crystalstructure": "bcc", "a": 3.11},
    ]
    cfg = resolve_validation_config(_section(structures=structures))
    for kwargs in cfg["test"].values():
        assert kwargs["structures"] == ["Pd_fcc", "Pd_bcc"]


@pytest.mark.unit
def test_single_structure_name_becomes_a_list():
    cfg = resolve_validation_config(_with_test("eos", structures="Pd_fcc"))
    assert cfg["test"]["eos"]["structures"] == ["Pd_fcc"]


@pytest.mark.unit
def test_empty_structures_key_becomes_empty_list():
    """ "structures:" with nothing under it is None in YAML."""
    assert resolve_validation_config(_section(structures=None))["structures"] == []


@pytest.mark.unit
def test_resolve_never_modifies_input_or_defaults():
    section = _with_test("eos", n_steps=11)
    before = repr(section)
    cfg = resolve_validation_config(section)
    cfg["test"]["eos"]["volume_range"].append(9.9)
    cfg["relaxation"]["fmax"] = 1.0

    assert repr(section) == before
    fresh = resolve_validation_config(_with_test("eos"))
    assert fresh["test"]["eos"]["volume_range"] == TEST_DEFAULTS["eos"]["volume_range"]
    assert (
        fresh["relaxation"]["fmax"] == VALIDATION_DEFAULT_KWARGS["relaxation"]["fmax"]
    )


# --------------------------------------------------------------------------
# validate_validation_config: general and structures
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_every_test_on_defaults_is_valid(mp_key):
    _check(_section())


@pytest.mark.unit
def test_bad_running_for_raises(mp_key):
    with pytest.raises(ValueError, match=r"validation\.running_for"):
        _check(_section(running_for="sometimes"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("relaxation", "key"),
    [
        ({"fmax": 0}, "fmax"),
        ({"fmax": -1e-3}, "fmax"),
        ({"fmax": "tight"}, "fmax"),
        ({"steps": 0}, "steps"),
        ({"steps": True}, "steps"),
        ({"steps": 10.5}, "steps"),
        ({"optimizer": "LBFGSS"}, "optimizer"),
        ({"optimizer": "fire"}, "optimizer"),
    ],
)
def test_bad_relaxation_raises_naming_the_key(mp_key, relaxation, key):
    with pytest.raises(ValueError, match=re.escape(f"validation.relaxation.{key}")):
        _check(_section(relaxation=relaxation))


@pytest.mark.unit
@pytest.mark.parametrize("optimizer", RELAX_OPTIMIZERS)
def test_every_supported_optimizer_is_accepted(mp_key, optimizer):
    _check(_section(relaxation={"optimizer": optimizer, "fmax": 1e-4, "steps": 50}))


@pytest.mark.unit
@pytest.mark.parametrize("structures", [None, []])
def test_no_structure_raises(mp_key, structures):
    with pytest.raises(ValueError, match="no structure is defined"):
        _check(_section(structures=structures))


@pytest.mark.unit
def test_structure_without_name_raises(mp_key):
    with pytest.raises(ValueError, match="needs a 'name'"):
        _check(_section(structures=[{"bulk": "Pd"}]))


@pytest.mark.unit
def test_duplicate_structure_name_raises(mp_key):
    structures = [{"name": "Pd_fcc", "bulk": "Pd"}, {"name": "Pd_fcc", "mp_id": "mp-2"}]
    with pytest.raises(ValueError, match="duplicate name"):
        _check(_section(structures=structures))


@pytest.mark.unit
@pytest.mark.parametrize(
    "structure",
    [{"name": "x"}, {"name": "x", "bulk": "Pd", "mp_id": "mp-2"}],
    ids=["no-source", "two-sources"],
)
def test_structure_needs_exactly_one_source(mp_key, structure):
    with pytest.raises(ValueError, match="exactly one of"):
        _check(_section(structures=[structure]))


@pytest.mark.unit
def test_missing_file_raises(mp_key, tmp_path):
    structure = {"name": "x", "file": str(tmp_path / "missing.extxyz")}
    with pytest.raises(ValueError, match="does not exist"):
        _check(_section(structures=[structure]))


@pytest.mark.unit
def test_existing_file_is_accepted(mp_key, tmp_path):
    path = tmp_path / "Pd.extxyz"
    path.write_text("")
    _check(_section(structures=[{"name": "Pd_fcc", "file": str(path)}]))


@pytest.mark.unit
def test_bulk_element_outside_general_elements_warns(mp_key, warnings_seen):
    _check(_section(structures=[{"name": "Pd_fcc", "bulk": "PdH"}]))
    assert any("['H'] not in general.elements" in m for m in warnings_seen)


@pytest.mark.unit
def test_bulk_not_a_formula_raises(mp_key):
    with pytest.raises(ValueError, match="not a chemical formula"):
        _check(_section(structures=[{"name": "x", "bulk": "xyz"}]))


# --------------------------------------------------------------------------
# validate_validation_config: tests
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_no_test_listed_raises(mp_key):
    with pytest.raises(ValueError, match="no test is listed"):
        _check(_section(test={}))


@pytest.mark.unit
def test_unknown_test_raises(mp_key):
    with pytest.raises(ValueError, match=r"validation\.test\.bain_path: unknown test"):
        _check(_section(test={"bain_path": None}))


@pytest.mark.unit
def test_undefined_structure_in_test_raises(mp_key):
    with pytest.raises(ValueError, match=r"undefined structure\(s\) \['Pd_hcp'\]"):
        _check(_with_test("phonons", structures=["Pd_hcp"]))


@pytest.mark.unit
def test_test_structures_not_a_list_raises(mp_key):
    with pytest.raises(ValueError, match="must be a list of structure names"):
        _check(_with_test("eos", structures={"Pd_fcc": 1}))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "kwargs", "key"),
    [
        ("eos", {"n_steps": 8}, "eos.n_steps"),
        ("eos", {"n_steps": 3}, "eos.n_steps"),
        ("eos", {"n_steps": True}, "eos.n_steps"),
        ("eos", {"volume_range": [1.0, 1.1]}, "eos.volume_range"),
        ("eos", {"volume_range": [0.9]}, "eos.volume_range"),
        ("eos", {"eos_type": "foo"}, "eos.eos_type"),
        ("eos", {"n_random_windows": -1}, "eos.n_random_windows"),
        ("eos", {"random_seed_steps": 1.5}, "eos.random_seed_steps"),
        ("elastic_constants", {"strain": 0.1}, "elastic_constants.strain"),
        ("elastic_constants", {"strain": 0}, "elastic_constants.strain"),
        ("elastic_constants", {"n_points": 2}, "elastic_constants.n_points"),
        ("elastic_constants", {"relax_ions": "yes"}, "elastic_constants.relax_ions"),
        ("phonons", {"supercell": [4, 4]}, "phonons.supercell"),
        ("phonons", {"mesh_grid": [15, 0, 15]}, "phonons.mesh_grid"),
        ("phonons", {"displacement": 0.5}, "phonons.displacement"),
        ("phonons", {"t_ini": 1000, "t_fin": 0}, "phonons.t_ini/t_fin"),
        ("phonons", {"t_steps": 1}, "phonons.t_steps"),
        ("wulff_crystal", {"hkl_index": []}, "wulff_crystal.hkl_index"),
        ("wulff_crystal", {"hkl_index": [[0, 0, 0]]}, "wulff_crystal.hkl_index"),
        ("wulff_crystal", {"hkl_index": [[111]]}, "wulff_crystal.hkl_index"),
        ("wulff_crystal", {"layers": 2}, "wulff_crystal.layers"),
        ("wulff_crystal", {"layers": [5, 7, 2]}, "wulff_crystal.layers"),
        (
            "thermal_expansion",
            {"volume_range": [0.9, 0.95]},
            "thermal_expansion.volume_range",
        ),
        ("thermal_expansion", {"t_ini": -10}, "thermal_expansion.t_ini/t_fin"),
        ("point_defects", {"supercell": [3, 3, 3.5]}, "point_defects.supercell"),
        ("point_defects", {"interstitial": "octahedral"}, "point_defects.interstitial"),
        ("point_defects", {"vacancy": False}, "point_defects: nothing to compute"),
    ],
)
def test_bad_test_kwargs_raise_naming_the_key(mp_key, name, kwargs, key):
    with pytest.raises(ValueError, match=re.escape(f"validation.test.{key}")):
        _check(_with_test(name, **kwargs))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("eos", {"n_random_windows": 20, "random_seed_steps": 42}),
        ("eos", {"n_random_windows": 0}),
        ("wulff_crystal", {"layers": [5, 7, 9, 11]}),
        ("point_defects", {"vacancy": False, "interstitial": ["octahedral"]}),
    ],
)
def test_valid_non_default_test_kwargs_pass(mp_key, name, kwargs):
    _check(_with_test(name, **kwargs))


# --------------------------------------------------------------------------
# validate_validation_config: Materials Project key
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_mp_id_without_key_raises(no_mp_key):
    with pytest.raises(ValueError, match="MP_API_KEY is not set"):
        _check(_section(structures=[{"name": "Pd_fcc", "mp_id": "mp-2"}]))


@pytest.mark.unit
def test_mp_fallback_without_key_only_warns(no_mp_key, warnings_seen):
    _check(_section())
    assert any(
        "Materials Project references will be skipped" in m for m in warnings_seen
    )


@pytest.mark.unit
def test_mp_fallback_off_without_key_is_silent(no_mp_key, warnings_seen):
    _check(_section(reference={"materials_project": False}))
    assert not any("MP_API_KEY" in m for m in warnings_seen)


@pytest.mark.unit
def test_mp_id_with_key_is_accepted(mp_key):
    _check(_section(structures=[{"name": "Pd_fcc", "mp_id": "mp-2"}]))


@pytest.mark.unit
def test_every_test_is_registered():
    from alomancy.registry import registered

    assert set(registered("validation_test")) == set(TEST_DEFAULTS)


# --------------------------------------------------------------------------
# configs/schema.py: the validation section in the unread-key check
# --------------------------------------------------------------------------


def _unread(jobs_dict: dict) -> tuple[list, list]:
    """(misplaced, unrecognised) keys of *jobs_dict* per check_config_keys."""
    report = check_config_keys(jobs_dict, general_known=set(), dataset_known=set())
    return report.misplaced, report.unrecognised


@pytest.mark.unit
def test_full_validation_section_has_no_unread_keys():
    section = _section(
        relaxation={"fmax": 1e-4},
        reference={"values": {"Pd_fcc": {"a0": 3.94}}, "dft_eos": True},
    )
    assert _unread({"validation": section}) == ([], [])


@pytest.mark.unit
def test_typo_in_test_block_is_unrecognised():
    _, unrecognised = _unread({"validation": _with_test("eos", nstep=9)})
    assert (("validation", "test", "eos"), "nstep") in unrecognised


@pytest.mark.unit
def test_relaxation_key_at_top_level_is_misplaced():
    """fmax is also read in structure_generation.mlip_relaxation: the
    validation block must be among the suggestions, and first."""
    misplaced, _ = _unread({"validation": _section(fmax=1e-4)})
    assert misplaced[0][:2] == (("validation",), "fmax")
    assert misplaced[0][2][0] == ("validation", "relaxation")
