"""Settings of ``general.external_property_validation``.

External property validation compares quantities of interest (QoIs: EOS,
elastic constants, ...) computed with the trained model against reference
values stored on database structures (``atoms.info["qoi_<name>"]``). It is
separate from the internal validation of energies and forces on the
validation/test splits.

``resolve_external_property_validation_config`` fills in the defaults;
``validate_external_property_validation_config`` checks the result when the
workflow is built (never at first use: the validation runs after a loop's
training, hours in).
"""

import copy
import logging
from typing import Any

logger = logging.getLogger(__name__)

CONFIG_KEY = "external_property_validation"

RUNNING_FOR = ("final", "every_loop")

RELAX_OPTIMIZERS = ("BFGS", "FIRE", "LBFGS")

# torch-dftd damping functions (D3 zero, D3 BJ and their modified forms).
DISPERSION_DAMPINGS = ("zero", "bj", "zerom", "bjm")

# Blocks merged one level down (a user's partial block keeps the other defaults).
_NESTED = ("relaxation", "dispersion")

EXTERNAL_PROPERTY_VALIDATION_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "running_for": "final",
    "device": "cpu",
    "committee_uncertainty": True,
    # Structures to validate: every DB structure of these config_types.
    "config_types": [],
    # {config_type: [qoi, ...]}: compute the reference of these QoIs with
    # this run's high-accuracy evaluator (DFT); the frames go to training
    # as config_type "qoi_<name>".
    "recalculate": {},
    # fmax (eV/Angstrom) of the DFT geometry optimisations at fixed cell of
    # reference frames (elastic constants with relax_ions).
    "reference_fmax": 0.01,
    # D3 added on top of the model for these config_types (torch-dftd):
    # their QoIs are reported for the plain model and for model + D3.
    "dispersion": {
        "config_types": [],
        "damping": "bj",
        "xc": "pbe",
        "cutoff": 21.167,  # Angstrom (40 Bohr, as MACE's D3)
    },
    "relaxation": {"fmax": 1e-3, "steps": 400, "optimizer": "FIRE"},
    "test": {},
}

TEST_DEFAULTS: dict[str, dict[str, Any]] = {
    "eos": {
        "config_types": None,
        "volume_range": [0.9, 1.1],
        "n_steps": 9,
        "random_seed_steps": None,
        "n_random_windows": None,
        "eos_type": "birchmurnaghan",
    },
    "elastic_constants": {
        "config_types": None,
        "strain": 0.01,
        "n_points": 5,
        "relax_ions": True,
    },
}


def resolve_external_property_validation_config(section: dict | None) -> dict:
    """The section with every default filled in. Never raises on content
    (validate_external_property_validation_config does) and never modifies
    *section*.

    - an empty section (None or {}) gives the defaults (enabled: False);
    - relaxation/dispersion are merged one level down;
    - only the tests listed under ``test`` run, each on its TEST_DEFAULTS;
    - a test's ``config_types`` left at None means every validated
      config_type; a single name given as a string becomes a list.
    """
    cfg = copy.deepcopy(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS)
    user = copy.deepcopy(section or {})

    for key in _NESTED:
        cfg[key].update(user.pop(key, None) or {})

    user_tests = user.pop("test", None) or {}
    cfg["test"] = {
        name: {**copy.deepcopy(TEST_DEFAULTS.get(name, {})), **(kwargs or {})}
        for name, kwargs in user_tests.items()
    }

    cfg.update(user)
    # "config_types:" / "recalculate:" with nothing under them are None in YAML.
    cfg["config_types"] = _as_list(cfg["config_types"])
    cfg["recalculate"] = cfg["recalculate"] or {}
    if isinstance(cfg["recalculate"], dict):
        cfg["recalculate"] = {
            config_type: _as_list(qois)
            for config_type, qois in cfg["recalculate"].items()
        }
    cfg["dispersion"]["config_types"] = _as_list(cfg["dispersion"]["config_types"])

    for kwargs in cfg["test"].values():
        if kwargs.get("config_types") is None:
            kwargs["config_types"] = list(cfg["config_types"])
        else:
            kwargs["config_types"] = _as_list(kwargs["config_types"])
    return cfg


def _as_list(value: Any) -> Any:
    """None -> [], a string -> [string]; anything else unchanged (checked
    later)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return value


def _bad(path: str, msg: str) -> ValueError:
    return ValueError(f"general.{CONFIG_KEY}.{path}: {msg}")


def _is_int(x: Any) -> bool:
    """True for a real integer (bool is an int subclass in Python: excluded)."""
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _check_bool(path: str, x: Any) -> None:
    if not isinstance(x, bool):
        raise _bad(path, f"must be true or false, got {x!r}")


def _check_positive_int(path: str, x: Any, minimum: int = 1) -> None:
    if not _is_int(x) or x < minimum:
        raise _bad(path, f"must be an integer >= {minimum}, got {x!r}")


def _check_str_list(path: str, x: Any) -> None:
    if not isinstance(x, list) or not all(isinstance(v, str) and v for v in x):
        raise _bad(path, f"must be a list of config_type names, got {x!r}")


def _check_volume_range(path: str, x: Any) -> None:
    """[min, max] scaling of V/V0, with the equilibrium volume inside."""
    if not (
        isinstance(x, (list, tuple)) and len(x) == 2 and all(_is_number(v) for v in x)
    ):
        raise _bad(path, f"must be [min, max], got {x!r}")
    lo, hi = x
    if not 0 < lo < 1 < hi:
        raise _bad(path, f"must satisfy 0 < min < 1 < max (V/V0), got {x!r}")


def _check_test_kwargs(name: str, kw: dict) -> None:
    """Per-test type and range checks on one resolved test block. Raises
    ValueError naming the key."""
    path = f"test.{name}"
    known = set(TEST_DEFAULTS[name])
    unknown = sorted(set(kw) - known)
    if unknown:
        raise _bad(path, f"unknown key(s) {unknown}; allowed: {sorted(known)}")

    if name == "eos":
        _check_volume_range(f"{path}.volume_range", kw["volume_range"])
        n = kw["n_steps"]
        if not _is_int(n) or n < 5 or n % 2 == 0:
            raise _bad(
                f"{path}.n_steps",
                f"must be an odd integer >= 5 (one point on V0), got {n!r}",
            )
        from ase.eos import eos_names

        if kw["eos_type"] not in eos_names:
            raise _bad(
                f"{path}.eos_type",
                f"must be one of {eos_names}, got {kw['eos_type']!r}",
            )
        # None: no random windows; otherwise how many random [V_lo, V_hi] fits.
        if kw["n_random_windows"] is not None:
            _check_positive_int(
                f"{path}.n_random_windows", kw["n_random_windows"], minimum=0
            )
        # None: general.seed.
        seed = kw["random_seed_steps"]
        if seed is not None and not _is_int(seed):
            raise _bad(
                f"{path}.random_seed_steps", f"must be an integer or null, got {seed!r}"
            )

    elif name == "elastic_constants":
        strain = kw["strain"]
        if not _is_number(strain) or not 0 < strain <= 0.05:
            raise _bad(
                f"{path}.strain",
                f"must be in (0, 0.05] (linear regime), got {strain!r}",
            )
        _check_positive_int(f"{path}.n_points", kw["n_points"], minimum=3)
        _check_bool(f"{path}.relax_ions", kw["relax_ions"])


def validate_external_property_validation_config(cfg: dict) -> None:
    """Check a resolved config; ValueError at the first problem. Called at
    workflow construction, only when the validation is enabled (never
    assert: python -O strips them)."""
    known = set(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS)
    unknown = sorted(set(cfg) - known)
    if unknown:
        raise ValueError(
            f"general.{CONFIG_KEY}: unknown key(s) {unknown}; allowed: {sorted(known)}"
        )
    if cfg["running_for"] not in RUNNING_FOR:
        raise _bad(
            "running_for",
            f"must be one of {RUNNING_FOR}, got {cfg['running_for']!r}",
        )
    _check_bool("committee_uncertainty", cfg["committee_uncertainty"])
    if not isinstance(cfg["device"], str):
        raise _bad(
            "device", f"must be a device name (cpu, cuda), got {cfg['device']!r}"
        )

    relax = cfg["relaxation"]
    unknown = sorted(
        set(relax) - set(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["relaxation"])
    )
    if unknown:
        raise _bad("relaxation", f"unknown key(s) {unknown}")
    if not _is_number(relax["fmax"]) or relax["fmax"] <= 0:
        raise _bad("relaxation.fmax", f"must be a number > 0, got {relax['fmax']!r}")
    _check_positive_int("relaxation.steps", relax["steps"])
    if relax["optimizer"] not in RELAX_OPTIMIZERS:
        raise _bad(
            "relaxation.optimizer",
            f"must be one of {RELAX_OPTIMIZERS}, got {relax['optimizer']!r}",
        )

    # --- config_types ---
    _check_str_list("config_types", cfg["config_types"])
    if not cfg["config_types"]:
        raise _bad(
            "config_types",
            "the validation is enabled but no config_type is listed (e.g. [init_MP])",
        )
    validated = set(cfg["config_types"])

    # --- test ---
    if not cfg["test"]:
        raise _bad("test", "the validation is enabled but no test is listed")
    for name, kw in cfg["test"].items():
        if name not in TEST_DEFAULTS:
            raise _bad(
                f"test.{name}", f"unknown test; available: {sorted(TEST_DEFAULTS)}"
            )
        _check_str_list(f"test.{name}.config_types", kw["config_types"])
        missing = set(kw["config_types"]) - validated
        if missing:
            raise _bad(
                f"test.{name}.config_types",
                f"{sorted(missing)} not in general.{CONFIG_KEY}.config_types",
            )
        _check_test_kwargs(name, kw)

    # --- recalculate ---
    recalculate = cfg["recalculate"]
    if not isinstance(recalculate, dict):
        raise _bad(
            "recalculate",
            f"must map config_type -> [test, ...], got {recalculate!r}",
        )
    for config_type, qois in recalculate.items():
        if config_type not in validated:
            raise _bad(
                f"recalculate.{config_type}",
                f"not in general.{CONFIG_KEY}.config_types",
            )
        if not isinstance(qois, list) or not qois:
            raise _bad(
                f"recalculate.{config_type}",
                f"must be a non-empty list of tests, got {qois!r}",
            )
        for qoi in qois:
            if qoi not in cfg["test"]:
                raise _bad(
                    f"recalculate.{config_type}",
                    f"{qoi!r} is not a listed test (its settings define the "
                    f"reference grid); listed: {sorted(cfg['test'])}",
                )
            if config_type not in cfg["test"][qoi]["config_types"]:
                raise _bad(
                    f"recalculate.{config_type}",
                    f"test {qoi!r} does not run on {config_type!r}",
                )

    if not _is_number(cfg["reference_fmax"]) or cfg["reference_fmax"] <= 0:
        raise _bad(
            "reference_fmax", f"must be a number > 0, got {cfg['reference_fmax']!r}"
        )

    # --- dispersion ---
    dispersion = cfg["dispersion"]
    unknown = sorted(
        set(dispersion) - set(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["dispersion"])
    )
    if unknown:
        raise _bad("dispersion", f"unknown key(s) {unknown}")
    _check_str_list("dispersion.config_types", dispersion["config_types"])
    missing = set(dispersion["config_types"]) - validated
    if missing:
        raise _bad(
            "dispersion.config_types",
            f"{sorted(missing)} not in general.{CONFIG_KEY}.config_types",
        )
    if dispersion["config_types"]:
        if dispersion["damping"] not in DISPERSION_DAMPINGS:
            raise _bad(
                "dispersion.damping",
                f"must be one of {DISPERSION_DAMPINGS}, got {dispersion['damping']!r}",
            )
        if not isinstance(dispersion["xc"], str):
            raise _bad(
                "dispersion.xc", f"must be a functional name, got {dispersion['xc']!r}"
            )
        if not _is_number(dispersion["cutoff"]) or dispersion["cutoff"] <= 0:
            raise _bad(
                "dispersion.cutoff",
                f"must be a positive number (Angstrom), got {dispersion['cutoff']!r}",
            )


def recalculate_pairs(cfg: dict) -> list[tuple[str, str]]:
    """(config_type, qoi) pairs whose reference this run computes with DFT,
    in config order."""
    return [
        (config_type, qoi)
        for config_type, qois in cfg["recalculate"].items()
        for qoi in qois
    ]
