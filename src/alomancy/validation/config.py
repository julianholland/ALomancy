"""Settings of the ``validation:`` section of init.yaml.

To properly validate your ALomancy_best_model, add the validation block to
your init.yaml file and choose the tests tailored for your MLIP.
``resolve_validation_config`` fills in the defaults;
``validate_validation_config`` checks the result at workflow construction.
"""

import copy
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Blocks merged one level down (a user's partial block keeps the other defaults).
_NESTED = ("relaxation", "reference")

RUNNING_FOR = ("final", "every_loop")

STRUCTURE_TYPES = ("bulk", "file", "mp_id")

RELAX_OPTIMIZERS = ("BFGS", "FIRE", "LBFGS")

VALIDATION_DEFAULT_KWARGS: dict[str, Any] = {
    "enabled": False,
    "running_for": "final",
    "device": "cpu",
    "committee_uncertainty": True,
    "relaxation": {"fmax": 1e-3, "steps": 400, "optimizer": "FIRE"},
    "structures": [],
    "test": {},
    "reference": {
        "values": {},
        "dft_eos": False,
        "dft_kwargs_override": {},
        "materials_project": True,
    },
}

TEST_DEFAULTS: dict[str, dict[str, Any]] = {
    "eos": {
        "structures": None,
        "volume_range": [0.9, 1.1],
        "n_steps": 9,
        "random_seed_steps": None,
        "n_random_windows": None,
        "eos_type": "birchmurnaghan",
    },
    "elastic_constants": {
        "structures": None,
        "strain": 0.01,
        "n_points": 5,
        "relax_ions": True,
    },
    "phonons": {
        "structures": None,
        "supercell": [4, 4, 4],
        "t_ini": 0,
        "t_fin": 1000,
        "t_steps": 21,
        "displacement": 0.01,
        "mesh_grid": [15, 15, 15],
    },
    "wulff_crystal": {
        "structures": None,
        "hkl_index": [[1, 1, 1], [1, 1, 0], [1, 0, 0]],
        "layers": 7,
        "relax": True,
    },
    "thermal_expansion": {
        "structures": None,
        "t_ini": 0,
        "t_fin": 1000,
        "t_steps": 21,
        "volume_range": [0.95, 1.05],
    },
    "point_defects": {
        "structures": None,
        "supercell": [3, 3, 3],
        "vacancy": True,
        "interstitial": [],
        "relax": True,
    },
}


def resolve_validation_config(section: dict | None) -> dict:
    """The validation section with every default filled in. Never raises on
    content (validate_validation_config does) and never modifies *section*.

    - an empty section (None or {}) gives the defaults (enabled: False);
    - relaxation/reference are merged one level down;
    - only the tests listed under ``test`` run, each on its TEST_DEFAULTS;
    - a test's ``structures`` left at None means every defined structure;
      a single name given as a string becomes a one-element list.
    """
    cfg = copy.deepcopy(VALIDATION_DEFAULT_KWARGS)
    user = copy.deepcopy(section or {})

    for key in _NESTED:
        cfg[key].update(user.pop(key, None) or {})

    user_tests = user.pop("test", None) or {}
    cfg["test"] = {
        name: {**copy.deepcopy(TEST_DEFAULTS.get(name, {})), **(kwargs or {})}
        for name, kwargs in user_tests.items()
    }

    cfg.update(user)
    # "structures:" with nothing under it is None in YAML.
    cfg["structures"] = cfg["structures"] or []

    all_names = [s.get("name") for s in cfg["structures"] if isinstance(s, dict)]
    for kwargs in cfg["test"].values():
        if kwargs.get("structures") is None:
            kwargs["structures"] = list(all_names)
        elif isinstance(kwargs["structures"], str):
            kwargs["structures"] = [kwargs["structures"]]
    return cfg


def _bad(path: str, msg: str) -> ValueError:
    return ValueError(f"validation.{path}: {msg}")


def _is_int(x) -> bool:
    """True for a real integer (bool is an int subclass in Python: excluded)."""
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _check_bool(path: str, x) -> None:
    if not isinstance(x, bool):
        raise _bad(path, f"must be true or false, got {x!r}")


def _check_positive_int(path: str, x, minimum: int = 1) -> None:
    if not _is_int(x) or x < minimum:
        raise _bad(path, f"must be an integer >= {minimum}, got {x!r}")


def _check_vec3(path: str, x) -> None:
    """Three positive integers (supercell, mesh grid)."""
    if not (
        isinstance(x, (list, tuple))
        and len(x) == 3
        and all(_is_int(v) and v > 0 for v in x)
    ):
        raise _bad(path, f"must be three positive integers, got {x!r}")


def _check_volume_range(path: str, x) -> None:
    """[min, max] scaling of V/V0, with the equilibrium volume inside."""
    if not (
        isinstance(x, (list, tuple)) and len(x) == 2 and all(_is_number(v) for v in x)
    ):
        raise _bad(path, f"must be [min, max], got {x!r}")
    lo, hi = x
    if not 0 < lo < 1 < hi:
        raise _bad(path, f"must satisfy 0 < min < 1 < max (V/V0), got {x!r}")


def _check_temperatures(path: str, kw: dict) -> None:
    """t_ini, t_fin in K and t_steps (number of temperature points)."""
    t_ini, t_fin = kw["t_ini"], kw["t_fin"]
    if not (_is_number(t_ini) and _is_number(t_fin)) or not 0 <= t_ini < t_fin:
        raise _bad(
            f"{path}.t_ini/t_fin",
            f"must satisfy 0 <= t_ini < t_fin, got {t_ini!r}, {t_fin!r}",
        )
    _check_positive_int(f"{path}.t_steps", kw["t_steps"], minimum=2)


def _check_test_kwargs(name: str, kw: dict) -> None:
    """Per-test type and range checks on one resolved test block
    (validation.test.<name>). Raises ValueError naming the key."""
    path = f"test.{name}"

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
        # None: general.seed (filled in by the EOS test itself).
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

    elif name == "phonons":
        _check_vec3(f"{path}.supercell", kw["supercell"])
        _check_vec3(f"{path}.mesh_grid", kw["mesh_grid"])
        d = kw["displacement"]
        if not _is_number(d) or not 0 < d <= 0.1:
            raise _bad(
                f"{path}.displacement", f"must be in (0, 0.1] Angstrom, got {d!r}"
            )
        _check_temperatures(path, kw)

    elif name == "wulff_crystal":
        hkls = kw["hkl_index"]
        if not isinstance(hkls, list) or not hkls:
            raise _bad(
                f"{path}.hkl_index",
                f"must be a non-empty list of [h, k, l], got {hkls!r}",
            )
        for hkl in hkls:
            if not (
                isinstance(hkl, (list, tuple))
                and len(hkl) == 3
                and all(_is_int(v) for v in hkl)
                and any(hkl)
            ):
                raise _bad(
                    f"{path}.hkl_index",
                    f"each entry must be three integers, not all zero, got {hkl!r}",
                )
        # One thickness, or a list of them for a convergence curve of gamma.
        layers = kw["layers"] if isinstance(kw["layers"], list) else [kw["layers"]]
        for n_layers in layers:
            _check_positive_int(f"{path}.layers", n_layers, minimum=3)
        _check_bool(f"{path}.relax", kw["relax"])

    elif name == "thermal_expansion":
        _check_volume_range(f"{path}.volume_range", kw["volume_range"])
        _check_temperatures(path, kw)

    elif name == "point_defects":
        _check_vec3(f"{path}.supercell", kw["supercell"])
        _check_bool(f"{path}.vacancy", kw["vacancy"])
        _check_bool(f"{path}.relax", kw["relax"])
        sites = kw["interstitial"]
        if not isinstance(sites, list) or not all(isinstance(s, str) for s in sites):
            raise _bad(
                f"{path}.interstitial", f"must be a list of site names, got {sites!r}"
            )
        if not kw["vacancy"] and not sites:
            raise _bad(
                path, "nothing to compute: vacancy is false and interstitial is empty"
            )


def validate_validation_config(cfg: dict, elements: list[str]) -> None:
    """Check a resolved validation config; ValueError at the first problem.
    Called at workflow construction, only when validation is enabled (never
    assert: python -O strips them)."""
    if cfg["running_for"] not in RUNNING_FOR:
        raise _bad(
            "running_for",
            f"must be one of {RUNNING_FOR}, got {cfg['running_for']!r}",
        )

    relax = cfg["relaxation"]
    if not _is_number(relax["fmax"]) or relax["fmax"] <= 0:
        raise _bad("relaxation.fmax", f"must be a number > 0, got {relax['fmax']!r}")
    _check_positive_int("relaxation.steps", relax["steps"])
    if relax["optimizer"] not in RELAX_OPTIMIZERS:
        raise _bad(
            "relaxation.optimizer",
            f"must be one of {RELAX_OPTIMIZERS}, got {relax['optimizer']!r}",
        )

    # --- structures ---
    if not isinstance(cfg["structures"], list):
        raise _bad("structures", f"must be a list, got {cfg['structures']!r}")
    if not cfg["structures"]:
        raise _bad("structures", "validation is enabled but no structure is defined")
    names: set[str] = set()
    for i, s in enumerate(cfg["structures"]):
        where = f"structures[{i}]"
        if not isinstance(s, dict) or not s.get("name"):
            raise _bad(where, "each structure needs a 'name'")
        if s["name"] in names:
            raise _bad(where, f"duplicate name {s['name']!r}")
        names.add(s["name"])
        sources = [k for k in STRUCTURE_TYPES if k in s]
        if len(sources) != 1:
            raise _bad(where, f"give exactly one of {STRUCTURE_TYPES}, got {sources}")
        if "file" in s and not Path(s["file"]).is_file():
            raise _bad(f"{where}.file", f"{s['file']} does not exist")
        if "bulk" in s:
            _warn_foreign_elements(f"{where}.bulk", s["bulk"], elements)

    # --- test ---
    if not cfg["test"]:
        raise _bad("test", "validation is enabled but no test is listed")
    for name, kw in cfg["test"].items():
        if name not in TEST_DEFAULTS:
            raise _bad(
                f"test.{name}", f"unknown test; available: {sorted(TEST_DEFAULTS)}"
            )
        if not isinstance(kw["structures"], list):
            raise _bad(
                f"test.{name}.structures",
                f"must be a list of structure names, got {kw['structures']!r}",
            )
        missing = set(kw["structures"]) - names
        if missing:
            raise _bad(
                f"test.{name}.structures", f"undefined structure(s) {sorted(missing)}"
            )
        _check_test_kwargs(name, kw)

    # --- reference ---
    # An mp_id structure can't be built without Materials Project: error.
    # Materials Project as a reference fallback only: warn, the run goes on
    # without MP references.
    if not os.environ.get("MP_API_KEY"):
        if any("mp_id" in s for s in cfg["structures"]):
            raise _bad(
                "structures",
                "an mp_id structure needs Materials Project, but MP_API_KEY is not set",
            )
        if cfg["reference"]["materials_project"]:
            logger.warning(
                "validation.reference.materials_project is true but MP_API_KEY "
                "is not set: Materials Project references will be skipped."
            )


def _warn_foreign_elements(path: str, formula: str, elements: list[str]) -> None:
    """Warn (not raise) when a bulk formula (e.g. "Pd", "PdH") has elements
    outside general.elements: the model never saw them in training."""
    from ase.symbols import string2symbols

    try:
        symbols = set(string2symbols(formula))
    except ValueError as exc:
        raise _bad(path, f"{formula!r} is not a chemical formula") from exc
    foreign = sorted(symbols - set(elements))
    if foreign:
        logger.warning(
            "validation.%s: %s not in general.elements %s",
            path,
            foreign,
            elements,
        )
