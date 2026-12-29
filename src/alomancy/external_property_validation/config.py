"""Settings of ``general.external_property_validation``.

External property validation compares quantities of interest (QoIs:
"properties" in the config: EOS, elastic constants, ...) computed with the
trained model against reference values stored on database structures
(``atoms.info["qoi_<name>"]``). It is separate from the internal validation
of energies and forces on the validation/test splits.

The section names, per config_type, the properties to validate and any
setting that differs from the property's defaults::

    external_property_validation:
      enabled: true
      config_types:
        init_MP: [eos, {elastic_constants: {strain: 0.02}}]
        graphite: [{eos: {recalculate: true, d3: true}}]

A property is a name (all defaults) or ``{name: {setting: value}}``.
Besides its own settings (TEST_DEFAULTS) every property takes
``recalculate`` (compute its reference with this run's DFT; the frames go to
training as config_type ``qoi_<name>``) and ``d3`` (also report the model
with D3 added, settings in ``d3_settings``).

``resolve_external_property_validation_config`` fills in the defaults, giving
``config_types: {config_type: {property: settings}}``;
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
_NESTED = ("relaxation", "d3_settings")

# Keys of the earlier layout, with where their setting went.
_MOVED = {
    "test": "list the properties per config_type: config_types: {init_MP: [eos]}",
    "recalculate": "set it per property: config_types: {init_MP: [{eos: {recalculate: true}}]}",
    "dispersion": "set d3 per property: config_types: {graphite: [{eos: {d3: true}}]}; "
    "damping/xc/cutoff are under d3_settings",
}


def resolve_device(device: str) -> str:
    """*device* as torch takes it: ``auto`` is cuda when torch sees a GPU,
    else cpu. Called on the node the models run on."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


EXTERNAL_PROPERTY_VALIDATION_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "running_for": "final",
    # Where the models run, on the remote node: "auto" (cuda if the node has
    # a GPU, else cpu), or a torch device name ("cpu", "cuda", "cuda:1").
    "device": "auto",
    "committee_uncertainty": True,
    # {config_type: [property, ...]}: every DB structure of these
    # config_types is validated on its properties.
    "config_types": {},
    # fmax (eV/Angstrom) of the DFT geometry optimisations at fixed cell of
    # recalculated reference frames (elastic constants with relax_ions).
    "reference_fmax": 0.01,
    # D3 added on top of the model for properties with d3: true (torch-dftd).
    "d3_settings": {
        "damping": "bj",
        "xc": "pbe",
        "cutoff": 21.167,  # Angstrom (40 Bohr, as MACE's D3)
    },
    "relaxation": {"fmax": 1e-3, "steps": 400, "optimizer": "FIRE"},
}

# Options every property takes besides its own settings.
PROPERTY_OPTIONS: dict[str, Any] = {"recalculate": False, "d3": False}

TEST_DEFAULTS: dict[str, dict[str, Any]] = {
    "eos": {
        "volume_range": [0.9, 1.1],
        "n_steps": 9,
        "random_seed_steps": None,
        "n_random_windows": None,
        "eos_type": "birchmurnaghan",
    },
    "elastic_constants": {
        "strain": 0.01,
        "n_points": 5,
        "relax_ions": True,
    },
    # The slab settings of initialization.surface_kwargs, plus the point of
    # a binary's chemical potential range (0 poor, 1 rich in the
    # alphabetically last element) gamma is compared at.
    "surface_energy": {
        "max_miller_index": 1,
        "min_slab_thickness": 10.0,
        "vacuum": 15.0,
        "freeze_centre": True,
        "freeze_fraction": 0.333,
        "max_num_of_atoms": 750,
        "chemical_potential": 0.5,
    },
}


def resolve_external_property_validation_config(section: dict | None) -> dict:
    """The section with every default filled in. Never raises on content
    (validate_external_property_validation_config does) and never modifies
    *section*.

    - an empty section (None or {}) gives the defaults (enabled: False);
    - relaxation/d3_settings are merged one level down;
    - config_types becomes {config_type: {property: settings}}, each
      property's settings being TEST_DEFAULTS and PROPERTY_OPTIONS updated
      with the user's. A config_type's properties may be a list (names or
      one-key {name: settings} dicts) or a mapping {name: settings}. An
      entry that is neither is kept as it is, for the validation to report.
    """
    cfg = copy.deepcopy(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS)
    user = copy.deepcopy(section or {})
    for key in _NESTED:
        cfg[key].update(user.pop(key, None) or {})
    cfg.update(user)
    # "config_types:" with nothing under it is None in YAML.
    raw = cfg["config_types"] or {}
    if isinstance(raw, dict):
        cfg["config_types"] = {
            config_type: _resolve_properties(properties)
            for config_type, properties in raw.items()
        }
    return cfg


def _resolve_properties(properties: Any) -> Any:
    """[eos, {elastic_constants: {strain: 0.02}}] (or the same as a mapping)
    -> {eos: {...defaults}, elastic_constants: {...defaults, strain: 0.02}}.
    Anything malformed is returned unchanged for the validation to report."""
    if isinstance(properties, str):
        properties = [properties]
    if isinstance(properties, dict):
        properties = [{name: settings} for name, settings in properties.items()]
    if not isinstance(properties, list):
        return properties
    resolved: dict[str, Any] = {}
    for item in properties:
        settings: Any
        if isinstance(item, str):
            name, settings = item, {}
        elif isinstance(item, dict) and len(item) == 1:
            ((name, settings),) = item.items()
            settings = settings or {}
        else:
            return properties
        if name in resolved or not isinstance(settings, dict):
            return properties
        resolved[name] = {
            **copy.deepcopy(TEST_DEFAULTS.get(name, {})),
            **PROPERTY_OPTIONS,
            **settings,
        }
    return resolved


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


def _check_volume_range(path: str, x: Any) -> None:
    """[min, max] scaling of V/V0, with the equilibrium volume inside."""
    if not (
        isinstance(x, (list, tuple)) and len(x) == 2 and all(_is_number(v) for v in x)
    ):
        raise _bad(path, f"must be [min, max], got {x!r}")
    lo, hi = x
    if not 0 < lo < 1 < hi:
        raise _bad(path, f"must satisfy 0 < min < 1 < max (V/V0), got {x!r}")


def _check_test_kwargs(name: str, kw: dict, path: str) -> None:
    """Type and range checks on one resolved property block (at *path*,
    e.g. config_types.init_MP.eos). Raises ValueError naming the key."""
    known = set(TEST_DEFAULTS[name]) | set(PROPERTY_OPTIONS)
    unknown = sorted(set(kw) - known)
    if unknown:
        raise _bad(path, f"unknown key(s) {unknown}; allowed: {sorted(known)}")
    for option in PROPERTY_OPTIONS:
        _check_bool(f"{path}.{option}", kw[option])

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

    elif name == "surface_energy":
        from alomancy.initialize.surfaces import validate_surface_kwargs

        slab = {k: v for k, v in kw.items() if k in TEST_DEFAULTS[name]}
        slab.pop("chemical_potential")
        validate_surface_kwargs(
            {**slab, "enabled": True},
            mp_enabled=False,
            where=f"general.{CONFIG_KEY}.{path}",
            check_sources=False,
        )
        mu = kw["chemical_potential"]
        if not _is_number(mu) or not 0 <= mu <= 1:
            raise _bad(
                f"{path}.chemical_potential",
                f"must be in [0, 1] (0 poor, 1 rich in the alphabetically last "
                f"element of a binary), got {mu!r}",
            )


def validate_external_property_validation_config(cfg: dict) -> None:
    """Check a resolved config; ValueError at the first problem. Called at
    workflow construction, only when the validation is enabled (never
    assert: python -O strips them)."""
    for key, where in _MOVED.items():
        if key in cfg:
            raise _bad(key, f"no longer a key of this section; {where}")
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
    if not isinstance(cfg["device"], str) or not cfg["device"].strip():
        raise _bad(
            "device",
            f"must be 'auto' or a device name (cpu, cuda), got {cfg['device']!r}",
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

    if not _is_number(cfg["reference_fmax"]) or cfg["reference_fmax"] <= 0:
        raise _bad(
            "reference_fmax", f"must be a number > 0, got {cfg['reference_fmax']!r}"
        )

    # --- config_types: {config_type: {property: settings}} ---
    config_types = cfg["config_types"]
    if not isinstance(config_types, dict):
        raise _bad(
            "config_types",
            "must map each config_type to its properties, e.g. "
            f"{{init_MP: [eos, elastic_constants]}}; got {config_types!r}",
        )
    if not config_types:
        raise _bad(
            "config_types",
            "the validation is enabled but no config_type is listed "
            "(e.g. {init_MP: [eos]})",
        )
    for config_type, properties in config_types.items():
        path = f"config_types.{config_type}"
        if not isinstance(config_type, str) or not config_type:
            raise _bad("config_types", f"{config_type!r} is not a config_type name")
        if not isinstance(properties, dict):
            raise _bad(
                path,
                "must list properties, each a name or {name: {setting: value}} "
                f"(no name twice), e.g. [eos, {{elastic_constants: {{strain: 0.02}}}}]; "
                f"got {properties!r}",
            )
        if not properties:
            raise _bad(path, "lists no property")
        for name, kw in properties.items():
            if name not in TEST_DEFAULTS:
                raise _bad(
                    f"{path}.{name}",
                    f"unknown property; available: {sorted(TEST_DEFAULTS)}",
                )
            _check_test_kwargs(name, kw, f"{path}.{name}")

    d3 = cfg["d3_settings"]
    unknown = sorted(
        set(d3) - set(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["d3_settings"])
    )
    if unknown:
        raise _bad("d3_settings", f"unknown key(s) {unknown}")
    if d3["damping"] not in DISPERSION_DAMPINGS:
        raise _bad(
            "d3_settings.damping",
            f"must be one of {DISPERSION_DAMPINGS}, got {d3['damping']!r}",
        )
    if not isinstance(d3["xc"], str):
        raise _bad("d3_settings.xc", f"must be a functional name, got {d3['xc']!r}")
    if not _is_number(d3["cutoff"]) or d3["cutoff"] <= 0:
        raise _bad(
            "d3_settings.cutoff",
            f"must be a positive number (Angstrom), got {d3['cutoff']!r}",
        )


def properties_for(cfg: dict, config_type: Any) -> dict[str, dict]:
    """{property: settings} validated on structures of *config_type*
    (empty when it isn't listed)."""
    properties: dict[str, dict] = cfg["config_types"].get(config_type, {})
    return properties


def recalculate_pairs(cfg: dict) -> list[tuple[str, str]]:
    """(config_type, property) pairs whose reference this run computes with
    DFT, in config order."""
    return [
        (config_type, name)
        for config_type, properties in cfg["config_types"].items()
        for name, kw in properties.items()
        if kw["recalculate"]
    ]


def config_types_with(cfg: dict, name: str) -> list[str]:
    """The config_types *name* is validated on."""
    return [ct for ct, properties in cfg["config_types"].items() if name in properties]
