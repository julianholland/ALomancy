"""Reference values of the quantities of interest, stored on database
structures.

``atoms.info["qoi_<name>"]`` (e.g. ``qoi_elastic_constants``) holds a list
of reference records, one per source and level of theory. A record is a
dict of the QoI's result keys (named as its ``run`` names them, e.g.
``bulk_modulus_hill_GPa``) plus:

- ``source``: ``mp`` (Materials Project), ``dft`` (this run's evaluator,
  see reference_dft.py) or ``user`` (anything else, e.g. an imported xyz);
- ``level_of_theory``: the LevelOfTheory dict it was computed at (its
  ``dispersion`` decides whether the plain model or model + D3 is compared
  with it); optional for user records;
- ``level_of_theory_id``.

The database keeps lists and dicts in metadata (numpy arrays are dropped):
every value here is a plain list, float, str or dict. A user record may be
given as one dict or a JSON string; ``normalise_records`` turns any of them
into the list form.
"""

import json
import logging
import math
from typing import Any

from alomancy.high_accuracy_evaluation.level_of_theory import LevelOfTheory

logger = logging.getLogger(__name__)

QOI_KEY_PREFIX = "qoi_"
SOURCES = ("mp", "dft", "user")

# Materials Project elasticity: VASP, PBE (GGA), PAW, no dispersion. Fields
# MP doesn't fix for every material (+U, cutoffs, POTCARs) stay None:
# "unspecified", never a guess.
MP_LEVEL_OF_THEORY = LevelOfTheory(
    code="vasp",
    method_class="dft",
    method="PBE",
    rung="GGA",
    dispersion="none",
    basis_type="plane_wave",
    core_treatment="paw",
    numerical_settings={"source": "Materials Project"},
)


def qoi_key(name: str) -> str:
    """atoms.info key of QoI *name*'s reference records."""
    return f"{QOI_KEY_PREFIX}{name}"


def normalise_records(value: Any, *, where: str = "") -> list[dict]:
    """The reference records in an ``atoms.info["qoi_<name>"]`` value: None
    gives [], a dict one record, a JSON string is parsed. A record without
    ``source`` is a user record. Raises ValueError on anything else."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: not a JSON reference record: {exc}") from exc
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(r, dict) for r in value):
        raise ValueError(
            f"{where}: a QoI reference must be a dict or a list of dicts, "
            f"got {type(value).__name__}"
        )
    records = []
    for record in value:
        record = dict(record)
        record.setdefault("source", "user")
        if isinstance(record.get("level_of_theory"), str):
            record["level_of_theory"] = json.loads(record["level_of_theory"])
        records.append(record)
    return records


def record_dispersion(record: dict) -> str | None:
    """The dispersion correction a record's level of theory includes: "none",
    a name (D3(BJ), MBD, ...), or None when the record doesn't say."""
    level = record.get("level_of_theory") or {}
    return level.get("dispersion")


def includes_dispersion(record: dict) -> bool:
    dispersion = record_dispersion(record)
    return dispersion is not None and dispersion != "none"


def comparable_records(
    records: list[dict], *, model_has_dispersion: bool
) -> list[dict]:
    """The records to compare a model with: those with a dispersion
    correction for model + D3, those without for the plain model. A record
    that doesn't state its dispersion is compared with the plain model
    (and marked as unspecified in the comparison)."""
    return [r for r in records if includes_dispersion(r) == model_has_dispersion]


def compare(
    model_result: dict,
    record: dict,
    compared_keys: tuple[str, ...],
    committee: dict | None = None,
) -> dict[str, Any]:
    """Model against one reference record, on every compared key both have.
    *committee*: the aggregate stats of the model's committee for this
    result ({key: {"std": ..., ...}}), whose std is reported alongside.

    Lists (e.g. elastic eigenvalues) are compared element by element; dicts
    (e.g. surface energy per facet) per sub-key both have, each as its own
    key ``key[sub]``."""
    keys: dict[str, Any] = {}
    pairs: list[tuple[str, Any, Any]] = []
    for key in compared_keys:
        model, reference = model_result.get(key), record.get(key)
        if isinstance(model, dict) and isinstance(reference, dict):
            pairs += [
                (f"{key}[{sub}]", model[sub], reference[sub])
                for sub in sorted(set(model) & set(reference))
            ]
        else:
            pairs.append((key, model, reference))
    for key, model, reference in pairs:
        if model is None or reference is None:
            continue
        if isinstance(model, list) and isinstance(reference, list):
            if len(model) != len(reference):
                continue
            entry: dict[str, Any] = {
                "model": model,
                "reference": reference,
                "error": [m - r for m, r in zip(model, reference, strict=True)],
            }
        elif _is_finite(model) and _is_finite(reference):
            entry = {
                "model": model,
                "reference": reference,
                "error": model - reference,
                "relative_error": (model - reference) / reference
                if reference
                else None,
            }
        else:
            continue
        stats = (committee or {}).get(key)
        if stats and "std" in stats:
            entry["committee_std"] = stats["std"]
        keys[key] = entry
    level = record.get("level_of_theory")
    return {
        "source": record.get("source"),
        "level_of_theory_id": record.get("level_of_theory_id"),
        "level_of_theory": _level_label(level),
        "dispersion_unspecified": record_dispersion(record) is None,
        "keys": keys,
    }


def upsert_record(records: list[dict], new: dict) -> list[dict]:
    """*records* with *new* replacing the record of the same source and
    level of theory (a recalculation), or appended."""
    same = (new.get("source"), new.get("level_of_theory_id"))
    kept = [
        r for r in records if (r.get("source"), r.get("level_of_theory_id")) != same
    ]
    return [*kept, new]


def make_record(values: dict, *, source: str, level: LevelOfTheory | None) -> dict:
    """A reference record from a QoI result (*values*) and where it came from."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    record = {**values, "source": source}
    if level is not None:
        record["level_of_theory"] = level.to_dict()
        record["level_of_theory_id"] = level.identity_id()
    return record


def fetch_mp_elastic_records(mp_ids: list[str]) -> dict[str, dict]:
    """Materials Project elasticity references, {mp_id: record}, for the
    ids MP has elasticity data for (others are left out).

    MP gives C in the IEEE standard orientation of the conventional cell,
    not the orientation of the structure validated, so a record holds only
    what doesn't depend on orientation (moduli, Mandel eigenvalues; see
    elastic_constants.invariants_from_tensor) and the IEEE tensor itself
    for reference (``elastic_tensor_ieee_GPa``, not compared)."""
    if not mp_ids:
        return {}
    from mp_api.client import MPRester

    from alomancy.external_property_validation.qoi.elastic_constants import (
        invariants_from_tensor,
    )

    with MPRester(mute_progress_bars=True) as mpr:
        docs = mpr.materials.elasticity.search(
            material_ids=sorted(set(mp_ids)),
            fields=["material_id", "elastic_tensor", "warnings"],
        )
    records = {}
    for doc in docs:
        tensor = getattr(doc.elastic_tensor, "ieee_format", None)
        if tensor is None:
            continue
        tensor = [[float(x) for x in row] for row in tensor]
        record = make_record(
            invariants_from_tensor(tensor), source="mp", level=MP_LEVEL_OF_THEORY
        )
        record["mp_id"] = str(doc.material_id)
        record["elastic_tensor_ieee_GPa"] = tensor
        warnings = [str(w) for w in (doc.warnings or [])]
        if warnings:
            record["mp_warnings"] = warnings
        records[str(doc.material_id)] = record
    return records


#: QoIs Materials Project provides references for, and how to fetch them.
#: (EOS: the MP eos endpoint is not served; phonons: too few materials.)
MP_FETCHERS = {"elastic_constants": fetch_mp_elastic_records}


def _is_finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _level_label(level: Any) -> str | None:
    if not isinstance(level, dict):
        return None
    try:
        label: str = LevelOfTheory(**level).label()
        return label
    except TypeError:
        return None
