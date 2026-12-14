"""The structures external property validation runs on: database structures
of the configured config_types, with their QoI reference records."""

import logging
import os

from ase import Atoms

from alomancy.database.global_database import GlobalDatabase
from alomancy.external_property_validation.config import config_types_with
from alomancy.external_property_validation.references import (
    MP_FETCHERS,
    normalise_records,
    qoi_key,
    upsert_record,
)

logger = logging.getLogger(__name__)

NAME_KEY = "validation_name"
MP_ID_KEY = "mp_id"


def validation_structures(db: GlobalDatabase, config_types: list[str]) -> list[Atoms]:
    """Every structure of *config_types* in *db*, except the starting frames
    of geometry optimisations (geometry_initial) and structures flagged as
    duplicates. Each gets ``info["validation_name"]``
    (``<formula>_<config_type>_<global_db_id>``), which names it in results
    and plots."""
    structures = []
    for atoms in db.get_structures_by_config_type(list(config_types)):
        if atoms.info.get("geometry_initial") or atoms.info.get("is_duplicate"):
            continue
        atoms.info[NAME_KEY] = (
            f"{atoms.get_chemical_formula()}_{atoms.info['config_type']}_"
            f"{atoms.info['global_db_id']}"
        )
        structures.append(atoms)
    return structures


def reference_records(atoms: Atoms, qoi: str) -> list[dict]:
    """The reference records of *qoi* on *atoms* (see references.py)."""
    name = atoms.info.get(NAME_KEY, atoms.get_chemical_formula())
    records: list[dict] = normalise_records(
        atoms.info.get(qoi_key(qoi)), where=f"{name}.{qoi_key(qoi)}"
    )
    return records


def attach_mp_references(db: GlobalDatabase, cfg: dict) -> int:
    """Store Materials Project references on validated structures that have
    an ``mp_id`` and no MP record yet, for the configured tests MP provides
    (MP_FETCHERS). Done once: a structure that has its MP record is never
    fetched again. Returns the number of records stored.

    Without MP_API_KEY nothing is fetched (warning
    ``external_property_validation_mp_skipped``)."""
    wanted = {
        qoi: set(config_types_with(cfg, qoi))
        for qoi in MP_FETCHERS
        if config_types_with(cfg, qoi)
    }
    if not wanted:
        return 0
    all_config_types = sorted(set().union(*wanted.values()))
    todo: dict[str, list[Atoms]] = {}
    for atoms in validation_structures(db, all_config_types):
        mp_id = atoms.info.get(MP_ID_KEY)
        if not mp_id:
            continue
        for qoi, config_types in wanted.items():
            if atoms.info["config_type"] not in config_types:
                continue
            if any(r["source"] == "mp" for r in reference_records(atoms, qoi)):
                continue
            todo.setdefault(qoi, []).append(atoms)
    if not todo:
        return 0
    if not os.environ.get("MP_API_KEY"):
        logger.warning(
            "external property validation: %d structure(s) have an mp_id but "
            "MP_API_KEY is not set; no Materials Project references fetched.",
            sum(len(v) for v in todo.values()),
            extra={"event": "external_property_validation_mp_skipped", "data": {}},
        )
        return 0

    updates: dict[int, dict] = {}
    stored = 0
    for qoi, structures in todo.items():
        fetched = MP_FETCHERS[qoi]([str(a.info[MP_ID_KEY]) for a in structures])
        for atoms in structures:
            record = fetched.get(str(atoms.info[MP_ID_KEY]))
            if record is None:
                continue
            index = int(atoms.info["global_db_id"])
            records = updates.get(index, {}).get(qoi_key(qoi)) or reference_records(
                atoms, qoi
            )
            updates.setdefault(index, {})[qoi_key(qoi)] = upsert_record(records, record)
            stored += 1
        logger.info(
            "external property validation: Materials Project %s references for "
            "%d of %d structure(s).",
            qoi,
            sum(1 for a in structures if str(a.info[MP_ID_KEY]) in fetched),
            len(structures),
        )
    if updates:
        db.set_metadata_bulk(updates)
    return stored
