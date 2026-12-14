"""Unit tests for external_property_validation/structures.py -- which
database structures are validated, their reference records, and storing
Materials Project references on them. Real GlobalDatabase (on tmpfs)."""

import logging
from collections.abc import Iterator

import numpy as np
import pytest
from ase.build import bulk

from alomancy.database.global_database import GlobalDatabase
from alomancy.external_property_validation import structures as st
from alomancy.external_property_validation.config import (
    resolve_external_property_validation_config,
)
from alomancy.external_property_validation.references import (
    MP_LEVEL_OF_THEORY,
    make_record,
)


def _labelled(atoms, config_type, **info):
    atoms.info["config_type"] = config_type
    atoms.info["REF_energy"] = -1.0 * len(atoms)
    atoms.arrays["REF_forces"] = np.zeros((len(atoms), 3))
    atoms.info.update(info)
    return atoms


@pytest.fixture
def db(tmp_path):
    db = GlobalDatabase(str(tmp_path / "db"))
    db.add_structures(
        [
            _labelled(bulk("Pd", "fcc", a=3.9), "init_MP", mp_id="mp-2"),
            _labelled(bulk("Cu", "fcc", a=3.6), "init_MP", mp_id="mp-30"),
            # the starting frame of a geometry optimisation: never validated
            _labelled(bulk("Pd", "fcc", a=3.95), "init_MP", geometry_initial=True),
            _labelled(bulk("Pd", "fcc", a=3.9), "init_crystal"),
            _labelled(bulk("Pd", "fcc", a=3.7), "committee_uncertainty"),
        ],
        split="train",
        skip_duplicates=False,
    )
    return db


@pytest.fixture
def warnings_seen() -> Iterator[list[str]]:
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


def _cfg(properties=("elastic_constants", "eos")):
    return resolve_external_property_validation_config(
        {
            "enabled": True,
            "config_types": {
                "init_MP": list(properties),
                "init_crystal": list(properties),
            },
        }
    )


@pytest.mark.unit
def test_validated_structures_are_the_config_types_without_go_starts(db):
    found = st.validation_structures(db, ["init_MP"])
    assert sorted(a.info[st.NAME_KEY] for a in found) == [
        "Cu_init_MP_1",
        "Pd_init_MP_0",
    ]


@pytest.mark.unit
def test_duplicates_are_not_validated(db):
    db.set_metadata_bulk({0: {"is_duplicate": True}})
    names = [a.info[st.NAME_KEY] for a in st.validation_structures(db, ["init_MP"])]
    assert names == ["Cu_init_MP_1"]


@pytest.mark.unit
def test_reference_records_read_back_from_the_database(db):
    record = make_record(
        {"bulk_modulus_GPa": 180.0}, source="dft", level=MP_LEVEL_OF_THEORY
    )
    db.set_metadata_bulk({3: {"qoi_eos": [record]}})
    (atoms,) = st.validation_structures(db, ["init_crystal"])
    assert st.reference_records(atoms, "eos") == [record]
    assert st.reference_records(atoms, "elastic_constants") == []


def _fake_mp(records_by_id):
    """A Materials Project fetcher answering from *records_by_id*, and the
    ids it was asked for."""
    asked: list[list[str]] = []

    def fetch(mp_ids):
        asked.append(sorted(mp_ids))
        return {i: records_by_id[i] for i in mp_ids if i in records_by_id}

    return fetch, asked


@pytest.mark.unit
def test_mp_references_are_stored_once(db, monkeypatch):
    monkeypatch.setenv("MP_API_KEY", "x")
    record = make_record(
        {"bulk_modulus_hill_GPa": 167.0}, source="mp", level=MP_LEVEL_OF_THEORY
    )
    fetch, asked = _fake_mp({"mp-2": record})
    monkeypatch.setitem(st.MP_FETCHERS, "elastic_constants", fetch)

    assert st.attach_mp_references(db, _cfg()) == 1
    assert asked == [["mp-2", "mp-30"]]  # only init_MP structures carry an mp_id
    pd = next(
        a
        for a in st.validation_structures(db, ["init_MP"])
        if a.info["mp_id"] == "mp-2"
    )
    assert st.reference_records(pd, "elastic_constants") == [record]

    # Cu has no MP elasticity: asked again next time; Pd is not.
    st.attach_mp_references(db, _cfg())
    assert asked[-1] == ["mp-30"]


@pytest.mark.unit
def test_mp_references_need_a_listed_test(db, monkeypatch):
    monkeypatch.setenv("MP_API_KEY", "x")
    fetch, asked = _fake_mp({})
    monkeypatch.setitem(st.MP_FETCHERS, "elastic_constants", fetch)
    assert st.attach_mp_references(db, _cfg(properties=("eos",))) == 0
    assert asked == []


@pytest.mark.unit
def test_without_mp_api_key_nothing_is_fetched_and_it_warns(
    db, monkeypatch, warnings_seen
):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    fetch, asked = _fake_mp({})
    monkeypatch.setitem(st.MP_FETCHERS, "elastic_constants", fetch)
    assert st.attach_mp_references(db, _cfg()) == 0
    assert asked == []
    assert any("MP_API_KEY is not set" in m for m in warnings_seen)
