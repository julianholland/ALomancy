"""Unit tests for external_property_validation/existing_data.py: linking
labelled stretch/compress frames in a real GlobalDatabase to the structure
they were generated from."""

import logging
from collections.abc import Iterator

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from alomancy.database.global_database import GlobalDatabase
from alomancy.external_property_validation.existing_data import (
    PARENT_DIGEST_KEY,
    STRETCH_CONFIG_TYPE,
    same_structure_scaled,
    stretch_frames_by_parent,
)
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    dft_input_digest,
)
from alomancy.high_accuracy_evaluation.level_of_theory import (
    LevelOfTheory,
    stamp_level_of_theory,
)
from alomancy.initialize.stretch_and_compress import create_stretch_compress_atoms_list

_LEVEL = LevelOfTheory(code="qe", method="PBE", dispersion="none")
_OTHER = LevelOfTheory(code="vasp", method="PBE", dispersion="none")


def _label(atoms_list, level=_LEVEL):
    for atoms in atoms_list:
        atoms.calc = EMT()
        atoms.info["REF_energy"] = atoms.get_potential_energy()
        atoms.arrays["REF_forces"] = atoms.get_forces()
        atoms.calc = None
    return stamp_level_of_theory(atoms_list, level)


def _parent(symbol="Pd", a=3.88, *, cubic=False):
    atoms = bulk(symbol, "fcc", a=a, cubic=cubic)
    atoms.info["config_type"] = "init_MP"
    atoms.info["dft_input_digest"] = dft_input_digest(atoms)
    return atoms


def _stretched(parent, *, link=True, n=5, deformation=0.04):
    frames = create_stretch_compress_atoms_list(parent, deformation, n)
    for frame in frames:
        frame.info.pop("dft_input_digest", None)
        if link:
            frame.info[PARENT_DIGEST_KEY] = parent.info["dft_input_digest"]
    return frames


@pytest.fixture
def db(tmp_path):
    return GlobalDatabase(str(tmp_path / "db"))


def _add(db, atoms_list):
    db.add_structures(atoms_list, split="train", skip_duplicates=False)


def _parents(db):
    return db.get_structures_by_config_type(["init_MP"])


@pytest.fixture
def warnings_seen() -> Iterator[list[str]]:
    messages: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                messages.append(getattr(record, "event", record.getMessage()))

    al_logger = logging.getLogger("alomancy")
    handler = _Collector()
    al_logger.addHandler(handler)
    try:
        yield messages
    finally:
        al_logger.removeHandler(handler)


@pytest.mark.unit
def test_frames_link_by_digest(db):
    pd, cu = _parent(), _parent("Cu", 3.61)
    _add(db, _label([pd, cu]))
    _add(db, _label(_stretched(pd) + _stretched(cu, n=3)))
    parents = _parents(db)
    found = stretch_frames_by_parent(db, parents, level_id=_LEVEL.identity_id())
    by_formula = {
        next(
            p for p in parents if int(p.info["global_db_id"]) == gid
        ).get_chemical_formula(): len(v)
        for gid, v in found.items()
    }
    assert by_formula == {"Pd": 5, "Cu": 3}


@pytest.mark.unit
def test_unlinked_frames_match_geometrically_after_a_small_relaxation(db):
    parent = _parent(cubic=True)
    frames = _stretched(parent, link=False)
    moved = parent.copy()  # the stored parent after its GO moved an atom
    moved.positions[1] += [0.05, 0.0, 0.0]
    _add(db, _label([moved]))
    _add(db, _label(frames))
    (gid,) = stretch_frames_by_parent(db, _parents(db), level_id=_LEVEL.identity_id())
    assert (
        len(
            stretch_frames_by_parent(db, _parents(db), level_id=_LEVEL.identity_id())[
                gid
            ]
        )
        == 5
    )


@pytest.mark.unit
def test_other_structures_do_not_match():
    parent = _parent(cubic=True)
    (frame,) = _stretched(parent, link=False, n=1)
    assert same_structure_scaled(parent, frame)
    sheared = frame.copy()
    sheared.set_cell(
        frame.cell.array + np.array([[0, 0.3, 0], [0, 0, 0], [0, 0, 0]]),
        scale_atoms=True,
    )
    assert not same_structure_scaled(parent, sheared)
    shifted = frame.copy()
    shifted.positions[1] += [0.8, 0.0, 0.0]
    assert not same_structure_scaled(parent, shifted)
    assert not same_structure_scaled(_parent("Cu", 3.61, cubic=True), frame)


@pytest.mark.unit
def test_a_frame_matching_two_parents_is_skipped(db, warnings_seen):
    first, second = _parent(), _parent(a=3.90)  # same structure, other volume
    _add(db, _label([first, second]))
    _add(db, _label(_stretched(first, link=False, n=2)))
    found = stretch_frames_by_parent(db, _parents(db), level_id=_LEVEL.identity_id())
    assert found == {}
    assert "external_property_validation_stretch_ambiguous" in warnings_seen


@pytest.mark.unit
def test_frames_from_another_level_of_theory_are_left_out(db):
    parent = _parent()
    _add(db, _label([parent]))
    _add(
        db,
        _label(_stretched(parent, n=3))
        + _label(_stretched(parent, n=2, deformation=0.02), _OTHER),
    )
    (frames,) = stretch_frames_by_parent(
        db, _parents(db), level_id=_LEVEL.identity_id()
    ).values()
    assert len(frames) == 3
    assert all(np.isfinite(f.info["REF_energy"]) for f in frames)


@pytest.mark.unit
def test_no_parents_no_query(db):
    assert stretch_frames_by_parent(db, [], level_id="x") == {}
    assert STRETCH_CONFIG_TYPE == "init_stretch_compress"


@pytest.mark.unit
def test_surface_slabs_link_to_their_bulk_at_the_same_level(db):
    from alomancy.external_property_validation.existing_data import (
        surface_slabs_by_parent,
    )
    from alomancy.initialize.surfaces import SURFACE_KWARGS_DEFAULTS, build_slabs

    pd, cu = _parent(), _parent("Cu", 3.61)
    _add(db, _label([pd, cu]))
    slabs = build_slabs(pd, SURFACE_KWARGS_DEFAULTS)
    other = build_slabs(cu, SURFACE_KWARGS_DEFAULTS)[:1]
    _add(db, _label(slabs) + _label(other, level=_OTHER))
    found = surface_slabs_by_parent(db, _parents(db), level_id=_LEVEL.identity_id())
    (pd_id,) = [
        int(p.info["global_db_id"])
        for p in _parents(db)
        if p.get_chemical_formula() == "Pd"
    ]
    assert list(found) == [pd_id]
    assert sorted(s.info["slab_key"] for s in found[pd_id]) == sorted(
        s.info["slab_key"] for s in slabs
    )
