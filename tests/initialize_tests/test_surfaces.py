"""Surface initialisation (initialize/surfaces.py): slabs of the relaxed
bulk structures, every Miller index and termination, smallest cells."""

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms

from alomancy.initialize import surfaces
from alomancy.initialize.initialiser_interface import (
    compute_needs,
    generate,
    last_stage,
    validate_kwargs,
)
from alomancy.initialize.stages import PARENT_DIGEST_KEY, stage_name
from alomancy.initialize.surfaces import (
    build_slabs,
    resolve_surface_kwargs,
    surface_bulks,
)
from alomancy.utils.dataset_curation import structure_domain

_ON = {"enabled": True}


def _kwargs(**overrides) -> dict:
    return resolve_surface_kwargs({**_ON, **overrides})


def _labelled(atoms: Atoms, config_type: str, digest: str, energy: float) -> Atoms:
    atoms = atoms.copy()
    atoms.info.update(
        config_type=config_type, REF_energy=energy, dft_input_digest=digest
    )
    atoms.arrays["REF_forces"] = np.zeros((len(atoms), 3))
    return atoms


def _by_index(slabs):
    out: dict[str, list] = {}
    for slab in slabs:
        out.setdefault(slab.info["miller_index"], []).append(slab)
    return out


# --- slabs -------------------------------------------------------------------


@pytest.mark.unit
def test_pt_slabs_are_the_smallest_cells():
    pt = _labelled(bulk("Pt", "fcc", a=3.92), "init_MP", "pt", -6.0)
    slabs = _by_index(build_slabs(pt, _kwargs()))
    assert sorted(slabs) == ["1 0 0", "1 1 0", "1 1 1"]
    # One termination each, at the primitive surface cell of a = 3.92.
    areas = {k: v[0].info["surface_area"] for k, v in slabs.items() if len(v) == 1}
    assert areas == pytest.approx(
        {
            "1 0 0": 3.92**2 / 2,
            "1 1 0": 3.92**2 / np.sqrt(2),
            "1 1 1": 3.92**2 * np.sqrt(3) / 4,
        }
    )


@pytest.mark.unit
def test_slab_geometry_and_flags():
    pt = _labelled(bulk("Pt", "fcc", a=3.92), "init_MP", "pt", -6.0)
    pt.info["mp_id"] = "mp-126"
    for slab in build_slabs(pt, _kwargs()):
        assert slab.pbc.tolist() == [True, True, False]
        cell = slab.cell.array
        # a along x, surface normal along z.
        assert cell[0, 1:] == pytest.approx([0, 0])
        assert cell[2, :2] == pytest.approx([0, 0])
        z = slab.positions[:, 2]
        assert z.max() - z.min() >= 10.0 - 1e-6
        assert cell[2, 2] - (z.max() - z.min()) == pytest.approx(15.0)
        info = slab.info
        assert info["config_type"] == "init_surface"
        assert info["domain"] == "surface" and structure_domain(slab) == "surface"
        assert info["dipole_correction"] is True
        assert info["needs_relaxation"] is True
        assert info["stoichiometric"] is True and info["symmetric_slab"] is True
        assert info[PARENT_DIGEST_KEY] == "pt" and info["mp_id"] == "mp-126"
        # The frozen atoms are the central third of the slab.
        (constraint,) = slab.constraints
        assert isinstance(constraint, FixAtoms)
        frozen = set(constraint.index.tolist())
        centre = 0.5 * (z.max() + z.min())
        half = (z.max() - z.min()) / 6
        assert frozen == {
            i for i, zi in enumerate(z) if abs(zi - centre) <= half + 1e-6
        }
        assert 0 < len(frozen) < len(slab)


@pytest.mark.unit
def test_freezing_can_be_switched_off():
    pt = _labelled(bulk("Pt", "fcc", a=3.92), "init_MP", "pt", -6.0)
    assert all(not s.constraints for s in build_slabs(pt, _kwargs(freeze_centre=False)))


@pytest.mark.unit
def test_nacl_111_has_both_polar_terminations():
    nacl = _labelled(bulk("NaCl", "rocksalt", a=5.6), "init_MP", "nacl", -7.0)
    slabs = _by_index(build_slabs(nacl, _kwargs()))
    polar = slabs["1 1 1"]
    assert sorted(s.info["termination"] for s in polar) == ["Na5Cl6", "Na6Cl5"]
    assert all(not s.info["stoichiometric"] for s in polar)
    assert all(s.info["symmetric_slab"] for s in polar)
    assert len({s.info["slab_key"] for s in polar}) == 2
    assert all(s.info["stoichiometric"] for s in slabs["1 0 0"] + slabs["1 1 0"])


@pytest.mark.unit
@pytest.mark.slow
def test_a_higher_miller_index_adds_facets():
    pt = _labelled(bulk("Pt", "fcc", a=3.92), "init_MP", "pt", -6.0)
    indices = {
        s.info["miller_index"] for s in build_slabs(pt, _kwargs(max_miller_index=2))
    }
    assert {"2 1 0", "2 1 1", "2 2 1"} <= indices


# --- bulks -------------------------------------------------------------------


@pytest.mark.unit
def test_bulks_are_the_lowest_energy_element_and_on_hull_compounds(shared_db):
    fcc = _labelled(bulk("Pt", "fcc", a=3.92), "init_MP", "fcc", -6.0)
    bcc = _labelled(bulk("Pt", "bcc", a=3.11), "init_MP", "bcc", -5.9)
    stable = _labelled(bulk("NaCl", "rocksalt", a=5.6), "init_MP", "nacl", -7.0)
    stable.info["mp_energy_above_hull"] = 0.0
    above = _labelled(bulk("NaCl", "zincblende", a=6.0), "init_MP", "zb", -6.5)
    above.info["mp_energy_above_hull"] = 0.05
    starting = _labelled(bulk("Pt", "fcc", a=4.1), "init_MP", "fcc", -7.0)
    starting.info["geometry_initial"] = True
    shared_db.add_structures([fcc, bcc, stable, above, starting])
    chosen = surface_bulks(shared_db, _kwargs())
    assert sorted(a.info["dft_input_digest"] for a in chosen) == ["fcc", "nacl"]


@pytest.mark.unit
def test_formulas_keep_only_the_named_bulks(shared_db):
    """Pd + bromobenzene: only Pd gets surfaces, not carbon or PdBr2.
    Formulas compare reduced (ClNa4 and NaCl are the same bulk)."""
    pd = _labelled(bulk("Pd", "fcc", a=3.89), "init_MP", "pd", -5.2)
    diamond = _labelled(bulk("C", "diamond", a=3.57), "init_MP", "c", -9.0)
    salt = _labelled(bulk("NaCl", "rocksalt", a=5.6), "init_MP", "nacl", -7.0)
    salt.info["mp_energy_above_hull"] = 0.0
    shared_db.add_structures([pd, diamond, salt])
    only_pd = surface_bulks(shared_db, _kwargs(formulas=["Pd"]))
    assert [a.info["dft_input_digest"] for a in only_pd] == ["pd"]
    both = surface_bulks(shared_db, _kwargs(formulas=["Pd", "Na4Cl4"]))
    assert sorted(a.info["dft_input_digest"] for a in both) == ["nacl", "pd"]
    candidates = surfaces.candidate_bulks([pd, diamond, salt], _kwargs(formulas=["Pd"]))
    assert [a.info["dft_input_digest"] for a in candidates] == ["pd"]


@pytest.mark.unit
def test_slabs_are_geometry_only_so_molecules_can_be_added(tmp_path):
    """pymatgen's site properties (bulk_wyckoff, strings) would become
    per-atom arrays that break the extxyz file once atoms are added."""
    from ase.build import molecule
    from ase.io import read, write

    pd = _labelled(bulk("Pd", "fcc", a=3.89), "init_MP", "pd", -5.2)
    slab = build_slabs(pd, _kwargs())[0]
    assert set(slab.arrays) == {"numbers", "positions"}
    with_water = slab.copy()
    with_water.extend(molecule("H2O"))
    write(tmp_path / "slab.xyz", with_water, format="extxyz")
    assert len(read(tmp_path / "slab.xyz")) == len(slab) + 3


@pytest.mark.unit
def test_a_compound_without_hull_energy_warns(shared_db):
    old = _labelled(bulk("NaCl", "rocksalt", a=5.6), "init_MP", "nacl", -7.0)
    shared_db.add_structures([old])
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    surfaces.logger.addHandler(handler)
    try:
        assert surface_bulks(shared_db, _kwargs()) == []
    finally:
        surfaces.logger.removeHandler(handler)
    assert [getattr(r, "event", None) for r in records] == ["surface_bulk_hull_unknown"]


@pytest.mark.unit
def test_slabs_over_the_atom_cap_are_left_out_with_a_warning():
    pt = _labelled(bulk("Pt", "fcc", a=3.92), "init_MP", "pt", -6.0)
    sizes = {s.info["miller_index"]: len(s) for s in build_slabs(pt, _kwargs())}
    cap = min(sizes.values())
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    surfaces.logger.addHandler(handler)
    try:
        kept = build_slabs(pt, _kwargs(max_num_of_atoms=cap))
        quiet = build_slabs(pt, _kwargs(max_num_of_atoms=cap), warn=False)
        uncapped = build_slabs(pt, _kwargs(max_num_of_atoms=None))
    finally:
        surfaces.logger.removeHandler(handler)
    assert all(len(s) <= cap for s in kept)
    assert {s.info["miller_index"] for s in kept} == {
        k for k, n in sizes.items() if n <= cap
    }
    assert len(quiet) == len(kept)
    assert len(uncapped) == len(sizes)
    assert [getattr(r, "event", None) for r in records] == ["surface_slab_too_large"]


# --- stages ------------------------------------------------------------------


def _config(**surface) -> dict:
    return {
        "isolated_atom_kwargs": {"enabled": False},
        "dimer_kwargs": {"enabled": False},
        "trimer_kwargs": {"enabled": False},
        "amorphous_kwargs": {"enabled": False},
        "mp_kwargs": {"enabled": False},
        "crystal_structures_kwargs": {"enabled": False},
        "stretch_compress_targets_kwargs": {"enabled": False},
        "surface_kwargs": {
            "enabled": True,
            "bulk_sources": {"materials_project": False, "config_types": ["my_bulk"]},
            **surface,
        },
    }


def _stage(db, config, stage):
    needs = compute_needs(db, config, ["Pt"], stage=stage, target_config_types=[])
    return needs, generate(
        config,
        base_name=stage_name(stage),
        name="initialization",
        elements=["Pt"],
        needs=needs,
        stage=stage,
    )


def _as_labelled(frames, prefix):
    return [
        _labelled(f, f.info["config_type"], f"{prefix}{i}", -5.0)
        for i, f in enumerate(frames)
    ]


@pytest.mark.unit
@pytest.mark.slow
def test_user_bulks_are_relaxed_then_cut(shared_db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mine = _labelled(bulk("Pt", "fcc", a=3.95), "my_bulk", "mine", -6.0)
    shared_db.add_structures([mine])
    config = _config()
    assert last_stage(config, []) == 2

    _, stage_1 = _stage(shared_db, config, 1)
    # Isolated atoms are always made (the trainer's reference energies).
    (copy,) = [a for a in stage_1 if a.info["config_type"] == "init_surface_bulk"]
    assert copy.info["config_type"] == "init_surface_bulk"
    assert copy.info["relax_cell"] is True and copy.info["needs_relaxation"] is True
    assert copy.info[PARENT_DIGEST_KEY] == "mine"
    labelled = _as_labelled(stage_1, "bulk")
    shared_db.add_structures(labelled)
    (relaxed,) = [a for a in labelled if a.info["config_type"] == "init_surface_bulk"]
    assert compute_needs(shared_db, config, ["Pt"], stage=1)["surface_bulks"] == []

    _, slabs = _stage(shared_db, config, 2)
    assert {s.info["miller_index"] for s in slabs} == {"1 0 0", "1 1 0", "1 1 1"}
    assert {s.info[PARENT_DIGEST_KEY] for s in slabs} == {
        relaxed.info["dft_input_digest"]
    }
    # A restart with the slabs labelled cuts nothing again.
    shared_db.add_structures(_as_labelled(slabs[:2], "slab"))
    _, again = _stage(shared_db, config, 2)
    assert [s.info["slab_key"] for s in again] == [slabs[2].info["slab_key"]]
    shared_db.add_structures(_as_labelled(again, "late"))
    assert compute_needs(shared_db, config, ["Pt"], stage=2)["surfaces"] == []


@pytest.mark.unit
def test_rattled_slabs_are_a_third_stage_and_stay_slabs(
    shared_db, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config = {
        **_config(),
        "rattle_target_structures": {"enabled": True, "num_of_rattled_per_target": 1},
    }
    assert last_stage(config, ["init_surface"]) == 3
    pt = _labelled(bulk("Pt", "fcc", a=3.92), "init_surface_bulk", "pt", -6.0)
    slab = build_slabs(pt, _kwargs())[0]
    shared_db.add_structures(_as_labelled([slab], "slab"))
    needs = compute_needs(
        shared_db, config, ["Pt"], stage=3, target_config_types=["init_surface"]
    )
    (rattled,) = generate(
        config,
        base_name=stage_name(3),
        name="initialization",
        elements=["Pt"],
        needs=needs,
        stage=3,
    )
    assert rattled.info["config_type"] == "init_rattle"
    assert rattled.pbc.tolist() == [True, True, False]
    assert rattled.info["dipole_correction"] is True
    assert structure_domain(rattled) == "surface"
    assert not rattled.constraints


@pytest.mark.unit
def test_named_bulks_must_exist_and_be_periodic(shared_db):
    with pytest.raises(ValueError, match="matches no labelled structure"):
        compute_needs(shared_db, _config(), ["Pt"])
    flat = _labelled(
        Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.4]], cell=[10] * 3),
        "my_bulk",
        "d",
        -1.0,
    )
    shared_db.add_structures([flat])
    with pytest.raises(ValueError, match="periodic in x, y and z"):
        compute_needs(shared_db, _config(), ["Pt"])


# --- validation --------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("surface", "match"),
    [
        ({"bulk_sources": {"materials_project": False}}, "needs a bulk source"),
        ({"bulk_sources": {"oqmd": True}}, "takes materials_project"),
        ({"max_miller_index": 0}, "max_miller_index"),
        ({"vacuum": -1}, "vacuum"),
        ({"freeze_fraction": 1.0}, "freeze_fraction"),
        ({"bulk_sources": {"config_types": "my_bulk"}}, "list of config_types"),
        ({"max_num_of_atoms": 0}, "max_num_of_atoms"),
        ({"formulas": "Pd"}, "list of formulas"),
        ({"formulas": []}, "list of formulas"),
        ({"formulas": ["Pdd"]}, "not a chemical formula"),
    ],
)
def test_surface_settings_are_checked_at_construction(surface, match):
    config = {"surface_kwargs": {"enabled": True, **surface}}
    with pytest.raises(ValueError, match=match):
        validate_kwargs(config, elements=["Pt"])


@pytest.mark.unit
def test_materials_project_bulks_need_mp_kwargs():
    config = {"mp_kwargs": {"enabled": False}, "surface_kwargs": {"enabled": True}}
    with pytest.raises(ValueError, match="mp_kwargs enabled"):
        validate_kwargs(config, elements=["Pt"])
    validate_kwargs({"surface_kwargs": {"enabled": True}}, elements=["Pt"])


@pytest.mark.unit
def test_surfaces_need_periodic_boundary_conditions():
    with pytest.raises(ValueError, match="surface_kwargs"):
        validate_kwargs(
            {"surface_kwargs": {"enabled": True}},
            elements=["Pt"],
            evaluator_supports_periodic=False,
        )


@pytest.mark.unit
def test_the_test_set_projection_counts_slabs_before_any_dft():
    """With init_surface as the only target, the check before stage 1's
    DFT must see the slabs stage 2 will cut, or it raises."""
    from alomancy.initialize.initialiser_interface import projected_test_counts

    fcc = bulk("Pt", "fcc", a=3.92)
    fcc.info.update(config_type="init_MP", mp_energy_above_hull=0.0)
    bcc = bulk("Pt", "bcc", a=3.11)
    bcc.info.update(config_type="init_MP", mp_energy_above_hull=0.1)
    config = {
        "surface_kwargs": {"enabled": True},
        "stretch_compress_targets_kwargs": {"enabled": False},
        "rattle_target_structures": {"enabled": True, "num_of_rattled_per_target": 2},
    }
    counts = projected_test_counts(config, [fcc, bcc], ["init_surface"])
    # fcc only (the lowest above hull): (100), (110), (111), rattled twice.
    assert counts == {"init_surface": 3, "init_rattle": 6}
