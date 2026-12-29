"""Staged initialisation (initialize/stages.py): stretch/compress and rattle
are built in a later stage from the targets' relaxed DFT geometries in the
database."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from alomancy.initialize.initialiser_interface import (
    compute_needs,
    generate,
    last_stage,
    projected_test_counts,
)
from alomancy.initialize.stages import (
    PARENT_DIGEST_KEY,
    parent_structures,
    stage_name,
    stretch_deformations,
)

_STAGE_1_OFF = {
    "isolated_atom_kwargs": {"enabled": False},
    "dimer_kwargs": {"enabled": False},
    "trimer_kwargs": {"enabled": False},
    "amorphous_kwargs": {"enabled": False},
    "mp_kwargs": {"enabled": False},
    "crystal_structures_kwargs": {"enabled": False},
}


def _config(n_stretch=3, n_rattle=2, **extra):
    return {
        **_STAGE_1_OFF,
        "stretch_compress_targets_kwargs": {
            "enabled": n_stretch > 0,
            "num_of_stretch_compress_per_target": max(n_stretch, 1),
            "max_lattice_deformation": 0.1,
        },
        "rattle_target_structures": {
            "enabled": n_rattle > 0,
            "num_of_rattled_per_target": max(n_rattle, 1),
        },
        **extra,
    }


def _labelled(atoms: Atoms, config_type: str, digest: str, energy=-6.0) -> Atoms:
    atoms = atoms.copy()
    atoms.info.update(
        config_type=config_type,
        REF_energy=energy,
        dft_input_digest=digest,
    )
    atoms.arrays["REF_forces"] = np.zeros((len(atoms), 3))
    return atoms


def _relaxed_pt(a=3.97) -> Atoms:
    """An MP structure after its DFT cell relaxation (a moved from 3.92)."""
    atoms = _labelled(bulk("Pt", "fcc", a=a), "init_MP", "digest-pt")
    atoms.info["mp_id"] = "mp-126"
    atoms.info["relax_cell"] = True
    atoms.info["needs_relaxation"] = True
    return atoms


_LABELLED = iter(range(10**6))


def _label(frames: list[Atoms]) -> list[Atoms]:
    """The children as DFT returns them: labelled, keeping their info."""
    out = []
    for frame in frames:
        i = next(_LABELLED)
        f = frame.copy()
        f.info["REF_energy"] = -5.0 - 0.01 * i
        f.info["dft_input_digest"] = f"child-{i}"
        f.arrays["REF_forces"] = np.zeros((len(f), 3))
        out.append(f)
    return out


def _stage_2(db, config, targets=("init_MP",), tmp_path=None, seed=803):
    needs = compute_needs(
        db, config, ["Pt"], stage=2, target_config_types=list(targets)
    )
    frames = generate(
        config,
        base_name=stage_name(2),
        name="initialization",
        elements=["Pt"],
        needs=needs,
        seed=seed,
        stage=2,
    )
    return needs, frames


# --- stage bookkeeping -----------------------------------------------------


@pytest.mark.unit
def test_the_undeformed_copy_is_never_made():
    assert stretch_deformations(3, 0.1) == ["0.900", "1.100"]
    assert stretch_deformations(4, 0.1) == ["0.900", "0.967", "1.033", "1.100"]
    assert stretch_deformations(1, 0.0) == []


@pytest.mark.unit
def test_stage_names_keep_the_first_stage_directory():
    assert stage_name(1) == "initialization"
    assert stage_name(2) == "initialization_stage_2"
    with pytest.raises(ValueError, match="start at 1"):
        stage_name(0)


@pytest.mark.unit
def test_a_second_stage_only_with_a_derived_block_and_a_stage_1_target():
    assert last_stage(_config(), ["init_MP"]) == 2
    assert last_stage(_config(n_stretch=0, n_rattle=0), ["init_MP"]) == 1
    # A target no initialisation block makes (AL structures, imports) has
    # no stage, so nothing is derived from it.
    assert last_stage(_config(), ["md_generated"]) == 1
    assert last_stage(_config(), []) == 1


# --- stage 2 builds on the relaxed parents ---------------------------------


@pytest.mark.unit
def test_children_are_built_from_the_relaxed_parent(shared_db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = _relaxed_pt()
    shared_db.add_structures([parent])
    _, frames = _stage_2(shared_db, _config())

    stretched = [f for f in frames if f.info["config_type"] == "init_stretch_compress"]
    rattled = [f for f in frames if f.info["config_type"] == "init_rattle"]
    # Three scalings (0.9, 1.0, 1.1) less the 1.0 copy, which would repeat
    # the relaxed parent.
    assert len(stretched) == 2 and len(rattled) == 2
    assert sorted(f.info["deformation"] for f in stretched) == ["0.900", "1.100"]
    # The relaxed cell (a = 3.97), not MP's, is the one scaled.
    volumes = sorted(f.get_volume() for f in stretched)
    assert volumes[0] == pytest.approx(parent.get_volume() * 0.9**3)
    assert volumes[1] == pytest.approx(parent.get_volume() * 1.1**3)
    for frame in frames:
        assert frame.info[PARENT_DIGEST_KEY] == "digest-pt"
        assert frame.info["parent_config_type"] == "init_MP"
        assert frame.info["mp_id"] == "mp-126"
        # Labels and relaxation settings are never inherited.
        assert "REF_energy" not in frame.info
        assert "REF_forces" not in frame.arrays
        assert "relax_cell" not in frame.info
        assert frame.info["needs_relaxation"] is False
    # A 1-atom cell is rattled as a 2x2x2 supercell of the relaxed cell.
    assert np.allclose(rattled[0].cell.array, parent.cell.array * 2)
    assert (tmp_path / "results" / stage_name(2)).is_dir()


@pytest.mark.unit
def test_a_restart_makes_only_what_is_missing(shared_db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shared_db.add_structures([_relaxed_pt()])
    _, frames = _stage_2(shared_db, _config())
    stretched = [f for f in frames if f.info["config_type"] == "init_stretch_compress"]
    rattled = [f for f in frames if f.info["config_type"] == "init_rattle"]

    # One stretch and one rattle came back from DFT (the others failed).
    shared_db.add_structures(_label([stretched[0], rattled[0]]))
    needs, again = _stage_2(shared_db, _config())
    (need,) = needs["derived"]
    assert need["stretch"] == stretch_deformations(3, 0.1)[1:]
    assert need["rattle"] == 1 and need["rattle_offset"] == 1
    new_rattle = [f for f in again if f.info["config_type"] == "init_rattle"]
    assert len(new_rattle) == 1
    # A new perturbation (seed + 1), not the one already labelled.
    assert not np.allclose(new_rattle[0].positions, rattled[0].positions)

    shared_db.add_structures(_label(again))
    needs, _ = _stage_2(shared_db, _config())
    assert needs["derived"] == []


@pytest.mark.unit
def test_frames_from_before_the_link_still_count(shared_db, tmp_path, monkeypatch):
    """A run started before staging stretched and rattled its targets in
    the same pass, so its rattled frames carry no parent link and its
    parent's cell never relaxed: restarting it makes no new copies."""
    monkeypatch.chdir(tmp_path)
    parent = _relaxed_pt(a=3.92)
    shared_db.add_structures([parent])
    legacy = []
    for scale in (0.9, 1.0, 1.1):
        frame = bulk("Pt", "fcc", a=3.92 * scale)
        frame.info.update(config_type="init_stretch_compress", deformation=scale)
        legacy.append(frame)
    for seed in (803, 804):
        frame = bulk("Pt", "fcc", a=3.92).repeat((2, 2, 2))
        frame.rattle(0.08, seed=seed)
        frame.info.update(config_type="init_rattle")
        legacy.append(frame)
    shared_db.add_structures(_label(legacy))
    needs, _ = _stage_2(shared_db, _config())
    assert needs["derived"] == []


@pytest.mark.unit
def test_only_labelled_targets_of_the_earlier_stage_are_parents(shared_db):
    starting = _labelled(bulk("Pt", "fcc", a=4.1), "init_MP", "digest-start")
    starting.info["geometry_initial"] = True
    dimer = _labelled(
        Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.4]], cell=[10] * 3),
        "init_dimer",
        "d",
    )
    al = _labelled(bulk("Pt", "fcc", a=3.8), "md_generated", "md")
    shared_db.add_structures([_relaxed_pt(), starting, dimer, al])
    parents = parent_structures(
        shared_db, ["init_MP", "md_generated", "init_stretch_compress"], 2
    )
    assert [p.info["dft_input_digest"] for p in parents] == ["digest-pt"]
    assert parent_structures(shared_db, ["init_MP"], 3) == []


@pytest.mark.unit
def test_a_single_atom_in_vacuum_is_stretched_but_never_rattled(
    shared_db, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    atom = _labelled(Atoms("Pt", cell=[10] * 3), "IsolatedAtom", "digest-atom")
    shared_db.add_structures([atom])
    needs, frames = _stage_2(shared_db, _config(), targets=["IsolatedAtom"])
    (need,) = needs["derived"]
    assert need["rattle"] == 0
    assert {f.info["config_type"] for f in frames} == {"init_stretch_compress"}


@pytest.mark.unit
def test_molecules_reach_stretch_compress_through_target_config_types(
    shared_db, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    co = molecule("CO")
    co.center(vacuum=5.0)
    shared_db.add_structures([_labelled(co, "init_molecule", "digest-co")])
    _, frames = _stage_2(shared_db, _config(n_rattle=0), targets=["init_molecule"])
    assert [f.info["config_type"] for f in frames] == ["init_stretch_compress"] * 2


@pytest.mark.unit
def test_a_later_stage_needs_compute_needs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="compute_needs"):
        generate(
            _config(),
            base_name=stage_name(2),
            name="initialization",
            elements=["Pt"],
            stage=2,
        )


@pytest.mark.unit
def test_projection_counts_the_copies_of_targets_about_to_go_to_dft():
    pt = bulk("Pt", "fcc", a=3.92)
    pt.info["config_type"] = "init_MP"
    atom = Atoms("Pt", cell=[10] * 3)
    atom.info["config_type"] = "IsolatedAtom"
    stretched = pt.copy()
    stretched.info["config_type"] = "init_stretch_compress"
    counts = projected_test_counts(
        _config(n_stretch=4, n_rattle=2),
        [pt, atom, stretched],
        ["init_MP", "IsolatedAtom", "init_stretch_compress"],
    )
    # Two parents stretched; only the periodic one rattled; a derived
    # structure is never a parent.
    assert counts == {"init_stretch_compress": 8, "init_rattle": 2}
    # With an odd count, the scaling of 1 isn't made (it is the parent).
    odd = projected_test_counts(_config(n_stretch=5, n_rattle=0), [pt], ["init_MP"])
    assert odd == {"init_stretch_compress": 4}
