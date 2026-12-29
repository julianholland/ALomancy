"""Staged initialisation through the workflow (`_initialize_training_set`):
stage 1's DFT relaxes the target structures, stage 2 stretches and rattles
the relaxed results, and each stage has its own results directory."""

import json
import logging

import numpy as np
import pytest
from ase.calculators.emt import EMT

from alomancy.core import active_learning_workflow
from alomancy.core.committee_uncertainty_workflow import CommitteeUncertaintyWorkflow
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    dft_input_digest,
)
from alomancy.mlip.base import installed_trainers

_MODULE = "alomancy.core.active_learning_workflow"
_HPC = {
    "hpc_name": "test-hpc",
    "pre_cmds": [],
    "partitions": ["test"],
    "extras": installed_trainers()[:1],
}
# What the fake DFT does to a relaxed cell: a visible change of volume.
_RELAXED_SCALE = 1.02


def _jobs_dict() -> dict:
    phase = {"max_time": "1H", "hpc": dict(_HPC)}
    initialization = {
        **phase,
        "isolated_atom_kwargs": {"enabled": False},
        "dimer_kwargs": {"enabled": False},
        "trimer_kwargs": {"enabled": False},
        "amorphous_kwargs": {"enabled": False},
        "mp_kwargs": {"enabled": False},
        "crystal_structures_kwargs": {"structures": ["fcc", "bcc", "sc"]},
        "stretch_compress_targets_kwargs": {
            "num_of_stretch_compress_per_target": 3,
            "max_lattice_deformation": 0.05,
        },
        "rattle_target_structures": {
            "enabled": True,
            "num_of_rattled_per_target": 2,
        },
    }
    return {
        "general": {
            "al_workflow": "committee_uncertainty",
            "elements": ["Pt"],
            "num_of_al_loops": 1,
            "plots": False,
            "dataset_kwargs": {
                "target_config_types": ["init_crystal"],
                "test_ratio": 0.2,
            },
            "committee_uncertainty_kwargs": {"num_of_models_in_committee": 3},
        },
        "initialization": initialization,
        "training": {**phase, "trainer": installed_trainers()[0]},
        "structure_generation": dict(phase),
        "high_accuracy_evaluation": {
            "max_time": "10m",
            "max_vdw_volume_ratio": None,
            "hpc": dict(_HPC),
            "evaluator": "qe",
        },
    }


class _FakeDFT:
    """The orchestrator's contract with EMT labels: each result keeps its
    input's info and digest; stage 1's crystals come back with a relaxed
    (scaled) cell; structures in *fail* (crystal_structure) get no result."""

    def __init__(self, fail=()):
        self.calls: list[tuple[str, list]] = []
        self.fail = set(fail)

    def __call__(self, structures, _config, *, base_name, **_kwargs):
        self.calls.append((base_name, list(structures)))
        out = []
        for atoms in structures:
            if atoms.info.get("crystal_structure") in self.fail:
                continue
            result = atoms.copy()
            result.info["dft_input_digest"] = dft_input_digest(atoms)
            if result.info.get("config_type") == "init_crystal":
                result.set_cell(result.cell.array * _RELAXED_SCALE, scale_atoms=True)
            result.calc = EMT()
            result.info["REF_energy"] = result.get_potential_energy()
            result.arrays["REF_forces"] = result.get_forces()
            result.calc = None
            out.append(result)
        return out


def _records():
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    return records, handler


def _run(monkeypatch, shared_db, fake, jobs_dict=None):
    wf = CommitteeUncertaintyWorkflow(jobs_dict=jobs_dict or _jobs_dict())
    wf.db = shared_db
    monkeypatch.setattr(f"{_MODULE}._evaluator_orchestrate", fake)
    records, handler = _records()
    active_learning_workflow.logger.addHandler(handler)
    try:
        wf._initialize_training_set("initialization")
    finally:
        active_learning_workflow.logger.removeHandler(handler)
    return records


def _events(records, code):
    return [r for r in records if getattr(r, "event", None) == code]


@pytest.mark.unit
def test_stage_2_builds_on_stage_1_results(shared_db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = _FakeDFT()
    records = _run(monkeypatch, shared_db, fake)

    assert [name for name, _ in fake.calls] == [
        "initialization",
        "initialization_stage_2",
    ]
    stage_1, stage_2 = (structures for _, structures in fake.calls)
    # Isolated atoms are always made (the trainer's reference energies).
    assert {a.info["config_type"] for a in stage_1} == {"init_crystal", "IsolatedAtom"}
    assert sorted(a.info["config_type"] for a in stage_2) == sorted(
        ["init_stretch_compress"] * 6 + ["init_rattle"] * 6
    )
    # The relaxed cell, not the generated one, is scaled (0.95 and 1.05;
    # the 1.0 copy would repeat the parent and isn't made).
    relaxed = {
        a.info["crystal_structure"]: a.get_volume() / len(a)
        for a in shared_db.get_structures_by_config_type(["init_crystal"])
    }
    for frame in stage_2:
        if frame.info["config_type"] == "init_stretch_compress":
            scale = float(frame.info["deformation"])
            assert scale in (0.95, 1.05)
            assert frame.get_volume() / len(frame) == pytest.approx(
                relaxed[frame.info["crystal_structure"]] * scale**3
            )
    generated_fcc = next(a for a in stage_1 if a.info.get("crystal_structure") == "fcc")
    assert relaxed["fcc"] == pytest.approx(
        generated_fcc.get_volume() / len(generated_fcc) * _RELAXED_SCALE**3
    )
    assert len(_events(records, "initialization_stage_started")) == 2
    assert len(_events(records, "initialization_stage_done")) == 2
    assert shared_db.size == len(stage_1) + 12


@pytest.mark.unit
def test_a_restart_runs_no_stage_again(shared_db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run(monkeypatch, shared_db, _FakeDFT())
    size = shared_db.size
    again = _FakeDFT()
    _run(monkeypatch, shared_db, again)
    assert again.calls == []
    assert shared_db.size == size


@pytest.mark.unit
def test_a_restart_in_stage_2_runs_only_stage_2(shared_db, tmp_path, monkeypatch):
    """The run stopped after stage 1 was stored."""
    monkeypatch.chdir(tmp_path)
    first = _FakeDFT()

    def stop_in_stage_2(structures, config, *, base_name, **kwargs):
        if base_name != "initialization":
            raise KeyboardInterrupt
        return first(structures, config, base_name=base_name, **kwargs)

    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, shared_db, stop_in_stage_2)
    resumed = _FakeDFT()
    _run(monkeypatch, shared_db, resumed)
    assert [name for name, _ in resumed.calls] == ["initialization_stage_2"]


@pytest.mark.unit
def test_a_failed_parent_gets_no_children(shared_db, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = _FakeDFT(fail={"sc"})
    records = _run(monkeypatch, shared_db, fake)
    stage_2 = fake.calls[1][1]
    assert {a.info["crystal_structure"] for a in stage_2} == {"fcc", "bcc"}
    (event,) = _events(records, "initialization_parent_failed")
    assert event.data == {"stage": 1, "n": 1}
    assert np.isfinite(
        [a.info["REF_energy"] for a in shared_db.get_all_as_atoms()]
    ).all()


def _surface_jobs_dict() -> dict:
    jobs = _jobs_dict()
    init = jobs["initialization"]
    init["crystal_structures_kwargs"] = {"enabled": False}
    init["stretch_compress_targets_kwargs"] = {"enabled": False}
    init["rattle_target_structures"]["num_of_rattled_per_target"] = 1
    init["surface_kwargs"] = {
        "enabled": True,
        "bulk_sources": {"materials_project": False, "config_types": ["my_bulk"]},
    }
    jobs["general"]["dataset_kwargs"]["target_config_types"] = ["init_surface"]
    return jobs


@pytest.mark.unit
@pytest.mark.slow
def test_surfaces_run_bulk_then_slabs_then_their_copies(
    shared_db, tmp_path, monkeypatch
):
    """The user's bulk is relaxed (stage 1), slabs are cut from the result
    (stage 2) and rattled (stage 3, init_surface is a target)."""
    from ase.build import bulk

    monkeypatch.chdir(tmp_path)
    mine = bulk("Pt", "fcc", a=3.95)
    mine.info.update(config_type="my_bulk", REF_energy=-6.0, dft_input_digest="mine")
    mine.arrays["REF_forces"] = np.zeros((1, 3))
    shared_db.add_structures([mine])
    fake = _FakeDFT()
    records = _run(monkeypatch, shared_db, fake, _surface_jobs_dict())

    names = [name for name, _ in fake.calls]
    assert names == [
        "initialization",
        "initialization_stage_2",
        "initialization_stage_3",
    ]
    stage_1, stage_2, stage_3 = (structures for _, structures in fake.calls)
    assert "init_surface_bulk" in {a.info["config_type"] for a in stage_1}
    assert {a.info["config_type"] for a in stage_2} == {"init_surface"}
    assert {a.info["miller_index"] for a in stage_2} == {"1 0 0", "1 1 0", "1 1 1"}
    for slab in stage_2:
        assert slab.pbc.tolist() == [True, True, False]
        assert slab.constraints  # the frozen centre goes to DFT
    assert [a.info["config_type"] for a in stage_3] == ["init_rattle"] * len(stage_2)
    assert all(a.pbc.tolist() == [True, True, False] for a in stage_3)
    assert all(a.info["dipole_correction"] for a in stage_3)
    assert len(_events(records, "initialization_stage_done")) == 3
    # The DFT surface energies of the slabs, from the database.
    (result,) = json.loads(
        (tmp_path / "results" / "initialization" / "surface_energies.json").read_text()
    ).values()
    assert {k.split("|")[0] for k in result["surface_energy_J_m2"]} == {
        "1 0 0",
        "1 1 0",
        "1 1 1",
    }
    assert all(g > 0 for g in result["surface_energy_J_m2"].values())
