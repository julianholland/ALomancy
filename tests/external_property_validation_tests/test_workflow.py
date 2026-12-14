"""general.external_property_validation in the workflow
(ActiveLearningWorkflow): resolved and checked at construction, the DFT
references computed before the first loop, and the validation phase at the
end of a loop / of the final training.

The DFT orchestrator is remote; EMT labels the frames in its place (the
same REF_* labels and level-of-theory stamp it writes). The model is EMT
through a registered backend-free trainer."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import BFGS

from alomancy import registry
from alomancy.core import active_learning_workflow as alw
from alomancy.core.active_learning_workflow import LoopContext
from alomancy.core.committee_uncertainty_workflow import CommitteeUncertaintyWorkflow
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    dft_input_digest,
)
from alomancy.high_accuracy_evaluation.level_of_theory import (
    LevelOfTheory,
    stamp_level_of_theory,
)

from . import _trainers

_LEVEL = LevelOfTheory(code="qe", method="PBE", dispersion="none")
_SECTION = {
    "enabled": True,
    "config_types": {"init_crystal": ["eos"]},
}
# eos on init_crystal, its reference computed with the (EMT) evaluator.
_RECALCULATE = {"config_types": {"init_crystal": [{"eos": {"recalculate": True}}]}}


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        registry._REGISTRY["mlip_trainer"],
        _trainers.EMTTrainer.NAME,
        {"module": _trainers.__name__, "entry_points": {"trainer_class": "EMTTrainer"}},
    )


@pytest.fixture
def events() -> Iterator[list[str]]:
    seen: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                seen.append(getattr(record, "event", ""))

    al_logger = logging.getLogger("alomancy")
    handler = _Collector()
    al_logger.addHandler(handler)
    try:
        yield seen
    finally:
        al_logger.removeHandler(handler)


def _jobs(minimal_jobs_dict, section=None, *, drop=()):
    jobs = {k: dict(v) for k, v in minimal_jobs_dict.items()}
    jobs["training"] = jobs.pop("mlip_committee")
    jobs["training"].pop("num_of_models_in_committee")
    jobs["training"]["trainer"] = _trainers.EMTTrainer.NAME
    for value in jobs.values():
        value.pop("name", None)
    jobs["general"] = {
        "al_workflow": "committee_uncertainty",
        "elements": ["Pd"],
        "num_of_al_loops": 2,
        "plots": False,
        "report": False,
        "dataset_kwargs": {"test_ratio": 0.1, "target_config_types": ["init_crystal"]},
        "committee_uncertainty_kwargs": {"num_of_models_in_committee": 3},
    }
    if section is not None:
        jobs["general"]["external_property_validation"] = section
    for name in drop:
        jobs.pop(name)
    return jobs


def _workflow(minimal_jobs_dict, shared_db, section=None, **kwargs):
    wf = CommitteeUncertaintyWorkflow(_jobs(minimal_jobs_dict, section, **kwargs))
    wf.db = shared_db
    return wf


def _ctx(loop: int, *, final: bool = False) -> LoopContext:
    base_name = f"al_loop_{loop}"
    return LoopContext(
        loop=loop,
        base_name=base_name,
        workdir=Path("results", base_name),
        train=[],
        test=[],
        train_only=final,
        plots_dir=Path("results/current_plots", base_name),
        final=final,
    )


def _crystal(a=3.88):
    atoms = bulk("Pd", "fcc", a=a)
    atoms.info["config_type"] = "init_crystal"
    atoms.info["REF_energy"] = -1.0
    atoms.arrays["REF_forces"] = np.zeros((1, 3))
    return atoms


def _best_model():
    best = Path("results/best_model")
    best.mkdir(parents=True)
    (best / _trainers.MODEL_FILE).write_text("")
    (best / "model_metadata.json").write_text(
        json.dumps({"al_loop": 0, "fit_idx": 0, "model_file": _trainers.MODEL_FILE})
    )


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_no_section_is_disabled(minimal_jobs_dict, shared_db):
    wf = _workflow(minimal_jobs_dict, shared_db)
    assert wf.external_property_validation["enabled"] is False


def _unread_keys(jobs) -> list:
    """Every key the unread-key check reports (configs/schema.py)."""
    from alomancy.configs.schema import check_config_keys

    report = check_config_keys(
        jobs, alw._GENERAL_KNOWN_KEYS, set(alw._DATASET_KWARGS_KEYS)
    )
    return [*report.misplaced, *report.unused, *report.unrecognised, *report.ignored]


@pytest.mark.unit
def test_section_under_general_builds_and_every_key_is_known(
    minimal_jobs_dict, shared_db
):
    section = {
        **_SECTION,
        "config_types": {
            "init_crystal": [
                {"eos": {"n_steps": 7, "recalculate": True}},
                {"elastic_constants": {"strain": 0.005, "d3": True}},
            ],
            "init_MP": ["eos"],
        },
        "relaxation": {"fmax": 0.01},
        "d3_settings": {"damping": "bj"},
        "reference_fmax": 0.02,
    }
    wf = _workflow(minimal_jobs_dict, shared_db, section)
    cfg = wf.external_property_validation
    assert cfg["config_types"]["init_crystal"]["eos"]["n_steps"] == 7
    assert cfg["config_types"]["init_MP"]["eos"]["n_steps"] == 9
    assert _unread_keys(_jobs(minimal_jobs_dict, section)) == []


@pytest.mark.unit
def test_a_top_level_validation_section_is_not_read(minimal_jobs_dict, shared_db):
    jobs = _jobs(minimal_jobs_dict)
    jobs["validation"] = dict(_SECTION)
    wf = CommitteeUncertaintyWorkflow(jobs)
    assert wf.external_property_validation["enabled"] is False
    assert ((), "validation") in _unread_keys(jobs)


@pytest.mark.unit
def test_bad_section_fails_at_construction(minimal_jobs_dict, shared_db):
    with pytest.raises(
        ValueError,
        match=r"general\.external_property_validation\.config_types\.init_crystal\.phonons",
    ):
        _workflow(
            minimal_jobs_dict,
            shared_db,
            {**_SECTION, "config_types": {"init_crystal": ["phonons"]}},
        )


@pytest.mark.unit
def test_disabled_section_is_not_checked(minimal_jobs_dict, shared_db):
    _workflow(
        minimal_jobs_dict,
        shared_db,
        {"enabled": False, "config_types": {"x": ["nope"]}},
    )


@pytest.mark.unit
def test_recalculate_needs_an_evaluator(minimal_jobs_dict, shared_db):
    with pytest.raises(ValueError, match="add a high_accuracy_evaluation section"):
        _workflow(
            minimal_jobs_dict,
            shared_db,
            {**_SECTION, **_RECALCULATE},
            drop=("high_accuracy_evaluation",),
        )


# --------------------------------------------------------------------------
# DFT references before the first loop
# --------------------------------------------------------------------------


@pytest.fixture
def emt_dft(monkeypatch):
    """The remote orchestrator replaced by EMT in process; returns the
    calls it got."""
    calls: list[dict] = []

    def orchestrate(
        structures, config, *, base_name, name, hpc, max_time, allow_relaxation
    ):
        calls.append({"n": len(structures), "base_name": base_name, "config": config})
        out = []
        for frame in structures:
            frame = frame.copy()
            frame.calc = EMT()
            if allow_relaxation and frame.info.get("needs_relaxation"):
                BFGS(frame, logfile=None).run(fmax=config["fmax"], steps=100)
            frame.info["REF_energy"] = frame.get_potential_energy()
            frame.arrays["REF_forces"] = frame.get_forces()
            frame.info["REF_stresses"] = frame.get_stress()
            frame.info["dft_input_digest"] = f"{base_name}-{len(out)}"
            frame.calc = None
            out.append(frame)
        return stamp_level_of_theory(out, _LEVEL)

    monkeypatch.setattr(alw, "_evaluator_orchestrate", orchestrate)
    return calls


@pytest.mark.unit
def test_dft_references_go_to_training_and_onto_the_structure(
    minimal_jobs_dict, shared_db, emt_dft, monkeypatch
):
    wf = _workflow(
        minimal_jobs_dict,
        shared_db,
        {**_SECTION, **_RECALCULATE, "reference_fmax": 0.02},
    )
    monkeypatch.setattr(wf, "_evaluator_level_of_theory", lambda: _LEVEL)
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)

    wf._prepare_qoi_references()

    (call,) = emt_dft
    assert call["n"] == 10  # offset grid: n_steps + 1
    assert call["base_name"].startswith("qoi_reference_")
    assert call["config"]["fmax"] == 0.02
    frames = shared_db.get_structures_by_config_type(["qoi_eos"])
    assert len(frames) == 10
    assert all(f.info["split"] == "train" for f in frames)
    assert all(f.info["qoi_parent_id"] == 0 for f in frames)
    (parent,) = shared_db.get_structures_by_config_type(["init_crystal"])
    (record,) = parent.info["qoi_eos"]
    assert record["source"] == "dft"
    assert record["level_of_theory_id"] == _LEVEL.identity_id()
    assert 160 < record["bulk_modulus_GPa"] < 200  # EMT Pd

    # A restart (or the next start) finds it stored: no new DFT.
    wf._prepare_qoi_references()
    assert len(emt_dft) == 1
    assert len(shared_db.get_structures_by_config_type(["qoi_eos"])) == 10


def _emt_labelled(atoms_list):
    for atoms in atoms_list:
        atoms.calc = EMT()
        atoms.info["REF_energy"] = atoms.get_potential_energy()
        atoms.arrays["REF_forces"] = atoms.get_forces()
        atoms.calc = None
    return stamp_level_of_theory(atoms_list, _LEVEL)


@pytest.mark.unit
def test_stretch_data_in_range_replaces_the_dft(
    minimal_jobs_dict, shared_db, emt_dft, monkeypatch
):
    """A crystal whose labelled stretch/compress frames (linked by the
    parent's DFT input digest) already cover volume_range: its EOS
    reference is fitted from them, nothing is sent to DFT and nothing is
    added to training."""
    wf = _workflow(
        minimal_jobs_dict,
        shared_db,
        {**_SECTION, **_RECALCULATE},
    )
    monkeypatch.setattr(wf, "_evaluator_level_of_theory", lambda: _LEVEL)
    parent = bulk("Pd", "fcc", a=3.88)
    parent.info["config_type"] = "init_crystal"
    parent.info["dft_input_digest"] = dft_input_digest(parent)
    stretched = []
    for ratio in (0.92, 0.96, 1.04, 1.08):
        frame = parent.copy()
        frame.info = {
            "config_type": "init_stretch_compress",
            "parent_dft_input_digest": parent.info["dft_input_digest"],
        }
        frame.set_cell(parent.cell * ratio ** (1 / 3), scale_atoms=True)
        stretched.append(frame)
    shared_db.add_structures(
        _emt_labelled([parent, *stretched]), split="train", skip_duplicates=False
    )

    wf._prepare_qoi_references()

    assert emt_dft == []
    assert shared_db.get_structures_by_config_type(["qoi_eos"]) == []
    (stored,) = shared_db.get_structures_by_config_type(["init_crystal"])
    (record,) = stored.info["qoi_eos"]
    assert record["source"] == "dft"
    assert record["n_frames"] == 0
    assert record["n_existing_frames"] == 5
    assert 160 < record["bulk_modulus_GPa"] < 200  # EMT Pd


@pytest.mark.unit
def test_nothing_is_computed_without_recalculate(minimal_jobs_dict, shared_db, emt_dft):
    wf = _workflow(minimal_jobs_dict, shared_db, _SECTION)
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    wf._prepare_qoi_references()
    assert emt_dft == []


# --------------------------------------------------------------------------
# the validation phase
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("running_for", "final", "runs"),
    [
        ("final", False, False),
        ("final", True, True),
        ("every_loop", False, True),
        ("every_loop", True, True),
    ],
)
def test_validation_runs_when_due(
    minimal_jobs_dict, shared_db, running_for, final, runs
):
    wf = _workflow(
        minimal_jobs_dict,
        shared_db,
        {**_SECTION, "running_for": running_for, "committee_uncertainty": False},
    )
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    _best_model()
    summary = wf.validate_external_properties(_ctx(1, final=final))
    out = Path("results/al_loop_1/external_property_validation")
    assert (summary is not None) is runs
    assert (out / "external_property_validation_summary.json").is_file() is runs
    if runs:
        (name,) = summary["structures"]
        assert name == "Pd_init_crystal_0"
        assert summary["al_loop"] == 1


@pytest.mark.unit
def test_a_finished_validation_is_loaded_on_restart(minimal_jobs_dict, shared_db):
    section = {**_SECTION, "running_for": "every_loop", "committee_uncertainty": False}
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    _best_model()
    first = _workflow(
        minimal_jobs_dict, shared_db, section
    ).validate_external_properties(_ctx(0))
    assert Path("results/al_loop_0/external_property_validation.done").is_file()

    # The model changes; a restarted run reloads the finished phase instead.
    Path("results/best_model/model_metadata.json").unlink()
    again = _workflow(
        minimal_jobs_dict, shared_db, section
    ).validate_external_properties(_ctx(0))
    assert again == first


@pytest.mark.unit
def test_a_failing_validation_never_fails_the_run(
    minimal_jobs_dict, shared_db, request
):
    wf = _workflow(
        minimal_jobs_dict, shared_db, {**_SECTION, "running_for": "every_loop"}
    )
    events = request.getfixturevalue("events")  # after setup_logging
    # no best model yet
    assert wf.validate_external_properties(_ctx(0)) is None
    assert "external_property_validation_failed" in events
    assert not Path("results/al_loop_0/external_property_validation.done").exists()
