"""general.external_property_validation in the workflow
(ActiveLearningWorkflow): resolved and checked at construction, the DFT
references computed before the first loop, and the validation phase at the
end of a loop / of the final training.

The DFT orchestrator is remote; EMT labels the frames in its place (the
same REF_* labels and level-of-theory stamp it writes). The model is EMT
through a registered backend-free trainer."""

import json
import logging
import threading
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
# the validation phase: a remote job in the background of the loop
# --------------------------------------------------------------------------


class _RemoteStandIn:
    """Stands in for submit_n: runs the real remote function in-process
    (in the background thread that calls it), after *gate* is set, and
    records what it was given. A raising job gives None and a failure, as
    submit_n does."""

    def __init__(self, *, held: bool = False, fail: bool = False):
        self.gate = threading.Event()
        if not held:
            self.gate.set()
        self.fail = fail
        self.calls: list[dict] = []

    def __call__(self, function, job_configs, remote_info, failures=None, **_kw):
        (job,) = job_configs
        self.calls.append({"job": job, "remote_info": remote_info})
        self.gate.wait(timeout=30)
        try:
            if self.fail:
                raise RuntimeError("remote validation exploded")
            return [function(**job["function_kwargs"])]
        except Exception as exc:
            if failures is not None:
                failures[0] = str(exc)
            return [None]


@pytest.fixture
def remote(monkeypatch):
    def install(**kwargs) -> _RemoteStandIn:
        stand_in = _RemoteStandIn(**kwargs)
        monkeypatch.setattr(alw, "submit_n", stand_in)
        return stand_in

    return install


def _trained_loop(loop: int = 0) -> Path:
    """best_model/ and the fit it was copied from, after loop *loop*."""
    fit = Path(f"results/al_loop_{loop}/training/fit_0")
    fit.mkdir(parents=True)
    (fit / _trainers.MODEL_FILE).write_text("")
    best = Path("results/best_model")
    best.mkdir(parents=True, exist_ok=True)
    (best / _trainers.MODEL_FILE).write_text("")
    (best / "model_metadata.json").write_text(
        json.dumps({"al_loop": loop, "fit_idx": 0, "model_file": _trainers.MODEL_FILE})
    )
    return fit / _trainers.MODEL_FILE


_DONE = "external_property_validation.done"
_SUMMARY = Path(
    "external_property_validation/external_property_validation_summary.json"
)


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
def test_validation_is_a_remote_job_when_due(
    minimal_jobs_dict, shared_db, remote, running_for, final, runs
):
    stand_in = remote()
    wf = _workflow(
        minimal_jobs_dict,
        shared_db,
        {**_SECTION, "running_for": running_for, "committee_uncertainty": False},
    )
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    fit_model = _trained_loop(0)
    wf._start_external_property_validation(_ctx(0, final=final))
    wf.wait_for_background_jobs()

    assert bool(stand_in.calls) is runs
    assert Path("results/al_loop_0", _DONE).is_file() is runs
    if not runs:
        return
    (call,) = stand_in.calls
    # structure_generation's profile and walltime, with the loop's own fit
    # (not best_model/, which the next loop replaces) uploaded.
    assert call["remote_info"].job_name == "external_property_validation"
    assert call["remote_info"].input_files == [str(fit_model)]
    kwargs = call["job"]["function_kwargs"]
    assert [m["model_path"] for m in kwargs["models"]] == [str(fit_model)]
    assert call["job"]["output_files"] == [
        "results/al_loop_0/external_property_validation"
    ]
    summary = json.loads(Path("results/al_loop_0", _SUMMARY).read_text())
    (name,) = summary["structures"]
    assert name == "Pd_init_crystal_0"
    assert summary["al_loop"] == 0


@pytest.mark.unit
def test_the_loop_never_waits_for_the_validation(minimal_jobs_dict, shared_db, remote):
    from alomancy.analysis.report.sections import (
        external_property_validation_section,
    )

    stand_in = remote(held=True)
    wf = _workflow(
        minimal_jobs_dict,
        shared_db,
        {**_SECTION, "running_for": "every_loop", "committee_uncertainty": False},
    )
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    _trained_loop(0)
    wf._start_external_property_validation(_ctx(0))
    wf._start_external_property_validation(_ctx(0))  # never twice

    # The job is still held: collecting doesn't wait, nothing is done yet,
    # and the report says so.
    wf._collect_external_property_validations(wait=False)
    assert not Path("results/al_loop_0", _DONE).exists()
    section = external_property_validation_section(
        0, running=sorted(wf._validation_jobs), plots_dir=None
    )
    assert "No results yet. Loop(s) 0 still running." in section.lines[0]

    stand_in.gate.set()
    wf.wait_for_background_jobs()
    assert Path("results/al_loop_0", _DONE).is_file()
    assert len(stand_in.calls) == 1
    assert wf._validation_jobs == {}


@pytest.mark.unit
def test_a_failing_remote_validation_never_fails_the_run(
    minimal_jobs_dict, shared_db, remote, request
):
    remote(fail=True)
    wf = _workflow(
        minimal_jobs_dict, shared_db, {**_SECTION, "running_for": "every_loop"}
    )
    events = request.getfixturevalue("events")  # after setup_logging
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    _trained_loop(0)
    wf._start_external_property_validation(_ctx(0))
    wf.wait_for_background_jobs()
    assert "external_property_validation_failed" in events
    assert not Path("results/al_loop_0", _DONE).exists()


@pytest.mark.unit
def test_no_model_yet_is_logged_and_nothing_is_submitted(
    minimal_jobs_dict, shared_db, remote, request
):
    stand_in = remote()
    wf = _workflow(
        minimal_jobs_dict, shared_db, {**_SECTION, "running_for": "every_loop"}
    )
    events = request.getfixturevalue("events")
    wf._start_external_property_validation(_ctx(0))
    assert stand_in.calls == []
    assert "external_property_validation_failed" in events


@pytest.mark.unit
def test_a_done_validation_is_not_submitted_again(minimal_jobs_dict, shared_db, remote):
    stand_in = remote()
    section = {**_SECTION, "running_for": "every_loop", "committee_uncertainty": False}
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    _trained_loop(0)
    first = _workflow(minimal_jobs_dict, shared_db, section)
    first._start_external_property_validation(_ctx(0))
    first.wait_for_background_jobs()
    again = _workflow(minimal_jobs_dict, shared_db, section)
    again._start_external_property_validation(_ctx(0))
    assert len(stand_in.calls) == 1 and again._validation_jobs == {}


@pytest.mark.unit
def test_a_restart_resubmits_the_unfinished_validation_unchanged(
    minimal_jobs_dict, shared_db, remote
):
    """The run stopped while loop 0's validation was queued: the restart
    submits the same job (same pickled arguments after canonical_args, same
    input files), so ExPyRe reconnects to the queued one."""
    import pickle

    from alomancy.remote_submission.canonical import canonical_args

    stand_in = remote(held=True)
    section = {**_SECTION, "running_for": "every_loop", "committee_uncertainty": False}
    shared_db.add_structures([_crystal()], split="train", skip_duplicates=False)
    _trained_loop(0)
    _workflow(
        minimal_jobs_dict, shared_db, section
    )._start_external_property_validation(_ctx(0))
    Path("results/al_loop_0/loop.done").write_text("")  # the loop itself finished

    restarted = _workflow(minimal_jobs_dict, shared_db, section)
    restarted._resume_external_property_validation(start=1)
    stand_in.gate.set()
    restarted.wait_for_background_jobs()

    first, again = stand_in.calls
    assert again["remote_info"].input_files == first["remote_info"].input_files
    assert pickle.dumps(
        canonical_args(again["job"]["function_kwargs"])
    ) == pickle.dumps(canonical_args(first["job"]["function_kwargs"]))
    assert Path("results/al_loop_0", _DONE).is_file()


@pytest.mark.unit
def test_the_validation_needs_structure_generations_profile(
    minimal_jobs_dict, shared_db
):
    with pytest.raises(ValueError, match="structure_generation's HPC profile"):
        _workflow(
            minimal_jobs_dict, shared_db, _SECTION, drop=("structure_generation",)
        )


@pytest.mark.unit
def test_report_shows_the_latest_finished_results(tmp_path):
    from alomancy.analysis.report.sections import (
        external_property_validation_section,
    )
    from alomancy.external_property_validation.runner import (
        COMPARISON_FILE,
        comparison_table,
    )

    summary = {
        "al_loop": 1,
        "structures": {
            "Pd_init_crystal_0": {
                "config_type": "init_crystal",
                "comparison": {
                    "eos": [
                        {
                            "model": "best",
                            "source": "dft",
                            "level_of_theory": "qe",
                            "keys": {
                                "bulk_modulus_GPa": {
                                    "model": 165.0,
                                    "reference": 150.0,
                                },
                                "eigen": {"model": [1.0, 2.0], "reference": [1.0, 2.0]},
                            },
                        }
                    ]
                },
            }
        },
    }
    out = Path("results/al_loop_1/external_property_validation")
    out.mkdir(parents=True)
    comparison_table(summary).write_csv(out / COMPARISON_FILE)
    (out / "plots" / "errors").mkdir(parents=True)
    (out / "plots" / "errors" / "qoi_error_eos.png").write_bytes(b"png")

    section = external_property_validation_section(
        3, running=[2, 3], plots_dir=tmp_path / "report_plots"
    )
    assert section.lines[0].startswith("- Results of loop 1 (the latest finished).")
    assert "Loop(s) 2, 3 still running." in section.lines[0]
    rows = [line for line in section.lines if line.startswith("| Pd_")]
    # Scalar keys only; the eigenvalue elements stay in the CSV.
    assert rows == [
        "| Pd_init_crystal_0 | eos: bulk_modulus_GPa | best | dft | 165 | 150 | +10.0 % |"
    ]
    assert [p.name for p in section.plots] == [
        "external_property_validation_qoi_error_eos.png"
    ]
    assert section.plots[0].is_file()
