"""A restart must submit byte-identical jobs, so ExPyRe reconnects to the
ones still queued instead of submitting duplicates.

ExPyRe's job id hashes the function, every pickled argument and the input
files (expyre/func.py). These tests compute that hash the same way, at the
point ``RemoteJobExecutor.submit_job`` creates the job, for a first run and
for a restart of the same phase.
"""

from __future__ import annotations

import base64
import hashlib
import pickle
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from alomancy.mlip.base import CalculatorSpec
from alomancy.remote_submission import executor as executor_module


@pytest.fixture(autouse=True)
def _no_previous_run_snapshot():
    """reconnect's snapshot is module state: never leak it to other tests."""
    from alomancy.remote_submission import reconnect

    yield
    reconnect._previous = None
    reconnect._reconnected.clear()
    reconnect._warned.clear()


def expyre_arghash(function, kwargs: dict, input_files: list) -> str:
    """ExPyRe's id hash (expyre/func.py, ExPyRe.__init__), without args
    (ALomancy passes only kwargs) or hash_ignore (ALomancy sets none)."""
    h = hashlib.sha256()
    h.update((function.__module__ + function.__name__).encode())
    for key in sorted(kwargs):
        h.update(pickle.dumps((key, kwargs[key])))
    for infile in map(Path, input_files):
        subfiles = [infile]
        if infile.is_dir():
            subfiles += sorted(infile.rglob("*"))
        for subfile in subfiles:
            h.update(str(subfile).encode())
            if subfile.is_file():
                h.update(subfile.read_bytes())
    return base64.urlsafe_b64encode(h.digest()).decode()


class _CapturedJob:
    """Stands in for ExPyRe: records the id ExPyRe would give the job."""

    captured: ClassVar[list[dict]] = []

    def __init__(self, *, name, function, kwargs, input_files, **_):
        self.name = name
        self.recreated = False
        self.arghash = expyre_arghash(function, kwargs, input_files)
        _CapturedJob.captured.append(
            {"name": name, "arghash": self.arghash, "kwargs": kwargs}
        )


@pytest.fixture
def captured_ids(monkeypatch):
    """Every job a submit_n call creates, with its ExPyRe id; nothing is
    run (every job 'fails', so callers see None results)."""
    _CapturedJob.captured = []
    monkeypatch.setattr(executor_module, "ExPyRe", _CapturedJob)
    monkeypatch.setattr(
        executor_module.RemoteJobExecutor,
        "run_all_jobs_bounded",
        lambda self, *a, **k: [None] * len(self.jobs),
    )
    monkeypatch.setattr(
        executor_module.RemoteJobExecutor, "cleanup_jobs", lambda self, *a, **k: None
    )
    return _CapturedJob.captured


def _db_like_seeds(n: int) -> list[Atoms]:
    """Structures as they come out of the GlobalDatabase: labels, model
    predictions, numpy values and the empty values extxyz can't keep."""
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        a = Atoms(
            "C4",
            positions=rng.random((4, 3)) * 3.0,
            cell=[6.0, 6.0, 6.0],
            pbc=True,
        )
        a.info.update(
            {
                "config_type": "init_amorphous",
                "global_db_id": 100 + i,
                "REF_energy": (),  # empty: dropped by an extxyz round trip
                "density": 1.5750000000000013,
                "random_number": float(rng.random()),
                "model_energy_loop_0_fit_0": -4999.391574098729 + i,
            }
        )
        a.arrays["REF_forces"] = rng.normal(size=(4, 3))
        out.append(a)
    return out


@pytest.mark.unit
def test_md_restart_submits_the_same_job_ids(tmp_path, monkeypatch, captured_ids):
    """good_c, 3 Nov: the restart read md_seeds.xyz and submitted 44 MD jobs
    next to the 44 still queued, because the first run had submitted the
    in-memory DB structures instead."""
    from alomancy.structure_generation.md import md_wfl

    monkeypatch.chdir(tmp_path)
    spec = CalculatorSpec(trainer="mace", trainer_config={}, model_path="m.model")
    config = {
        "md_kwargs": {
            "steps": 50,
            "structure_selection_kwargs": {"num_of_md_starts": 3},
        }
    }

    def first_batch() -> dict[str, str]:
        start = len(captured_ids)
        with (
            patch(f"{md_wfl.__name__}.get_remote_info", return_value=MagicMock()),
            pytest.raises(RuntimeError, match="No MD run"),  # nothing runs here
        ):
            md_wfl.generate(
                seed_atoms=_db_like_seeds(6),
                calculator_spec=spec,
                config=config,
                base_name="al_loop_1",
                name="md",
                hpc={"hpc_name": "test"},
                max_time="1H",
            )
        batch = captured_ids[start : start + 3]
        return {job["kwargs"]["out_dir"]: job["arghash"] for job in batch}

    first = first_batch()
    seeds_file = Path("results/al_loop_1/structure_generation/md_seeds.xyz")
    assert seeds_file.exists()
    restart = first_batch()  # reads md_seeds.xyz, as a restart does
    assert len(first) == 3
    assert restart == first


def _rich_atoms() -> Atoms:
    from ase.constraints import FixAtoms

    (a,) = _db_like_seeds(1)
    a.set_constraint(FixAtoms(indices=[0, 2]))
    a.set_momenta(np.arange(12, dtype=float).reshape(4, 3) * 0.01)
    a.info.update(
        {
            "replaces": 3,
            "md_seed": 809,
            "job_id": -1,
            "converged": True,
            "stress_like": np.arange(6, dtype=float),
            "empty_list": [],
        }
    )
    return a


@pytest.mark.unit
def test_canonical_atoms_is_what_a_restart_reads_and_is_idempotent(tmp_path):
    from ase.io import read, write

    from alomancy.remote_submission.canonical import canonical_atoms

    original = _rich_atoms()
    once = canonical_atoms(original)
    path = tmp_path / "seeds.xyz"
    write(path, canonical_atoms(original), format="extxyz")
    from_file = read(path, format="extxyz")  # a restart's copy
    assert pickle.dumps(canonical_atoms(once)) == pickle.dumps(once)
    assert pickle.dumps(canonical_atoms(from_file)) == pickle.dumps(once)


@pytest.mark.unit
def test_canonical_atoms_keeps_what_remote_workers_use():
    from ase.constraints import FixAtoms

    from alomancy.remote_submission.canonical import canonical_atoms

    original = _rich_atoms()
    out = canonical_atoms(original)
    np.testing.assert_allclose(out.positions, original.positions, atol=1e-8)
    np.testing.assert_allclose(out.cell.array, original.cell.array)
    assert out.pbc.all()
    np.testing.assert_allclose(out.get_momenta(), original.get_momenta(), atol=1e-8)
    np.testing.assert_allclose(out.arrays["REF_forces"], original.arrays["REF_forces"])
    assert isinstance(out.constraints[0], FixAtoms)
    assert sorted(out.constraints[0].index) == [0, 2]
    for key in ("replaces", "md_seed", "job_id", "converged", "global_db_id"):
        assert out.info[key] == original.info[key]
    np.testing.assert_allclose(out.info["stress_like"], original.info["stress_like"])
    assert "REF_energy" not in out.info and "empty_list" not in out.info
    assert out.calc is None
    assert original.info["REF_energy"] == ()  # the caller's copy is untouched


@pytest.mark.unit
def test_canonical_args_reaches_nested_structures_and_leaves_the_rest():
    from alomancy.remote_submission.canonical import canonical_args

    spec = CalculatorSpec(trainer="mace", trainer_config={"a": 1}, model_path="m")
    a, b = _db_like_seeds(2)
    kwargs = {
        "structure_list": [a, b],
        "nested": {"seed": a, "pair": (a, 3)},
        "calculator_spec": spec,
        "steps": 50,
        "out_dir": "results/x",
    }
    out = canonical_args(kwargs)
    assert "REF_energy" not in out["structure_list"][0].info
    assert "REF_energy" not in out["nested"]["seed"].info
    assert out["nested"]["pair"][1] == 3 and isinstance(out["nested"]["pair"], tuple)
    assert out["calculator_spec"] is spec
    assert (out["steps"], out["out_dir"]) == (50, "results/x")
    assert kwargs["structure_list"][0] is a and "REF_energy" in a.info


def _dft_structures() -> list[Atoms]:
    out = []
    for i, symbol in enumerate(("H2", "O2", "N2")):
        a = Atoms(symbol, positions=[[0, 0, 0], [0, 0, 0.9 + 0.1 * i]])
        a.cell = [6.0, 6.0, 6.0]
        a.pbc = True
        a.info.update({"config_type": "high_sd", "job_id": i, "REF_energy": ()})
        out.append(a)
    return out


def _dft_batch(captured_ids, structures) -> dict[str, str]:
    """One high_accuracy_evaluation call (nothing runs, so it ends with
    "failed"); the job name -> ExPyRe id of every job it created."""
    from alomancy.high_accuracy_evaluation import high_accuracy_calc_interface as hai

    start = len(captured_ids)
    with (
        patch(f"{hai.__name__}.get_remote_info", return_value=MagicMock(sys_name=None)),
        pytest.raises(RuntimeError, match="high-accuracy evaluation jobs"),
    ):
        hai.high_accuracy_evaluation(
            structures,
            {"evaluator": "qe", "max_vdw_volume_ratio": None},
            base_name="al_loop_2",
            name="high_accuracy_evaluation",
            hpc={"hpc_name": "test-hpc", "pre_cmds": [], "partitions": ["test"]},
            max_time="1H",
        )
    return {job["kwargs"]["out_dir"]: job["arghash"] for job in captured_ids[start:]}


@pytest.mark.unit
def test_dft_restart_resubmits_the_same_batch(tmp_path, monkeypatch, captured_ids):
    """yun_an, 3 Nov: a restart while batch_0's 100 GO jobs were queued
    submitted them again as batch_1."""
    from ase.io import read, write

    monkeypatch.chdir(tmp_path)
    first = _dft_batch(captured_ids, _dft_structures())
    assert sorted(first) == [
        f"results/al_loop_2/high_accuracy_evaluation/batch_0/ase_output_{i}"
        for i in range(3)
    ]
    # A restart labels what it reads back from high_sd_structures.xyz.
    write(tmp_path / "high_sd.xyz", _dft_structures(), format="extxyz")
    reloaded = list(read(tmp_path / "high_sd.xyz", ":", format="extxyz"))
    assert _dft_batch(captured_ids, reloaded) == first


@pytest.mark.unit
def test_dft_restart_after_some_finished_keeps_the_others_slots(
    tmp_path, monkeypatch, captured_ids
):
    from ase.io import write

    monkeypatch.chdir(tmp_path)
    first = _dft_batch(captured_ids, _dft_structures())
    # ase_output_1 finished before the restart.
    done = Path("results/al_loop_2/high_accuracy_evaluation/batch_0/ase_output_1")
    done.mkdir(parents=True, exist_ok=True)
    from ase.calculators.singlepoint import SinglePointCalculator

    from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
        DFT_INPUT_DIGEST_KEY,
        dft_input_digest,
    )

    finished = _dft_structures()[1]
    # What the job writes: its input's digest, and the labels.
    finished.info[DFT_INPUT_DIGEST_KEY] = dft_input_digest(finished)
    finished.calc = SinglePointCalculator(
        finished, energy=-1.0, forces=np.zeros((len(finished), 3))
    )
    write(done / "high_accuracy_evaluation.xyz", finished, format="extxyz")

    from alomancy.high_accuracy_evaluation import high_accuracy_calc_interface as hai

    start = len(captured_ids)
    with patch(
        f"{hai.__name__}.get_remote_info", return_value=MagicMock(sys_name=None)
    ):
        labelled = hai.high_accuracy_evaluation(
            _dft_structures(),
            {"evaluator": "qe", "max_vdw_volume_ratio": None},
            base_name="al_loop_2",
            name="high_accuracy_evaluation",
            hpc={"hpc_name": "test-hpc", "pre_cmds": [], "partitions": ["test"]},
            max_time="1H",
        )
    restart = {j["kwargs"]["out_dir"]: j["arghash"] for j in captured_ids[start:]}
    assert len(labelled) == 1
    assert restart == {k: v for k, v in first.items() if not k.endswith("_1")}


@pytest.mark.unit
def test_new_structures_go_to_a_new_batch(tmp_path, monkeypatch, captured_ids):
    monkeypatch.chdir(tmp_path)
    _dft_batch(captured_ids, _dft_structures()[:2])
    other = _dft_structures()[2:]
    second = _dft_batch(captured_ids, other)
    assert list(second) == [
        "results/al_loop_2/high_accuracy_evaluation/batch_1/ase_output_0"
    ]


@pytest.mark.unit
def test_a_failed_slot_is_not_reused(tmp_path, monkeypatch, captured_ids):
    """ase_output_0's job failed (salvaged files, no result); _1 and _2 are
    still queued. The restart puts structure 0 in a new batch, never among
    the failed attempt's files, and reconnects to the other two."""
    monkeypatch.chdir(tmp_path)
    first = _dft_batch(captured_ids, _dft_structures())
    failed = Path("results/al_loop_2/high_accuracy_evaluation/batch_0/ase_output_0")
    failed.mkdir(parents=True)
    (failed / "espresso.pwo").write_text("old attempt\n")

    restart = _dft_batch(captured_ids, _dft_structures())
    root = "results/al_loop_2/high_accuracy_evaluation"
    assert sorted(restart) == [
        f"{root}/batch_0/ase_output_1",
        f"{root}/batch_0/ase_output_2",
        f"{root}/batch_1/ase_output_0",
    ]
    for key in (f"{root}/batch_0/ase_output_1", f"{root}/batch_0/ase_output_2"):
        assert restart[key] == first[key]
    # And a second restart reconnects to all three: batch_0's two and
    # batch_1's one (every batch's manifest counts, not only the last).
    assert _dft_batch(captured_ids, _dft_structures()) == restart


@pytest.mark.unit
def test_all_failed_goes_to_a_new_batch(tmp_path, monkeypatch, captured_ids):
    """Every job of batch_0 failed (a bad setting, fixed before restarting):
    the new attempt is a clean batch_1."""
    monkeypatch.chdir(tmp_path)
    _dft_batch(captured_ids, _dft_structures())
    for i in range(3):
        Path(
            f"results/al_loop_2/high_accuracy_evaluation/batch_0/ase_output_{i}"
        ).mkdir()
    restart = _dft_batch(captured_ids, _dft_structures())
    assert sorted(restart) == [
        f"results/al_loop_2/high_accuracy_evaluation/batch_1/ase_output_{i}"
        for i in range(3)
    ]


class _Job:
    def __init__(self, job_id: str, name: str, recreated: bool):
        self.id = job_id
        self._alomancy_name = name
        self.recreated = recreated


def _previous_run_db(tmp_path):
    from expyre.jobsdb import JobsDB

    db = JobsDB(tmp_path / "jobs.db")
    for k, name in enumerate(("structure_generation", "structure_generation")):
        db.add(
            f"{name}_old{k}_x",
            name,
            str(tmp_path),
            status="submitted",
            system="raccoon",
            remote_id=str(70000 + k),
        )
    db.add("training_done_x", "training", str(tmp_path), status="processed")
    return db


def _orphan_handler():
    import logging

    records: list[logging.LogRecord] = []

    class Handler(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Handler()
    logging.getLogger("alomancy.remote_submission.reconnect").addHandler(handler)
    return records, handler


@pytest.mark.unit
def test_a_batch_that_resubmits_previous_jobs_names_them(tmp_path):
    import logging

    from alomancy.remote_submission import reconnect

    previous = reconnect.record_previous_jobs(_previous_run_db(tmp_path))
    assert {r["id"] for r in previous} == {
        "structure_generation_old0_x",
        "structure_generation_old1_x",
    }
    records, handler = _orphan_handler()
    try:
        new = [_Job("structure_generation_new_x", "structure_generation", False)]
        orphans = reconnect.warn_unmatched(new)
        assert reconnect.warn_unmatched(new) == []  # warned once only
    finally:
        logging.getLogger("alomancy.remote_submission.reconnect").removeHandler(handler)
    assert len(orphans) == 2
    (warning,) = [r for r in records if getattr(r, "event", None) == "orphaned_jobs"]
    assert warning.data == {
        "name": "structure_generation",
        "n": 2,
        "remote_ids": ["70000", "70001"],
    }


@pytest.mark.unit
def test_reconnected_jobs_and_other_names_are_not_warned(tmp_path):
    from alomancy.remote_submission import reconnect

    reconnect.record_previous_jobs(_previous_run_db(tmp_path))
    for job_id in ("structure_generation_old0_x", "structure_generation_old1_x"):
        reconnect.note_job(_Job(job_id, "structure_generation", True))
    assert (
        reconnect.warn_unmatched(
            [_Job("structure_generation_old0_x", "structure_generation", True)]
        )
        == []
    )
    assert reconnect.warn_unmatched([_Job("score_x", "score_training", False)]) == []


@pytest.mark.unit
def test_without_a_snapshot_nothing_is_checked():
    from alomancy.remote_submission import reconnect

    reconnect._previous = None
    assert reconnect.warn_unmatched([_Job("a_x", "a", False)]) == []


@pytest.mark.unit
def test_prediction_job_ids_match_for_in_memory_and_reloaded_candidates(
    tmp_path, captured_ids
):
    """The committee's scoring jobs: the first run submits the candidates
    it just generated, a restart the ones it reads back from disk."""
    from ase.io import read, write

    from alomancy.mlip.predict import predict_with_model
    from alomancy.remote_submission.executor import submit_n

    candidates = _db_like_seeds(4)
    write(tmp_path / "candidates.xyz", candidates, format="extxyz")
    reloaded = list(read(tmp_path / "candidates.xyz", ":", format="extxyz"))

    def ids(structures):
        start = len(captured_ids)
        config = {
            "function_kwargs": {
                "structure_list": structures,
                "model_path": "results/al_loop_3/training/fit_0/m.model",
                "trainer": "mace",
                "trainer_config": {"trainer": "mace"},
            },
            "item": "fit_0",
        }
        submit_n(predict_with_model, [config], MagicMock())
        return [job["arghash"] for job in captured_ids[start:]]

    assert ids(candidates) == ids(reloaded)


@pytest.mark.unit
def test_a_round_trip_that_would_change_values_is_not_used():
    """extxyz reads "T" as True, "1e3" as 1000.0, "0_5" as 5 and None as
    True: such a structure is submitted as it is, never altered."""
    from alomancy.remote_submission.canonical import canonical_atoms

    (a,) = _db_like_seeds(1)
    a.info.update({"job_id": "0_5", "s": "1e3", "flag": "T", "n": None})
    out = canonical_atoms(a)
    for key in ("job_id", "s", "flag", "n"):
        assert out.info[key] == a.info[key] and type(out.info[key]) is type(a.info[key])
    assert "REF_energy" not in out.info  # empty values still go
    np.testing.assert_array_equal(out.positions, a.positions)  # not rounded


@pytest.mark.unit
def test_constraints_extxyz_would_drop_keep_the_structure_as_it_is():
    from ase.constraints import FixAtoms, FixBondLength

    from alomancy.remote_submission.canonical import canonical_atoms

    (a,) = _db_like_seeds(1)
    a.set_constraint([FixAtoms([0]), FixBondLength(1, 2)])
    out = canonical_atoms(a)
    # FixBondLength is a factory for FixBondLengths.
    assert [type(c).__name__ for c in out.constraints] == [
        "FixAtoms",
        "FixBondLengths",
    ]
