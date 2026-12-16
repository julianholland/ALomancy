"""Sequential bundles of small single-point structures
(high_accuracy_evaluation/bundles.py), through the submitter, executor and
orchestrator. EMT stands in for the DFT code; only the remote/ssh boundary
(RemoteJobExecutor.run_and_wait, ExPyRe's job) is replaced."""

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read
from ase.io import write as ase_write

from alomancy.high_accuracy_evaluation.bundles import (
    BUNDLE_ERROR_FILE,
    BundleSettings,
    bundle_job_name,
    plan_bundles,
    resolve_bundle_settings,
    run_sp_bundle,
)
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    high_accuracy_evaluation,
)
from alomancy.remote_submission import progress
from alomancy.remote_submission.executor import RemoteJobExecutor
from alomancy.remote_submission.submitters import (
    ASE_OUTPUT_PREFIX,
    ase_remote_submitter,
)
from alomancy.utils.dft_utils import _run_sp

_NAME = "high_accuracy_evaluation"
_MODULE = "alomancy.high_accuracy_evaluation.high_accuracy_calc_interface"


def run_sp_emt(input_structure, out_dir, high_accuracy_eval_job_dict):
    """A single-point worker shaped like run_sp_qe, with EMT as the code."""
    return _run_sp(
        input_structure, out_dir, high_accuracy_eval_job_dict, lambda *_: EMT()
    )


def run_go_emt(input_structure, out_dir, high_accuracy_eval_job_dict):
    return run_sp_emt(input_structure, out_dir, high_accuracy_eval_job_dict)


def _cluster(n: int, symbol: str = "Cu", needs_relaxation: bool = False) -> Atoms:
    atoms = Atoms(
        symbol * n,
        positions=[[2.5 * i, 0, 0] for i in range(n)],
        cell=[40, 40, 40],
        pbc=True,
    )
    atoms.info["needs_relaxation"] = needs_relaxation
    return atoms


# --- settings --------------------------------------------------------------


@pytest.mark.unit
def test_bundling_is_off_by_default():
    assert resolve_bundle_settings({"max_time": "30m"}) is None
    assert resolve_bundle_settings(None) is None


@pytest.mark.unit
def test_defaults_fill_an_empty_block():
    settings = resolve_bundle_settings(
        {"max_time": "30m", "bundle_small_structures": {}}
    )
    assert settings == BundleSettings(max_atoms=3, max_per_job=20)


@pytest.mark.unit
@pytest.mark.parametrize(
    "block, match",
    [
        ("yes", "must be a mapping"),
        ({"max_atom": 3}, "unknown key"),
        ({"max_atoms": 0}, "max_atoms must be an integer >= 1"),
        ({"max_per_job": 1}, "max_per_job must be an integer >= 2"),
        ({"max_per_job": True}, "max_per_job must be an integer"),
        ({"max_time": "4H"}, "unknown key"),  # the section's max_time only
    ],
)
def test_bad_blocks_raise(block, match):
    with pytest.raises(ValueError, match=match):
        resolve_bundle_settings({"max_time": "30m", "bundle_small_structures": block})


@pytest.mark.unit
def test_bundling_accepts_the_default_24h_max_time():
    # The section's max_time is the bundle's walltime, not scaled by size.
    assert resolve_bundle_settings(
        {"max_time": "24:00:00", "bundle_small_structures": {"max_per_job": 20}}
    ) == BundleSettings(max_atoms=3, max_per_job=20)


# --- planning --------------------------------------------------------------


@pytest.mark.unit
def test_only_small_single_points_are_bundled_in_order():
    structures = [
        _cluster(1),
        _cluster(5),  # too many atoms
        _cluster(2),
        _cluster(3, needs_relaxation=True),  # a geometry optimisation
        _cluster(3),
        _cluster(2),
    ]
    settings = BundleSettings(max_atoms=3, max_per_job=2)
    # [0, 2], [4, 5]
    assert plan_bundles(structures, settings, allow_relaxation=True) == [
        [0, 2],
        [4, 5],
    ]
    # Without relaxation everything is a single point, structure 3 included.
    assert plan_bundles(structures, settings, allow_relaxation=False) == [
        [0, 2],
        [3, 4],
    ]


@pytest.mark.unit
def test_a_lone_leftover_is_not_a_bundle():
    settings = BundleSettings(max_atoms=3, max_per_job=2)
    assert plan_bundles([_cluster(1)] * 3, settings, allow_relaxation=False) == [[0, 1]]


@pytest.mark.unit
def test_bundle_job_name():
    assert bundle_job_name(run_sp_emt, 4, 20) == "sp_emt_x20_4"


# --- the remote worker -----------------------------------------------------


@pytest.mark.unit
def test_worker_runs_each_structure_into_its_own_directory(tmp_path):
    out_dirs = [str(tmp_path / f"ase_output_{i}") for i in range(3)]
    ok = run_sp_bundle(
        [_cluster(1), _cluster(2), _cluster(3)],
        out_dirs,
        run_sp_emt,
        {"name": _NAME},
    )
    assert ok == [True, True, True]
    for n, out_dir in enumerate(out_dirs, start=1):
        result = read(Path(out_dir, f"{_NAME}.xyz"))
        assert len(result) == n
        assert np.isfinite(result.info["REF_energy"])
        assert result.info["dft_wall_time_s"] >= 0


@pytest.mark.unit
def test_one_failure_does_not_stop_the_bundle(tmp_path):
    out_dirs = [str(tmp_path / f"ase_output_{i}") for i in range(3)]
    # EMT has no parameters for U.
    ok = run_sp_bundle(
        [_cluster(1), _cluster(1, "U"), _cluster(2)],
        out_dirs,
        run_sp_emt,
        {"name": _NAME},
    )
    assert ok == [True, False, True]
    assert Path(out_dirs[0], f"{_NAME}.xyz").exists()
    assert not Path(out_dirs[1], f"{_NAME}.xyz").exists()
    assert "Traceback" in Path(out_dirs[1], BUNDLE_ERROR_FILE).read_text()
    assert Path(out_dirs[2], f"{_NAME}.xyz").exists()


@pytest.mark.unit
def test_a_bundle_where_everything_fails_raises(tmp_path):
    out_dirs = [str(tmp_path / f"ase_output_{i}") for i in range(2)]
    with pytest.raises(RuntimeError, match="All 2 single points"):
        run_sp_bundle(
            [_cluster(1, "U"), _cluster(1, "U")], out_dirs, run_sp_emt, {"name": _NAME}
        )


# --- the submitter ---------------------------------------------------------


def _capture(monkeypatch) -> dict:
    captured: dict = {}

    def _run(self, function, job_configs, **kwargs):
        captured["job_configs"] = job_configs
        captured["kwargs"] = kwargs
        return [None] * len(job_configs)

    monkeypatch.setattr(
        "alomancy.remote_submission.executor.RemoteJobExecutor.run_and_wait", _run
    )
    return captured


def _remote_info():
    remote_info = MagicMock()
    remote_info.job_name = _NAME
    remote_info.sys_name = "no-such-system"
    return remote_info


@pytest.mark.unit
def test_submitter_keeps_every_structure_in_its_own_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured = _capture(monkeypatch)
    structures = [_cluster(1), _cluster(20), _cluster(2), _cluster(3)]
    ase_remote_submitter(
        remote_info=_remote_info(),
        base_name="initialization",
        input_atoms_list=structures,
        per_structure_function=[run_sp_emt, run_go_emt, run_sp_emt, run_sp_emt],
        batch=2,
        function_kwargs={"high_accuracy_eval_job_dict": {"name": _NAME}},
        max_output_dir_len=None,
        bundles=[[0, 2, 3]],
        bundle_function=run_sp_bundle,
        bundle_resources="bundle resources",
    )
    batch = "results/initialization/high_accuracy_evaluation/batch_2"
    single, bundle = captured["job_configs"]
    assert captured["kwargs"]["common_output_pattern"] is None
    assert single["job_name"] == "go_emt_1"
    assert single["output_files"] == [f"{batch}/{ASE_OUTPUT_PREFIX}_1"]
    assert "resources" not in single
    assert bundle["function"] is run_sp_bundle
    assert bundle["job_name"] == "sp_emt_x3_0"
    assert bundle["resources"] == "bundle resources"
    assert bundle["items"] == ["structure_2_0", "structure_2_2", "structure_2_3"]
    out_dirs = [f"{batch}/{ASE_OUTPUT_PREFIX}_{i}" for i in (0, 2, 3)]
    assert bundle["output_files"] == out_dirs
    assert bundle["function_kwargs"]["out_dirs"] == out_dirs
    assert bundle["function_kwargs"]["sp_function"] is run_sp_emt
    assert bundle["function_kwargs"]["input_structures"] == [
        structures[i] for i in (0, 2, 3)
    ]
    assert bundle["function_kwargs"]["high_accuracy_eval_job_dict"] == {"name": _NAME}


@pytest.mark.unit
def test_without_bundles_the_job_index_names_the_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured = _capture(monkeypatch)
    ase_remote_submitter(
        remote_info=_remote_info(),
        base_name="al_loop_0",
        input_atoms_list=[_cluster(1), _cluster(1)],
        function=run_sp_emt,
        max_output_dir_len=None,
    )
    assert captured["kwargs"]["common_output_pattern"].endswith(
        f"{ASE_OUTPUT_PREFIX}_{{job_id}}"
    )
    assert all("output_files" not in c for c in captured["job_configs"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "bundles, functions, match",
    [
        ([[0, 1], [1, 2]], [run_sp_emt] * 3, "disjoint"),
        ([[0, 5]], [run_sp_emt] * 3, "disjoint"),
        ([[0, 1]], [run_sp_emt, run_go_emt, run_sp_emt], "one single-point function"),
    ],
)
def test_submitter_rejects_bad_bundles(
    tmp_path, monkeypatch, bundles, functions, match
):
    monkeypatch.chdir(tmp_path)
    _capture(monkeypatch)
    with pytest.raises(ValueError, match=match):
        ase_remote_submitter(
            remote_info=_remote_info(),
            base_name="al_loop_0",
            input_atoms_list=[_cluster(1)] * 3,
            per_structure_function=functions,
            max_output_dir_len=None,
            bundles=bundles,
            bundle_function=run_sp_bundle,
            bundle_resources="bundle resources",
        )


# --- the executor: a job's own resources reach job.start -----------------


class _Job:
    def __init__(self, name, stage_dir, resources):
        self.name = name
        self.id = f"{name}_id"
        self.remote_id = None
        self.stage_dir = stage_dir
        self.status = "created"
        self._alomancy_item = name
        self._alomancy_loop = 0
        self._alomancy_resources = resources
        self.started_with = None

    def start(self, **kwargs):
        self.started_with = kwargs["resources"]
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.status = "submitted"

    def get_results(self, **kwargs):
        time.sleep(0.01)
        self.status = "succeeded"
        return self.name, "", ""


@pytest.mark.unit
def test_a_job_computing_several_items_names_each_in_its_events():
    from alomancy.analysis.report.current_events import _items
    from alomancy.remote_submission.executor import _item_data

    job = SimpleNamespace(
        _alomancy_item="structure_bundle_0_0",
        _alomancy_items=["structure_0_0", "structure_0_1"],
    )
    assert _items({"data": _item_data(job)}) == [
        "structure_0_0",
        "structure_0_1",
        "structure_bundle_0_0",
    ]
    assert _item_data(SimpleNamespace(_alomancy_item="fit_0")) == {"item": "fit_0"}


@pytest.mark.unit
def test_a_job_with_its_own_resources_starts_with_them(tmp_path, monkeypatch):
    status_file = tmp_path / "remote_status.json"
    monkeypatch.setattr(progress, "STATUS_FILE", status_file)
    remote_info = SimpleNamespace(
        resources="section resources",
        sys_name="test-hpc",
        job_name=_NAME,
        timeout=10,
        check_interval=0.001,
        max_num_of_concurrent_jobs=2,
    )
    executor = RemoteJobExecutor(remote_info)
    single = _Job("single", tmp_path / "a", None)
    bundle = _Job("bundle", tmp_path / "b", "bundle resources")
    executor.jobs = [single, bundle]
    assert executor.run_all_jobs_bounded() == ["single", "bundle"]
    assert single.started_with == "section resources"
    assert bundle.started_with == "bundle resources"
    assert json.loads(status_file.read_text())["finished"] is True


# --- the orchestrator -----------------------------------------------------


def _label(atoms: Atoms) -> None:
    atoms.info["REF_energy"] = -1.0
    atoms.calc = SinglePointCalculator(
        atoms, energy=-1.0, forces=np.zeros((len(atoms), 3))
    )


def _fake_submit(
    *, base_name, input_atoms_list, batch, bundles=None, slots=None, **_kwargs
):
    """Writes a result where each structure's job would (its slot, as
    ase_remote_submitter places it)."""
    for i, atoms in enumerate(input_atoms_list):
        b, slot = slots[i] if slots is not None else (batch, i)
        d = Path(
            f"results/{base_name}/high_accuracy_evaluation/batch_{b}",
            f"{ASE_OUTPUT_PREFIX}_{slot}",
        )
        d.mkdir(parents=True, exist_ok=True)
        _label(atoms)
        ase_write(str(d / f"{_NAME}.xyz"), atoms, format="extxyz")
    return {}


def _evaluate(structures, config, **overrides):
    kwargs = {
        "structures": structures,
        "config": {"evaluator": "qe", "max_vdw_volume_ratio": None, **config},
        "base_name": "initialization",
        "name": _NAME,
        "hpc": {"hpc_name": "test-hpc", "pre_cmds": [], "partitions": ["test"]},
        "max_time": "30m",
        "allow_relaxation": True,
    }
    kwargs.update(overrides)
    return high_accuracy_evaluation(**kwargs)


@pytest.mark.unit
def test_orchestrator_bundles_small_single_points_with_max_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    structures = [_cluster(1, "Cu"), _cluster(2, "Ag"), _cluster(3, "Au")]
    structures.append(_cluster(10, "Pt", needs_relaxation=True))
    with patch(f"{_MODULE}.ase_remote_submitter", side_effect=_fake_submit) as sub:
        results = _evaluate(
            structures,
            {"max_go_time": "8H", "bundle_small_structures": {"max_per_job": 3}},
        )
    assert len(results) == 4
    kwargs = sub.call_args.kwargs
    assert kwargs["bundles"] == [[0, 1, 2]]
    assert kwargs["bundle_function"] is run_sp_bundle
    # The GO structure is unbundled and keeps max_go_time; the bundle gets
    # the section's max_time.
    assert kwargs["remote_info"].resources.max_time == 8 * 3600
    assert kwargs["bundle_resources"].max_time == 1800
    assert [fn.__name__ for fn in kwargs["per_structure_function"]] == [
        "run_sp_qe",
        "run_sp_qe",
        "run_sp_qe",
        "run_go_qe",
    ]


@pytest.mark.unit
def test_bundled_single_points_alone_do_not_take_max_go_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    structures = [_cluster(1, "Cu"), _cluster(2, "Ag"), _cluster(5, "Pt")]
    with patch(f"{_MODULE}.ase_remote_submitter", side_effect=_fake_submit) as sub:
        _evaluate(
            structures,
            {"max_go_time": "8H", "bundle_small_structures": {}},
            allow_relaxation=False,
        )
    kwargs = sub.call_args.kwargs
    assert kwargs["bundles"] == [[0, 1]]
    assert kwargs["remote_info"].resources.max_time == 1800


@pytest.mark.unit
def test_without_the_block_nothing_is_bundled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with patch(f"{_MODULE}.ase_remote_submitter", side_effect=_fake_submit) as sub:
        _evaluate([_cluster(1), _cluster(2, "Ag")], {})
    assert "bundles" not in sub.call_args.kwargs


@pytest.mark.unit
def test_restart_resubmits_only_the_bundled_structure_that_failed(
    tmp_path, monkeypatch
):
    """A bundle that ran two of three structures: on restart only the
    third is submitted, found by digest like any other unfinished job."""
    monkeypatch.chdir(tmp_path)
    structures = [_cluster(1, "Cu"), _cluster(2, "Ag"), _cluster(3, "Au")]

    def _partial(*, base_name, input_atoms_list, batch, **_kwargs):
        for i, atoms in enumerate(input_atoms_list[:2]):
            d = Path(
                f"results/{base_name}/high_accuracy_evaluation/batch_{batch}",
                f"{ASE_OUTPUT_PREFIX}_{i}",
            )
            d.mkdir(parents=True, exist_ok=True)
            _label(atoms)
            ase_write(str(d / f"{_NAME}.xyz"), atoms, format="extxyz")
        return {}

    config = {"bundle_small_structures": {}}
    with patch(f"{_MODULE}.ase_remote_submitter", side_effect=_partial):
        _evaluate([s.copy() for s in structures], config)
    # The phase was marked done with 2 results; a new phase run (as after a
    # failed loop's restart) is simulated by removing the sentinel.
    for sentinel in Path("results/initialization").glob("*.done"):
        sentinel.unlink()
    with patch(f"{_MODULE}.ase_remote_submitter", side_effect=_fake_submit) as sub:
        results = _evaluate([s.copy() for s in structures], config)
    resubmitted = sub.call_args.kwargs["input_atoms_list"]
    assert [a.get_chemical_formula() for a in resubmitted] == ["Au3"]
    # A single leftover structure isn't a bundle.
    assert "bundles" not in sub.call_args.kwargs
    assert sorted(a.get_chemical_formula() for a in results) == ["Ag2", "Au3", "Cu"]
