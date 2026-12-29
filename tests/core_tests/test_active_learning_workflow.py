"""Tests for core/active_learning_workflow.py -- the generic AL workflow
parent -- exercised through its CommitteeUncertaintyWorkflow child (the
parent is abstract). Committee-specific selection and loop order live in
test_committee_uncertainty_workflow.py.

The loop-control logic in run() (restart, plotting call sites, train_only/
fixed_test branching, DB writes) was originally copied largely as-is from
the now-removed BaseActiveLearningWorkflow.run() -- these tests focus on
what's new: registry-resolved module dispatch, the shared validation
split, the partial-aware per-fit restart mechanism, generalized committee
scoring, and cross-loop metrics aggregation.
"""

import json
import logging
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from alomancy.core.active_learning_workflow import (
    LoopContext,
    TrainedModel,
    _flatten_settings,
    _is_user_specified,
    _resolve_effective_phase_dict,
    _select_validation_split,
    build_workflow,
    phase,
)
from alomancy.core.committee_uncertainty_workflow import CommitteeUncertaintyWorkflow
from alomancy.mlip.base import (
    ALomancyTrainer,
    CalculatorSpec,
    installed_trainers,
    run_training,
)
from alomancy.mlip.evaluation import prediction_metrics, save_evaluation
from alomancy.mlip.predict import predict_with_model
from alomancy.remote_submission import progress

_MODULE = "alomancy.core.active_learning_workflow"


# ---------------------------------------------------------------------------
# Shared fixtures/helpers
# ---------------------------------------------------------------------------


# Tests that write the MACE backend's own fit files (*_stagetwo.model,
# compiled models): skipped in an install without MACE (alomancy[sevennet]).
_needs_mace = pytest.mark.skipif(
    "mace" not in installed_trainers(),
    reason="tests the MACE backend's files; needs alomancy[mace]",
)


@pytest.fixture
def workflow_jobs_dict(minimal_jobs_dict):
    """minimal_jobs_dict plus the new `general` section (renamed from
    `workflow`; decision 14: split-building parameters and
    num_of_models_in_committee -- renamed from size_of_committee -- move
    here from initialization/mlip_committee, nested under
    committee_uncertainty_kwargs to match the <dispatch_value>_kwargs
    convention; mlip_committee is renamed training)."""
    committee_size = minimal_jobs_dict["mlip_committee"]["num_of_models_in_committee"]
    minimal_jobs_dict["general"] = {
        "al_workflow": "committee_uncertainty",
        "elements": ["H"],
        "dataset_kwargs": {
            "target_config_types": ["IsolatedAtom"],
            "test_ratio": 0.1,
            "valid_fraction": 0.05,
        },
        "committee_uncertainty_kwargs": {
            "num_of_models_in_committee": committee_size,
        },
    }
    minimal_jobs_dict["training"] = minimal_jobs_dict.pop("mlip_committee")
    del minimal_jobs_dict["training"]["num_of_models_in_committee"]
    minimal_jobs_dict["training"]["trainer"] = installed_trainers()[0]
    # Section names are fixed to their keys; a config's `name` only warns.
    for section in minimal_jobs_dict.values():
        section.pop("name", None)
    return minimal_jobs_dict


def _make_workflow(tmp_path, jobs_dict, shared_db, **general_overrides):
    """CommitteeUncertaintyWorkflow now takes only jobs_dict -- every
    former constructor kwarg lives under jobs_dict["general"] instead
    (see the class's own module docstring). db is the one exception (a
    live object can't be a config value): set post-construction via the
    lazy `db` property/setter, which never pays for the real
    GlobalDatabase(db_path) construction this replaces."""
    general = jobs_dict.setdefault("general", {})
    general.setdefault(
        "dataset_kwargs",
        {"test_ratio": 0.1, "target_config_types": ["IsolatedAtom"]},
    )
    general.update(
        {
            "num_of_al_loops": 2,
            "plots": False,
            **general_overrides,
        }
    )
    wf = CommitteeUncertaintyWorkflow(jobs_dict=jobs_dict)
    wf.db = shared_db
    return wf


def _ctx(loop: int = 0, train=None, test=None) -> LoopContext:
    base_name = f"al_loop_{loop}"
    return LoopContext(
        loop=loop,
        base_name=base_name,
        workdir=Path("results", base_name),
        train=train or [],
        test=test or [],
        train_only=False,
        plots_dir=Path("results", "current_plots", base_name),
    )


def _atoms(symbol="H", config_type="init_dimer"):
    a = Atoms(symbol, positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    a.info["config_type"] = config_type
    a.info["REF_energy"] = 1.0
    a.arrays["REF_forces"] = np.zeros((1, 3))
    return a


# ---------------------------------------------------------------------------
# build_workflow
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildWorkflow:
    @pytest.mark.unit
    def test_dispatches_to_committee_uncertainty(
        self, tmp_path, workflow_jobs_dict, shared_db
    ):
        wf = build_workflow(jobs_dict=workflow_jobs_dict)
        wf.db = shared_db
        assert isinstance(wf, CommitteeUncertaintyWorkflow)

    @pytest.mark.unit
    def test_defaults_to_committee_uncertainty_when_absent(
        self, tmp_path, minimal_jobs_dict, shared_db
    ):
        minimal_jobs_dict["general"] = {
            "dataset_kwargs": {
                "test_ratio": 0.1,
                "target_config_types": ["IsolatedAtom"],
            },
        }
        wf = build_workflow(jobs_dict=minimal_jobs_dict)
        wf.db = shared_db
        assert isinstance(wf, CommitteeUncertaintyWorkflow)

    @pytest.mark.unit
    @pytest.mark.parametrize("missing", ["test_ratio", "target_config_types"])
    def test_raises_at_construction_when_required_committee_key_missing(
        self, tmp_path, minimal_jobs_dict, missing
    ):
        """Regression: a missing test_ratio used to surface as a KeyError
        only after an AL loop's DFT had finished, hours into a run."""
        committee = {"test_ratio": 0.1, "target_config_types": ["IsolatedAtom"]}
        del committee[missing]
        minimal_jobs_dict["general"] = {
            "dataset_kwargs": committee,
        }
        with pytest.raises(ValueError, match=missing):
            build_workflow(jobs_dict=minimal_jobs_dict)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("path", "old", "new"),
        [
            (("general",), "number_of_al_loops", "num_of_al_loops"),
            (
                ("general", "committee_uncertainty_kwargs"),
                "number_models_in_committee",
                "num_of_models_in_committee",
            ),
            (
                ("structure_generation", "structure_selection_kwargs"),
                "max_number_of_concurrent_jobs",
                "num_of_md_starts",
            ),
            (
                ("high_accuracy_evaluation",),
                "relax_max_steps",
                "max_num_of_relax_steps",
            ),
            (
                ("initialization", "amorphous_kwargs"),
                "num_amorphous",
                "num_of_amorphous_structures",
            ),
            (("initialization", "mp_kwargs"), "max_atom_number", "max_num_of_atoms"),
        ],
    )
    def test_raises_on_renamed_key(
        self, tmp_path, workflow_jobs_dict, shared_db, path, old, new
    ):
        node = workflow_jobs_dict
        for part in path:
            node = node.setdefault(part, {})
        node[old] = 3
        with pytest.raises(ValueError, match=rf"{old} -> .*{new}"):
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

    @pytest.mark.unit
    def test_renamed_key_error_lists_every_old_key(
        self, tmp_path, workflow_jobs_dict, shared_db
    ):
        workflow_jobs_dict["general"]["number_of_al_loops"] = 3
        workflow_jobs_dict.setdefault("initialization", {})["dimer_kwargs"] = {
            "num_dimers_per_combo": 2
        }
        with pytest.raises(ValueError) as exc_info:
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        assert "number_of_al_loops" in str(exc_info.value)
        assert "num_dimers_per_combo" in str(exc_info.value)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "old", ["desired_num_of_structures", "desired_number_of_structures"]
    )
    def test_old_desired_structures_key_points_at_new_keys(
        self, tmp_path, workflow_jobs_dict, shared_db, old
    ):
        workflow_jobs_dict["structure_generation"][old] = 50
        with pytest.raises(ValueError) as exc_info:
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        message = str(exc_info.value)
        assert f"structure_generation.{old} -> general.num_of_structures_per_loop" in (
            message
        )
        assert "num_of_structures_to_generate" in message

    @pytest.mark.unit
    def test_num_to_generate_defaults_to_ten_times_per_loop(
        self, tmp_path, workflow_jobs_dict, shared_db
    ):
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, num_of_structures_per_loop=7
        )
        assert wf.num_of_structures_per_loop == 7
        assert (
            wf.jobs_dict["structure_generation"]["num_of_structures_to_generate"] == 70
        )

    @pytest.mark.unit
    def test_num_to_generate_below_per_loop_raises(
        self, tmp_path, workflow_jobs_dict, shared_db
    ):
        workflow_jobs_dict["structure_generation"]["num_of_structures_to_generate"] = 9
        with pytest.raises(ValueError, match="num_of_structures_to_generate \\(9\\)"):
            _make_workflow(
                tmp_path, workflow_jobs_dict, shared_db, num_of_structures_per_loop=10
            )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("key", "bad"),
        [
            ("num_of_structures_per_loop", 0),
            ("num_of_structures_per_loop", True),
            ("num_of_structures_per_loop", 2.5),
            ("num_of_structures_to_generate", 0),
            ("num_of_structures_to_generate", "100"),
        ],
    )
    def test_non_positive_int_structure_counts_raise(
        self, tmp_path, workflow_jobs_dict, shared_db, key, bad
    ):
        if key == "num_of_structures_per_loop":
            workflow_jobs_dict["general"][key] = bad
        else:
            workflow_jobs_dict["structure_generation"][key] = bad
        with pytest.raises(ValueError, match=f"{key} must be a positive integer"):
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("to_generate", "warns"), [(10, True), (19, True), (20, False)]
    )
    def test_warns_when_num_to_generate_below_twice_per_loop(
        self, tmp_path, workflow_jobs_dict, shared_db, to_generate, warns
    ):
        workflow_jobs_dict["structure_generation"]["num_of_structures_to_generate"] = (
            to_generate
        )
        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append  # type: ignore[method-assign]
        module_logger = logging.getLogger("alomancy.core.active_learning_workflow")
        module_logger.addHandler(handler)
        try:
            _make_workflow(
                tmp_path, workflow_jobs_dict, shared_db, num_of_structures_per_loop=10
            )
        finally:
            module_logger.removeHandler(handler)
        events = [getattr(r, "event", None) for r in records]
        assert ("few_candidates_configured" in events) is warns

    @pytest.mark.unit
    def test_warns_on_unrecognised_general_key(
        self, tmp_path, minimal_jobs_dict, shared_db
    ):
        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append  # type: ignore[method-assign]
        # The module's own logger, not "alomancy": setup_logging (called in
        # __init__, before this warning) replaces the root alomancy handlers.
        alomancy_logger = logging.getLogger("alomancy.core.active_learning_workflow")
        alomancy_logger.addHandler(handler)
        try:
            _make_workflow(
                tmp_path,
                minimal_jobs_dict,
                shared_db,
                skip_initializatoin=False,
            )
        finally:
            alomancy_logger.removeHandler(handler)
        messages = [r.getMessage() for r in records if r.levelno == logging.WARNING]
        assert any("skip_initializatoin" in m for m in messages)

    @pytest.mark.unit
    def test_raises_on_unknown_al_workflow(self, minimal_jobs_dict):
        minimal_jobs_dict["general"] = {"al_workflow": "furthest_point_sampling"}
        with pytest.raises(ValueError, match=r"Unknown general\.al_workflow"):
            build_workflow(jobs_dict=minimal_jobs_dict)


# ---------------------------------------------------------------------------
# _select_validation_split (the workflow's per-loop validation carve-out)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSelectValidationSplit:
    def _dimers(self, n: int, config_type: str) -> list[Atoms]:
        return [
            Atoms(
                ["H"],
                positions=[[i, 0, 0]],
                cell=[5, 5, 5],
                pbc=True,
                info={"config_type": config_type},
            )
            for i in range(n)
        ]

    @pytest.mark.unit
    def test_carves_correct_fraction(self):
        eligible = self._dimers(100, "dimer")
        ineligible = self._dimers(10, "IsolatedAtom")
        all_training = eligible + ineligible
        new_train, valid = _select_validation_split(
            all_training, ["dimer"], valid_fraction=0.05, rng=np.random.default_rng(42)
        )
        assert len(valid) == 5
        assert len(new_train) == len(all_training) - 5

    @pytest.mark.unit
    def test_no_overlap(self):
        all_training = self._dimers(50, "dimer")
        new_train, valid = _select_validation_split(
            all_training, ["dimer"], valid_fraction=0.1, rng=np.random.default_rng(42)
        )
        train_ids = {id(a) for a in new_train}
        valid_ids = {id(a) for a in valid}
        assert train_ids.isdisjoint(valid_ids)

    @pytest.mark.unit
    def test_ineligible_always_in_train(self):
        eligible = self._dimers(20, "dimer")
        ineligible = self._dimers(5, "IsolatedAtom")
        all_training = eligible + ineligible
        new_train, _valid = _select_validation_split(
            all_training, ["dimer"], valid_fraction=0.2, rng=np.random.default_rng(42)
        )
        ineligible_ids = {id(a) for a in ineligible}
        assert ineligible_ids.issubset({id(a) for a in new_train})

    @pytest.mark.unit
    def test_empty_eligible_returns_all_training(self):
        all_training = self._dimers(10, "IsolatedAtom")
        new_train, valid = _select_validation_split(
            all_training, ["dimer"], valid_fraction=0.1, rng=np.random.default_rng(42)
        )
        assert valid == []
        assert len(new_train) == len(all_training)

    @pytest.mark.unit
    def test_rounds_to_zero_returns_all_training(self):
        all_training = self._dimers(1, "dimer")
        new_train, valid = _select_validation_split(
            all_training, ["dimer"], valid_fraction=0.05, rng=np.random.default_rng(42)
        )
        assert valid == []
        assert len(new_train) == 1


# ---------------------------------------------------------------------------
# predict_with_model
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestScoreStructuresWithMember:
    @pytest.mark.unit
    def test_resolves_calculator_and_scores_each_structure(self):
        fake_calc = MagicMock()
        structures = [_atoms(), _atoms()]
        for atoms in structures:
            atoms.calc = None

        with patch("alomancy.mlip.predict.get_trainer") as mock_get_trainer:
            mock_get_trainer.return_value = MagicMock(
                get_calculator=MagicMock(return_value=fake_calc)
            )
            with (
                patch.object(Atoms, "get_forces", lambda self: np.ones((1, 3))),
                patch.object(Atoms, "get_potential_energy", lambda self: -1.0),
            ):
                result = predict_with_model(
                    structures, "model.pt", "mace", {"device": "cpu"}
                )

        mock_get_trainer.assert_called_once_with("mace", {"device": "cpu"})
        mock_get_trainer.return_value.get_calculator.assert_called_once_with("model.pt")
        assert len(result["forces"]) == 2
        assert len(result["energies"]) == 2
        assert all(atoms.calc is fake_calc for atoms in structures)


# ---------------------------------------------------------------------------
# _cross_loop_metrics_dataframe
# ---------------------------------------------------------------------------


@_needs_mace
@pytest.mark.unit
class TestCrossLoopMetricsDataframe:
    @staticmethod
    def _split(error: float) -> dict:
        a = Atoms("Pd2", positions=[[0, 0, 0], [2.5, 0, 0]])
        a.info.update(REF_energy=-8.0, model_energy=-8.0 + 2 * error, config_type="d")
        a.set_array("REF_forces", np.zeros((2, 3)))
        a.set_array("model_forces", np.ones((2, 3)) * error)
        return prediction_metrics([a])

    def _write_fit(
        self, fit_dir: Path, error: float, valid_error: float | None = None
    ) -> None:
        fit_dir.mkdir(parents=True)
        model = fit_dir / "committee_stagetwo.model"
        model.write_bytes(b"checkpoint")
        splits = {"test": self._split(error)}
        if valid_error is not None:
            splits["valid"] = self._split(valid_error)
        save_evaluation(fit_dir, model, splits)

    @pytest.mark.unit
    def test_one_best_model_row_per_loop(self, tmp_path, monkeypatch, shared_db):
        monkeypatch.chdir(tmp_path)
        for loop in range(2):
            for fit_idx, error in enumerate([0.3, 0.1, 0.2]):
                self._write_fit(
                    Path(f"results/al_loop_{loop}/committee/fit_{fit_idx}"), error
                )

        wf = _make_workflow(tmp_path, {"initialization": {}}, shared_db)
        df = wf._cross_loop_metrics_dataframe("committee")

        assert df["al_loop"].to_list() == [0, 1]
        assert df["best_fit_idx"].to_list() == [1, 1]
        assert df["mae_f"].to_list() == pytest.approx([0.1, 0.1])
        assert "mae_f_std_dev" not in df.columns

    @pytest.mark.unit
    def test_best_chosen_on_valid_but_reports_test(
        self, tmp_path, monkeypatch, shared_db
    ):
        """The plotted model is the one MD uses (valid-best), not whichever
        happens to score best on test."""
        monkeypatch.chdir(tmp_path)
        committee = Path("results/al_loop_0/committee")
        self._write_fit(committee / "fit_0", error=0.05, valid_error=0.4)
        self._write_fit(committee / "fit_1", error=0.2, valid_error=0.1)

        wf = _make_workflow(tmp_path, {"initialization": {}}, shared_db)
        df = wf._cross_loop_metrics_dataframe("committee")

        row = df.row(0, named=True)
        assert row["al_loop"] == 0
        assert row["best_fit_idx"] == 1
        assert row["mae_f"] == pytest.approx(0.2)
        assert row["selection_split"] == "valid"

    @pytest.mark.unit
    def test_skips_loop_with_inconsistent_evaluations(
        self, tmp_path, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._write_fit(Path("results/al_loop_0/committee/fit_0"), 0.1, valid_error=0.1)
        self._write_fit(Path("results/al_loop_0/committee/fit_1"), 0.1)
        self._write_fit(Path("results/al_loop_1/committee/fit_0"), 0.2)

        wf = _make_workflow(tmp_path, {"initialization": {}}, shared_db)
        df = wf._cross_loop_metrics_dataframe("committee")

        assert df["al_loop"].to_list() == [1]

    @pytest.mark.unit
    def test_empty_when_no_loops(self, tmp_path, monkeypatch, shared_db):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, {"initialization": {}}, shared_db)
        df = wf._cross_loop_metrics_dataframe("committee")
        assert len(df) == 0

    @pytest.mark.unit
    def test_skips_loop_with_no_evaluations(self, tmp_path, monkeypatch, shared_db):
        monkeypatch.chdir(tmp_path)
        Path("results/al_loop_0/committee").mkdir(parents=True)
        self._write_fit(Path("results/al_loop_1/committee/fit_0"), 0.1)

        wf = _make_workflow(tmp_path, {"initialization": {}}, shared_db)
        df = wf._cross_loop_metrics_dataframe("committee")
        assert len(df) == 1


# ---------------------------------------------------------------------------
# _update_best_model
# ---------------------------------------------------------------------------


@_needs_mace
@pytest.mark.unit
class TestUpdateBestModel:
    @staticmethod
    def _write_fit(
        loop: int, fit_idx: int, valid_error: float, compiled: bool = True
    ) -> Path:
        fit_dir = Path(f"results/al_loop_{loop}/training/fit_{fit_idx}")
        fit_dir.mkdir(parents=True)
        model = fit_dir / "training_stagetwo.model"
        model.write_bytes(f"model {loop}-{fit_idx}".encode())
        if compiled:
            (fit_dir / "training_stagetwo_compiled.model").write_bytes(
                f"compiled {loop}-{fit_idx}".encode()
            )

        def structure(error, config_type):
            a = Atoms("Pd2", positions=[[0, 0, 0], [2.0, 0, 0]], cell=[4] * 3, pbc=True)
            a.info.update(
                REF_energy=-8.0,
                model_energy=-8.0 + 2 * error,
                config_type=config_type,
                REF_stresses=np.zeros(6),
                model_stress=np.full(6, error / 10),
            )
            a.set_array("REF_forces", np.zeros((2, 3)))
            a.set_array("model_forces", np.ones((2, 3)) * error)
            return a

        save_evaluation(
            fit_dir,
            model,
            {
                "valid": prediction_metrics([structure(valid_error, "init_MP")]),
                "test": prediction_metrics(
                    [structure(0.2, "init_MP"), structure(0.4, "high_sd")]
                ),
            },
        )
        return fit_dir

    @pytest.mark.unit
    def test_copies_valid_best_compiled_model_with_metadata(
        self, tmp_path, monkeypatch, workflow_jobs_dict, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        for fit_idx, error in enumerate([0.3, 0.1, 0.2]):
            self._write_fit(0, fit_idx, error)

        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        wf._update_best_model("al_loop_0", 3)

        best_dir = Path("results/best_model")
        assert (best_dir / "ALomancy_best_model.model").read_bytes() == b"compiled 0-1"
        metadata = json.loads((best_dir / "model_metadata.json").read_text())
        assert metadata["al_loop"] == 0
        assert metadata["fit_idx"] == 1
        assert metadata["selected_on_split"] == "valid"
        # The live panel's Best Model section gets the same record.
        assert progress.TRACKER.best_model == metadata
        test_errors = metadata["errors"]["test"]
        assert set(test_errors["config_types"]) == {"init_MP", "high_sd"}
        assert test_errors["config_types"]["high_sd"]["mae_f"] == pytest.approx(0.4)
        assert test_errors["config_types"]["high_sd"]["mae_stress"] == pytest.approx(
            0.04
        )
        assert "mae_e_per_atom" in test_errors

    @pytest.mark.unit
    def test_best_model_keeps_its_trainers_file_extension(
        self, tmp_path, monkeypatch, workflow_jobs_dict, shared_db
    ):
        """A SevenNet-style .pth model is saved as ALomancy_best_model.pth,
        not as a .model a MACE loader would pick up; an earlier loop's
        .model (another trainer) is removed."""
        monkeypatch.chdir(tmp_path)
        fit_dir = self._write_fit(0, 0, 0.1, compiled=False)
        (fit_dir / "model.pth").write_bytes(b"sevennet checkpoint")
        best_dir = Path("results/best_model")
        best_dir.mkdir(parents=True)
        (best_dir / "ALomancy_best_model.model").write_bytes(b"older mace model")

        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = MagicMock(deployable_model_path=lambda d: Path(d) / "model.pth")
        with patch.object(wf, "trainer", return_value=trainer):
            wf._update_best_model("al_loop_0", 1)

        assert sorted(p.name for p in best_dir.iterdir()) == [
            "ALomancy_best_model.pth",
            "model_metadata.json",
        ]
        metadata = json.loads((best_dir / "model_metadata.json").read_text())
        assert metadata["model_file"] == "ALomancy_best_model.pth"
        assert metadata["trainer"] == installed_trainers()[0]

    @pytest.mark.unit
    def test_later_loop_replaces_previous_best_model(
        self, tmp_path, monkeypatch, workflow_jobs_dict, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        for loop in range(2):
            self._write_fit(loop, 0, 0.1)
            self._write_fit(loop, 1, 0.2)
        Path("results/best_model").mkdir(parents=True)
        Path("results/best_model/old_name.model").write_bytes(b"stale")

        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        wf._update_best_model("al_loop_0", 2)
        wf._update_best_model("al_loop_1", 2)

        best_dir = Path("results/best_model")
        assert sorted(p.name for p in best_dir.glob("*.model")) == [
            "ALomancy_best_model.model"
        ]
        assert (best_dir / "ALomancy_best_model.model").read_bytes() == b"compiled 1-0"
        metadata = json.loads((best_dir / "model_metadata.json").read_text())
        assert metadata["al_loop"] == 1

    @pytest.mark.unit
    def test_missing_compiled_model_keeps_previous(
        self, tmp_path, monkeypatch, workflow_jobs_dict, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._write_fit(0, 0, 0.1)
        self._write_fit(1, 0, 0.1, compiled=False)

        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        wf._update_best_model("al_loop_0", 1)
        wf._update_best_model("al_loop_1", 1)

        best_dir = Path("results/best_model")
        assert (best_dir / "ALomancy_best_model.model").read_bytes() == b"compiled 0-0"
        assert (
            json.loads((best_dir / "model_metadata.json").read_text())["al_loop"] == 0
        )


# ---------------------------------------------------------------------------
# _store_predictions_and_cleanup
# ---------------------------------------------------------------------------


@_needs_mace
@pytest.mark.unit
class TestStorePredictionsAndCleanup:
    @pytest.mark.unit
    def test_stores_predictions_and_removes_checkpoints(
        self, tmp_path, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        fit_dir = Path("results/al_loop_0/committee/fit_0")
        checkpoints_dir = fit_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True)
        (checkpoints_dir / "epoch_1.pt").write_bytes(b"x")
        # MACE deletes checkpoints/ and the unused stage-one models only
        # once its compiled model exists.
        (fit_dir / "training_stagetwo_compiled.model").write_bytes(b"compiled")
        (fit_dir / "training_stagetwo.model").write_bytes(b"stagetwo")
        for stage_one in ("training.model", "training_compiled.model"):
            (fit_dir / stage_one).write_bytes(b"stage one")

        wf = _make_workflow(tmp_path, {"initialization": {}}, shared_db)
        results = {0: ("model.pt", "model_compiled.pt", {"test": {}})}

        with (
            patch(
                f"{_MODULE}.read_predictions",
                return_value={0: {"energy": -1.0, "forces": [[0.0, 0.0, 0.0]]}},
            ),
            patch.object(wf.db, "store_model_predictions") as mock_store,
        ):
            wf._store_predictions_and_cleanup("al_loop_0", "committee", results)

        mock_store.assert_called_once_with(
            0, 0, {0: {"energy": -1.0, "forces": [[0.0, 0.0, 0.0]]}}
        )
        assert not checkpoints_dir.exists()
        assert sorted(p.name for p in fit_dir.glob("*.model")) == [
            "training_stagetwo.model",
            "training_stagetwo_compiled.model",
        ]

    @pytest.mark.unit
    def test_no_cleanup_when_compiled_model_missing(
        self, tmp_path, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        fit_dir = Path("results/al_loop_0/committee/fit_0")
        checkpoints_dir = fit_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True)
        (fit_dir / "training.model").write_bytes(b"stage one")

        wf = _make_workflow(tmp_path, {"initialization": {}}, shared_db)
        results = {0: ("model.pt", None, {"test": {}})}

        with patch(f"{_MODULE}.read_predictions", return_value={}):
            wf._store_predictions_and_cleanup("al_loop_0", "committee", results)

        assert checkpoints_dir.exists()
        assert (fit_dir / "training.model").exists()


# ---------------------------------------------------------------------------
# train_models
# ---------------------------------------------------------------------------


def _fit_index(fit_dir) -> int:
    return int(Path(fit_dir).name.rsplit("_", 1)[1])


class _FakeTrainer:
    """Stand-in ALomancyTrainer whose "outputs" are marker files, so
    train_models' success rule (outputs exist and read back) can be
    exercised: `submit_n` below writes a fit's marker when that job
    succeeds, the way a real remote job syncs back its model and
    evaluation."""

    @staticmethod
    def marker(fit_idx: int) -> Path:
        return Path(f"fit_{fit_idx}.outputs")

    def output_paths(self, fit_dir):
        return [self.marker(_fit_index(fit_dir))]

    def read_existing_result(self, fit_dir):
        return (f"fit_{_fit_index(fit_dir)}.pt", None, {})

    def deployable_model_path(self, fit_dir):
        return None

    def cleanup(self, fit_dir):
        pass

    def submit_n(self, outcome):
        """A fake submit_n. `outcome(fit_idx, attempt)` is "ok" (job
        returns and writes outputs), "fail" (job returns None, with an
        error of its own), "fail_same" (returns None, with the same error
        as every other "fail_same" fit) or "unevaluated" (job returns a
        result but writes no outputs)."""
        calls: list[list[int]] = []

        def fake(function, job_configs, remote_info, failures=None, **kwargs):
            fit_indices = [
                _fit_index(jc["function_kwargs"]["fit_dir"]) for jc in job_configs
            ]
            attempt = len(calls)
            calls.append(fit_indices)
            results = []
            for position, fit_idx in enumerate(fit_indices):
                result = outcome(fit_idx, attempt)
                if result == "ok":
                    self.marker(fit_idx).write_text("done")
                failed = result.startswith("fail")
                if failed and failures is not None:
                    failures[position] = (
                        "AssertionError: No CUDA device available!"
                        if result == "fail_same"
                        else f"RuntimeError: fit {fit_idx} crashed"
                    )
                results.append(None if failed else "x.pt")
            return results

        return fake, calls


@pytest.mark.unit
class TestTrainMlip:
    def _prepare_loop_dir(self, base_name: str, n_train: int = 5) -> None:
        workdir = Path("results", base_name)
        workdir.mkdir(parents=True)
        write(
            str(workdir / "train_set.xyz"),
            [_atoms() for _ in range(n_train)],
            format="extxyz",
        )
        write(str(workdir / "test_set.xyz"), [_atoms()], format="extxyz")

    @pytest.mark.unit
    def test_submits_all_fits_when_none_cached(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(lambda fit_idx, attempt: "ok")

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit) as mock_submit_n,
            patch(f"{_MODULE}.get_remote_info"),
            patch.object(wf, "_store_predictions_and_cleanup"),
        ):
            models = wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == [[0, 1, 2]]
        assert [m.model_path for m in models] == ["fit_0.pt", "fit_1.pt", "fit_2.pt"]
        # isolated_atom_energies is computed once locally from the DB and
        # passed to every fit so the trainer can default its reference
        # energies; each job runs the generic run_training worker.
        assert mock_submit_n.call_args.args[0] is run_training
        job_configs = mock_submit_n.call_args.args[1]
        kwargs = job_configs[0]["function_kwargs"]
        assert kwargs["isolated_atom_energies"] == wf.db.get_isolated_atom_energies()
        assert kwargs["trainer"] == installed_trainers()[0]
        assert kwargs["fit_dir"] == str(Path("results/al_loop_0/training/fit_0"))
        assert kwargs["seed"] == 803

    @pytest.mark.unit
    def test_reuses_cached_fits_and_only_submits_missing(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        trainer.marker(0).write_text("cached")
        fake_submit, calls = trainer.submit_n(lambda fit_idx, attempt: "ok")

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            patch.object(wf, "_store_predictions_and_cleanup"),
        ):
            wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == [[1, 2]]  # fit_0 was cached

    @pytest.mark.unit
    def test_empty_training_set_raises_before_submitting(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """An empty train set (e.g. a start_from import that found nothing)
        fails locally instead of after a remote fit's whole queue wait."""
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0", n_train=0)
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(lambda fit_idx, attempt: "ok")

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            patch.object(wf, "_store_predictions_and_cleanup"),
            pytest.raises(ValueError, match="training set is empty"),
        ):
            wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == []

    @pytest.mark.unit
    def test_failed_fit_retried_once_and_recovers(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(
            lambda fit_idx, attempt: "fail" if (fit_idx, attempt) == (1, 0) else "ok"
        )

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            patch.object(wf, "_store_predictions_and_cleanup"),
        ):
            models = wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == [[0, 1, 2], [1]]
        assert [m.fit_idx for m in models] == [0, 1, 2]

    @pytest.mark.unit
    def test_unevaluated_fit_counts_as_failed_and_is_retried(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """A job that returns but leaves no evaluation (e.g. the trainer's
        evaluation step bailed out) is retried, not treated as trained."""
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(
            lambda fit_idx, attempt: (
                "unevaluated" if (fit_idx, attempt) == (2, 0) else "ok"
            )
        )

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            patch.object(wf, "_store_predictions_and_cleanup"),
        ):
            models = wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == [[0, 1, 2], [2]]
        assert len(models) == 3

    @pytest.mark.unit
    def test_raises_when_retry_still_leaves_too_few(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(
            lambda fit_idx, attempt: "fail" if fit_idx == 0 else "ok"
        )

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            pytest.raises(RuntimeError, match="only 2 trained model"),
        ):
            wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == [[0, 1, 2], [0]]

    @pytest.mark.unit
    def test_identical_failures_of_every_fit_are_not_retried(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """Every fit failing the same way (no GPU, missing ExPyRe system)
        would fail again after another queue wait: no retry."""
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(lambda fit_idx, attempt: "fail_same")

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            pytest.raises(RuntimeError, match="only 0 trained model"),
        ):
            wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == [[0, 1, 2]]

    @pytest.mark.unit
    def test_different_failures_of_every_fit_are_retried(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(
            lambda fit_idx, attempt: "fail" if attempt == 0 else "ok"
        )

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            patch.object(wf, "_store_predictions_and_cleanup"),
        ):
            models = wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == [[0, 1, 2], [0, 1, 2]]
        assert len(models) == 3

    @pytest.mark.unit
    def test_empty_test_set_raises_before_submitting(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """Every fit used to fail on the node reading an empty test_set.xyz
        (and be retried): now the driver stops first."""
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        Path("results", "al_loop_0", "test_set.xyz").write_text("")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(lambda fit_idx, attempt: "ok")

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
            pytest.raises(ValueError, match="test set is empty"),
        ):
            wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        assert calls == []

    @_needs_mace
    @pytest.mark.unit
    def test_recognizes_real_checkpoint_evaluation_on_restart(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """End-to-end restart recognition through the real mlip_trainer
        registry entry (trainer.py's output_paths/read_existing_result),
        not a mocked-away resolve() -- ported from the now-removed
        standard_active_learning.py/test_checkpoint_evaluation.py's
        test_train_only_recognizes_evaluated_stage_one_checkpoint, which
        exercised the same real-on-disk-checkpoint scenario against
        ActiveLearningStandardMACE.train_mlip before that class existed
        here as CommitteeUncertaintyWorkflow._train_mlip."""
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        for fit_idx in range(3):
            fit_dir = Path("results/al_loop_0/training", f"fit_{fit_idx}")
            fit_dir.mkdir(parents=True)
            model = fit_dir / "training_stagetwo.model"
            model.write_bytes(b"stage one checkpoint")
            metrics = prediction_metrics([_atoms_scored()])
            save_evaluation(fit_dir, model, {"test": metrics})

        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        with (
            patch(f"{_MODULE}.submit_n") as mock_submit_n,
            patch.object(wf, "_store_predictions_and_cleanup"),
            patch.object(
                wf, "_cross_loop_metrics_dataframe", return_value=pl.DataFrame()
            ),
        ):
            wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        mock_submit_n.assert_not_called()

    @pytest.mark.unit
    def test_raises_when_fewer_than_three_succeed(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare_loop_dir("al_loop_0")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        fake_entry = MagicMock()
        fake_entry.output_paths.return_value = [Path("does_not_exist.model")]

        with (
            patch.object(wf, "trainer", return_value=fake_entry),
            patch(f"{_MODULE}.submit_n", return_value=[None, None, None]),
            patch(f"{_MODULE}.get_remote_info"),
            pytest.raises(RuntimeError, match="only 0 trained model"),
        ):
            wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

    @pytest.mark.unit
    def test_phase_done_reloads_cached_models_without_training(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        Path("results/al_loop_0").mkdir(parents=True)
        Path("results/al_loop_0/train_mlip.done").write_text("done\n")
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        fake_entry = MagicMock()
        fake_entry.read_existing_result.side_effect = lambda fit_dir: (
            f"model_{_fit_index(fit_dir)}.pt",
            None,
            {},
        )

        with (
            patch.object(wf, "trainer", return_value=fake_entry),
            patch(f"{_MODULE}.submit_n") as mock_submit_n,
        ):
            models = wf.train_models(_ctx(0), wf.seeds(3), min_successful=3)

        mock_submit_n.assert_not_called()
        assert [m.fit_idx for m in models] == [0, 1, 2]
        assert [m.seed for m in models] == [803, 804, 805]
        assert models[1].model_path == "model_1.pt"


def _atoms_scored():
    a = Atoms("Pd2", positions=[[0, 0, 0], [2.5, 0, 0]])
    a.info.update(REF_energy=-8.0, model_energy=-8.0, config_type="d")
    a.set_array("REF_forces", np.zeros((2, 3)))
    a.set_array("model_forces", np.zeros((2, 3)))
    return a


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


def _model(fit_idx: int) -> TrainedModel:
    return TrainedModel(
        fit_idx=fit_idx,
        seed=803 + fit_idx,
        model_path=f"model_{fit_idx}.pt",
        compiled_model_path=None,
        metrics={},
        fit_dir=Path("results/al_loop_0/training", f"fit_{fit_idx}"),
    )


@pytest.mark.unit
def _fake_predict_submit_n(outcome):
    """A submit_n stand-in for predict: *outcome(fit_idx, attempt)* is "ok",
    "fail" (a distinct error per fit) or "fail_same" (one shared error).
    Returns (fake, calls), calls being the fit indices of each submission."""
    attempts: dict[int, int] = {}
    calls: list[list[int]] = []

    def fake(function, job_configs, remote_info, failures=None, **kwargs):
        assert function is predict_with_model
        batch = [int(jc["item"].removeprefix("fit_")) for jc in job_configs]
        calls.append(batch)
        outputs = []
        for position, fit_idx in enumerate(batch):
            attempt = attempts.get(fit_idx, 0)
            attempts[fit_idx] = attempt + 1
            result = outcome(fit_idx, attempt)
            if result == "ok":
                outputs.append(
                    {"forces": [np.zeros((1, 3))], "energies": [1.0 + fit_idx]}
                )
                continue
            outputs.append(None)
            if failures is not None:
                failures[position] = (
                    "RuntimeError: CUDA unavailable"
                    if result == "fail_same"
                    else f"RuntimeError: fit_{fit_idx} broke"
                )
        return outputs

    return fake, calls


def _event_collector():
    """Handler collecting alomancy log records (caplog doesn't see them)."""
    records: list[logging.LogRecord] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    return _Collector(), records


@pytest.mark.unit
class TestPredict:
    @staticmethod
    def _predict(tmp_path, minimal_jobs_dict, shared_db, outcome, fits, **kwargs):
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)
        fake, calls = _fake_predict_submit_n(outcome)
        handler, records = _event_collector()
        al_logger = logging.getLogger("alomancy")
        al_logger.addHandler(handler)
        try:
            with (
                patch(f"{_MODULE}.submit_n", side_effect=fake),
                patch(f"{_MODULE}.get_remote_info"),
            ):
                result = wf.predict(
                    _ctx(0), [_model(i) for i in fits], [_atoms()], **kwargs
                )
        finally:
            al_logger.removeHandler(handler)
        events = [getattr(r, "event", None) for r in records]
        return result, calls, events

    @pytest.mark.unit
    def test_one_batch_one_result_per_model(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        result, calls, events = self._predict(
            tmp_path, minimal_jobs_dict, shared_db, lambda i, a: "ok", [2, 0]
        )
        assert calls == [[2, 0]]
        assert [(m.fit_idx, p["energies"]) for m, p in result] == [
            (2, [3.0]),
            (0, [1.0]),
        ]
        assert "prediction_retry" not in events

    @pytest.mark.unit
    def test_failed_member_retried_once_and_recovers(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        result, calls, events = self._predict(
            tmp_path,
            minimal_jobs_dict,
            shared_db,
            lambda i, a: "fail" if (i, a) == (1, 0) else "ok",
            [0, 1, 2],
            min_successful=3,
        )
        assert calls == [[0, 1, 2], [1]]
        assert [m.fit_idx for m, _ in result] == [0, 1, 2]
        assert "prediction_retry" in events
        assert "prediction_missing" not in events

    @pytest.mark.unit
    def test_proceeds_without_a_member_that_fails_twice(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        result, calls, events = self._predict(
            tmp_path,
            minimal_jobs_dict,
            shared_db,
            lambda i, a: "fail" if i == 3 else "ok",
            [0, 1, 2, 3],
            min_successful=3,
            required=_model(0),
        )
        assert calls == [[0, 1, 2, 3], [3]]
        assert [m.fit_idx for m, _ in result] == [0, 1, 2]
        assert "prediction_missing" in events

    @pytest.mark.unit
    def test_raises_when_fewer_than_the_minimum_succeed(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RuntimeError, match="only 2 of 3 models succeeded"):
            self._predict(
                tmp_path,
                minimal_jobs_dict,
                shared_db,
                lambda i, a: "fail" if i == 2 else "ok",
                [0, 1, 2],
                min_successful=3,
            )

    @pytest.mark.unit
    def test_raises_when_the_required_model_fails(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        """The best model generated the candidates: without its own
        prediction there is no base for the committee spread."""
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RuntimeError, match=r"fit_0 .*needs.*fit_0 broke"):
            self._predict(
                tmp_path,
                minimal_jobs_dict,
                shared_db,
                lambda i, a: "fail" if i == 0 else "ok",
                [0, 1, 2, 3],
                min_successful=3,
                required=_model(0),
            )

    @pytest.mark.unit
    def test_identical_failures_of_every_member_are_not_retried(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)
        handler, records = _event_collector()
        al_logger = logging.getLogger("alomancy")
        al_logger.addHandler(handler)
        fake, calls = _fake_predict_submit_n(lambda i, a: "fail_same")
        try:
            with (
                patch(f"{_MODULE}.submit_n", side_effect=fake),
                patch(f"{_MODULE}.get_remote_info"),
                pytest.raises(RuntimeError, match="CUDA unavailable"),
            ):
                wf.predict(_ctx(0), [_model(0), _model(1)], [_atoms()])
        finally:
            al_logger.removeHandler(handler)
        assert calls == [[0, 1]]
        assert "prediction_retry_skipped" in [
            getattr(r, "event", None) for r in records
        ]

    @pytest.mark.unit
    def test_single_model_failing_twice_raises(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RuntimeError, match="fit_0 failed"):
            self._predict(
                tmp_path,
                minimal_jobs_dict,
                shared_db,
                lambda i, a: "fail",
                [0],
            )


# ---------------------------------------------------------------------------
# generate_candidates / high_accuracy_evaluate
# ---------------------------------------------------------------------------


def _generator_only(fake_generator):
    """resolve() side effect: *fake_generator* for the structure generator,
    the real registry for everything else (e.g. the evaluator's size cap)."""
    from alomancy.registry import resolve as real_resolve

    def side_effect(category, name):
        if category == "structure_generator":
            return fake_generator
        return real_resolve(category, name)

    return side_effect


@pytest.mark.unit
class TestGenerateCandidates:
    @pytest.mark.unit
    def test_warns_when_fewer_than_twice_per_loop_candidates(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(
            tmp_path, minimal_jobs_dict, shared_db, num_of_structures_per_loop=2
        )
        fake_generator = MagicMock()
        fake_generator.generate.return_value = [
            Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]], cell=[5] * 3, pbc=True)
            for _ in range(3)
        ]
        records = []
        handler = logging.Handler()
        handler.emit = records.append  # type: ignore[method-assign]
        module_logger = logging.getLogger("alomancy.core.active_learning_workflow")
        module_logger.addHandler(handler)
        try:
            with patch(
                f"{_MODULE}.resolve", side_effect=_generator_only(fake_generator)
            ):
                kept = wf.generate_candidates(_ctx(0, train=[_atoms()]), _model(0))
        finally:
            module_logger.removeHandler(handler)

        assert len(kept) == 3
        events = [getattr(r, "event", None) for r in records]
        assert "few_candidates_generated" in events
        record = records[events.index("few_candidates_generated")]
        assert record.data == {"n": 3, "per_loop": 2}

    @pytest.mark.unit
    def test_runs_generator_with_model_and_filters_short_bonds(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)
        collapsed = Atoms(
            "H2", positions=[[0, 0, 0], [0.1, 0, 0]], cell=[5] * 3, pbc=True
        )
        fake_generator = MagicMock()
        fake_generator.generate.return_value = [_atoms(), collapsed]

        with patch(f"{_MODULE}.resolve", side_effect=_generator_only(fake_generator)):
            result = wf.generate_candidates(_ctx(0, train=[_atoms()]), _model(1))

        spec = fake_generator.generate.call_args.args[1]
        # The generator builds the trained model's calculator through the
        # trainer that trained it (training.trainer), not one of its own.
        assert spec == CalculatorSpec(
            trainer=wf.training_config.get("trainer", "mace"),
            trainer_config=wf.training_config,
            model_path="model_1.pt",
        )
        assert len(result) == 1


@pytest.mark.unit
class TestHighAccuracyEvaluate:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("force_ceiling", "relax"), [("default", True), (5.0, True), (None, False)]
    )
    def test_force_ceiling_decides_relaxation(
        self,
        tmp_path,
        minimal_jobs_dict,
        monkeypatch,
        shared_db,
        force_ceiling,
        relax,
    ):
        monkeypatch.chdir(tmp_path)
        if force_ceiling != "default":
            minimal_jobs_dict["high_accuracy_evaluation"]["force_ceiling"] = (
                force_ceiling
            )
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)
        stale = _atoms()
        stale.info["needs_relaxation"] = not relax  # inherited flag is overwritten
        seen = {}

        def fake_evaluate(structures, config, **kwargs):
            seen["structures"] = structures
            seen["config"] = config
            return []

        with patch(f"{_MODULE}._evaluator_orchestrate", side_effect=fake_evaluate):
            wf.high_accuracy_evaluate(_ctx(0), [stale])

        assert seen["structures"][0].info["needs_relaxation"] is relax
        assert seen["structures"][0].info["job_id"] == 0
        assert ("fmax" in seen["config"]) is relax

    @pytest.mark.unit
    def test_done_step_reloads_saved_results_without_dft(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        """high_accuracy_eval.done is honoured through @phase: the saved
        results are reloaded and relabelled, no DFT is submitted."""
        monkeypatch.chdir(tmp_path)
        loop_dir = Path("results/al_loop_2")
        loop_dir.mkdir(parents=True)
        saved = [_atoms(config_type="anything"), _atoms(config_type="anything")]
        for atoms in saved:  # the evaluator saves structures with DFT results
            atoms.calc = SinglePointCalculator(
                atoms, energy=-1.0, forces=np.zeros((len(atoms), 3))
            )
        write(str(loop_dir / "high_accuracy_eval_results.xyz"), saved)
        (loop_dir / "high_accuracy_eval.done").write_text("done\n")
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)

        with patch(f"{_MODULE}._evaluator_orchestrate") as orchestrate:
            result = wf.high_accuracy_evaluate(_ctx(2), [_atoms()])

        orchestrate.assert_not_called()
        assert len(result) == 2
        assert {a.info["config_type"] for a in result} == {"high_sd"}
        assert {a.info["al_loop"] for a in result} == {2}

    @pytest.mark.unit
    def test_second_call_in_same_loop_raises(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)

        with patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]):
            wf.high_accuracy_evaluate(_ctx(0), [_atoms()])
            with pytest.raises(RuntimeError, match="high_accuracy_eval"):
                wf.high_accuracy_evaluate(_ctx(0), [_atoms()])

        assert Path("results/al_loop_0/high_accuracy_eval.done").exists()

    @pytest.mark.unit
    def test_labels_with_workflow_config_type_and_loop(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)
        labelled = _atoms(config_type="whatever")

        with patch(f"{_MODULE}._evaluator_orchestrate", return_value=[labelled]):
            (result,) = wf.high_accuracy_evaluate(_ctx(3), [_atoms()])

        assert result.info["config_type"] == "high_sd"
        assert result.info["al_loop"] == 3


# ---------------------------------------------------------------------------
# _initialize_training_set
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestInitializeTrainingSet:
    @pytest.mark.unit
    def test_db_path_calls_initialiser_and_evaluator(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)

        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        fake_initialiser = MagicMock()
        fake_initialiser.last_stage.return_value = 1
        fake_initialiser.compute_needs.return_value = {
            "isolated_atoms": ["H"],
            "dimer_override": {},
            "trimer_override": {},
            "amorphous_override": 0,
            "mp_structures": False,
        }
        # Two structures of the target type: with one, the projected test
        # set would be empty and initialisation raises before DFT.
        fake_initialiser.generate.return_value = [
            _atoms(config_type="IsolatedAtom"),
            _atoms(config_type="IsolatedAtom"),
        ]

        evaluated = _atoms(config_type="IsolatedAtom")

        with (
            patch(f"{_MODULE}.resolve", return_value=fake_initialiser),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[evaluated]),
            patch(
                f"{_MODULE}.clean_structures",
                side_effect=lambda structs, *a, **kw: structs,
            ),
        ):
            train_xyzs, test_xyzs = wf._initialize_training_set("initialization")

        fake_initialiser.generate.assert_called_once()
        assert len(train_xyzs) + len(test_xyzs) >= 1


# ---------------------------------------------------------------------------
# general.start_from -- warm/cold start modes (docs/how-to/start_from_existing_data.md)
# ---------------------------------------------------------------------------


def _labelled(i: int, config_type: str | None = "init_amorphous") -> Atoms:
    """A distinct 2-atom structure with ALomancy's canonical DFT labels."""
    a = Atoms(
        "H2", positions=[[0, 0, 0], [0.7 + 0.05 * i, 0, 0]], cell=[6] * 3, pbc=True
    )
    a.info["REF_energy"] = -1.0 - 0.01 * i
    a.arrays["REF_forces"] = np.zeros((2, 3))
    if config_type is not None:
        a.info["config_type"] = config_type
    return a


@pytest.mark.unit
def test_selection_reuses_the_curation_tolerance(
    tmp_path, workflow_jobs_dict, monkeypatch, shared_db
):
    """The pre-DFT check uses the tolerance the last curation pass chose,
    without probing again, and skips a candidate that copies a training
    structure."""
    from alomancy.core import active_learning_workflow as module

    monkeypatch.chdir(tmp_path)
    workflow_jobs_dict["general"]["dataset_kwargs"]["target_config_types"] = [
        "init_amorphous"
    ]
    workflow_jobs_dict["general"]["redundancy_kwargs"] = {"tolerance": 0.05}
    wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
    shared_db.add_structures(
        [_labelled(i * 10) for i in range(4)], split="train", skip_duplicates=False
    )
    wf._curate_dataset()

    probes: list[int] = []
    real = module.redundancy_tolerance
    monkeypatch.setattr(
        module,
        "redundancy_tolerance",
        lambda *a, **kw: probes.append(1) or real(*a, **kw),
    )
    copy, new = _labelled(0), _labelled(5)
    select = wf.non_redundant_selector([copy, new])

    assert select is not None
    assert select([0, 1], 1) == [1]
    assert probes == []

    # Too few non-redundant candidates: the skipped copy at the end of the
    # ranking still counts as replaced.
    import logging

    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append
    module.logger.addHandler(handler)
    try:
        assert select([1, 0], 2) == [1]
    finally:
        module.logger.removeHandler(handler)
    (replaced,) = [
        r
        for r in records
        if getattr(r, "event", None) == "selection_redundant_replaced"
    ]
    assert replaced.data["n"] == 1


def _no_needs_initialiser() -> MagicMock:
    initialiser = MagicMock()
    initialiser.last_stage.return_value = 1
    initialiser.compute_needs.return_value = {
        "isolated_atoms": [],
        "dimer_override": {},
        "trimer_override": {},
        "amorphous_override": 0,
        "mp_structures": False,
    }
    return initialiser


@pytest.mark.unit
class TestParseStartFrom:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("start_from", "mode"),
        [
            (None, "cold"),
            ({}, "cold"),
            ({"train_xyz": "a.xyz", "test_xyz": "b.xyz"}, "split_files"),
            ({"xyz": "a.xyz"}, "single_xyz"),
            ({"xyz": ["a.xyz", "b.xyz"]}, "single_xyz"),
            ({"database": "old/global_database"}, "database"),
            ({"database": ["a/global_database", "b/global_database"]}, "database"),
            ({"xyz": "a.xyz", "database": "db"}, "combined"),
            (
                {"train_xyz": "a.xyz", "test_xyz": "b.xyz", "xyz": ["c.xyz"]},
                "combined",
            ),
        ],
    )
    def test_mode_detected_from_keys(self, start_from, mode):
        from alomancy.core.active_learning_workflow import _parse_start_from

        assert _parse_start_from(start_from)[0] == mode

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("start_from", "match"),
        [
            ({"train_xyz": "a.xyz"}, "must be given together"),
            ({"database": []}, "database must be a path or a list"),
            ({"train_xyz": ["a.xyz"], "test_xyz": [3]}, "test_xyz must be a path"),
            ({"xyz": ["a.xyz", ""]}, "xyz must be a path"),
            ({"databse": "db"}, "Unknown general.start_from"),
            ({"database": "db", "metadata_map": {"energy": "e"}}, "only applies"),
            ({"xyz": []}, "path or a list"),
        ],
    )
    def test_invalid_start_from_raises(self, start_from, match):
        from alomancy.core.active_learning_workflow import _parse_start_from

        with pytest.raises(ValueError, match=match):
            _parse_start_from(start_from)

    @pytest.mark.unit
    def test_every_source_is_normalised_to_a_list(self):
        from alomancy.core.active_learning_workflow import _parse_start_from

        _mode, parsed = _parse_start_from(
            {
                "database": "db",
                "train_xyz": "a.xyz",
                "test_xyz": ["b.xyz", "c.xyz"],
                "xyz": Path("d.xyz"),
            }
        )

        assert parsed["database"] == ["db"]
        assert parsed["train_xyz"] == ["a.xyz"]
        assert parsed["test_xyz"] == ["b.xyz", "c.xyz"]
        assert parsed["xyz"] == ["d.xyz"]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("section", "key", "replacement"),
        [
            ("general", "initial_train_file_path", "start_from.train_xyz"),
            ("general", "initial_test_file_path", "start_from.test_xyz"),
            ("general", "skip_initialization", "start_from"),
            ("initialization", "extra_datasets", "start_from.xyz"),
            ("initialization", "reset_extra_splits", "nothing"),
            ("general", "high_force_threshold", "force_ceiling.*train_filter"),
        ],
    )
    def test_removed_keys_raise_with_replacement(
        self, tmp_path, workflow_jobs_dict, shared_db, section, key, replacement
    ):
        workflow_jobs_dict.setdefault(section, {})[key] = "x"
        with pytest.raises(ValueError, match=rf"{key} -> .*{replacement}"):
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)


def _starting_a_run_examples() -> list[dict]:
    import re

    import yaml

    page = Path(__file__).parents[2] / "docs" / "how-to" / "start_from_existing_data.md"
    blocks = re.findall(r"```yaml\n(.*?)```", page.read_text(), flags=re.S)
    return [yaml.safe_load(block) for block in blocks]


@pytest.mark.unit
def test_docs_start_examples_build_workflows(tmp_path, minimal_jobs_dict, shared_db):
    """Every YAML example in docs/how-to/start_from_existing_data.md is a valid config, and
    together they cover every start mode."""
    from alomancy.core.committee_uncertainty_workflow import build_workflow

    examples = _starting_a_run_examples()
    assert examples
    modes = set()
    for example in examples:
        jobs_dict = {**minimal_jobs_dict, "general": example["general"]}
        jobs_dict["general"]["log_file"] = str(tmp_path / "docs.log")
        wf = build_workflow(jobs_dict=jobs_dict)
        wf.db = shared_db
        modes.add(wf.start_mode)
    assert modes == {"split_files", "single_xyz", "database", "combined", "cold"}


@pytest.mark.unit
class TestStartModes:
    def _init(self, wf, initialiser=None, evaluated=None):
        initialiser = initialiser or _no_needs_initialiser()
        with (
            patch(f"{_MODULE}.resolve", return_value=initialiser),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=evaluated or []),
            patch(
                f"{_MODULE}.clean_structures",
                side_effect=lambda structs, *a, **kw: structs,
            ),
        ):
            return wf._initialize_training_set("initialization")

    @staticmethod
    def _targets(jobs_dict, *types):
        jobs_dict["general"]["dataset_kwargs"]["target_config_types"] = list(types)

    @pytest.mark.unit
    def test_split_files_keep_their_split(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("train.xyz", [_labelled(i) for i in range(3)], format="extxyz")
        write("test.xyz", [_labelled(i) for i in range(3, 5)], format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path,
            workflow_jobs_dict,
            shared_db,
            start_from={"train_xyz": "train.xyz", "test_xyz": "test.xyz"},
        )

        train, test = self._init(wf)

        assert (len(train), len(test)) == (3, 2)
        splits = sorted(a.info["split"] for a in shared_db.get_all_as_atoms())
        assert splits == ["test"] * 2 + ["train"] * 3
        assert Path("results/initialization/train_set.xyz").exists()

    @pytest.mark.unit
    def test_foreign_split_files_get_normalized_labels(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        foreign = []
        for i in range(2):
            a = _labelled(i, config_type=None)
            a.info["dft_energy"] = a.info.pop("REF_energy")
            a.arrays["dft_forces"] = a.arrays.pop("REF_forces")
            a.info["label"] = "bulk"
            foreign.append(a)
        write("train.xyz", foreign[:1], format="extxyz")
        write("test.xyz", foreign[1:], format="extxyz")
        wf = _make_workflow(
            tmp_path,
            workflow_jobs_dict,
            shared_db,
            start_from={"train_xyz": "train.xyz", "test_xyz": "test.xyz"},
        )

        train, test = self._init(wf)

        for atoms in train + test:
            assert atoms.info["config_type"] == "bulk"
            assert atoms.info["REF_energy"] < 0
            assert atoms.arrays["REF_forces"].shape == (2, 3)

    @pytest.mark.unit
    def test_single_xyz_split_by_test_ratio_over_targets(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        structures = [_labelled(i, "init_amorphous") for i in range(10)]
        structures += [_labelled(i, "init_dimer") for i in range(10, 13)]
        write("data.xyz", structures, format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        workflow_jobs_dict["general"]["dataset_kwargs"]["test_ratio"] = 0.2
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "data.xyz"}
        )

        train, test = self._init(wf)

        assert len(train) + len(test) == 13
        assert test and all(a.info["config_type"] == "init_amorphous" for a in test)

    @pytest.mark.unit
    def test_single_xyz_of_external_structures_raises(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("data.xyz", [_labelled(i, None) for i in range(5)], format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "data.xyz"}
        )

        with pytest.raises(ValueError, match=r"'external'.*target_config_types"):
            self._init(wf)

    @pytest.mark.unit
    def test_single_xyz_external_allowed_when_targeted(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("data.xyz", [_labelled(i, None) for i in range(10)], format="extxyz")
        self._targets(workflow_jobs_dict, "external")
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "data.xyz"}
        )

        train, test = self._init(wf)

        assert test
        assert {a.info["config_type"] for a in train + test} == {"external"}

    @pytest.mark.unit
    def test_reimport_is_idempotent(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("data.xyz", [_labelled(i) for i in range(6)], format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "data.xyz"}
        )

        self._init(wf)
        size = shared_db.size
        self._init(wf)

        assert shared_db.size == size == 6

    @staticmethod
    def _foreign(i: int, config_type: str = "init_amorphous") -> Atoms:
        """Like _labelled, but contains Li -- not in the fixture's elements ["H"]."""
        a = _labelled(i, config_type)
        a.symbols[1] = "Li"
        return a

    @pytest.mark.unit
    def test_xyz_import_excludes_structures_with_other_elements(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("a.xyz", [_labelled(i) for i in range(4)], format="extxyz")
        write("b.xyz", [self._foreign(i) for i in range(3)], format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path,
            workflow_jobs_dict,
            shared_db,
            start_from={"xyz": ["a.xyz", "b.xyz"]},
        )

        train, test = self._init(wf)

        # Excluded at import, so never in the DB that redundancy removal and
        # the train/test filters (_curate_dataset, run after this) work on.
        assert shared_db.size == 4
        for atoms in shared_db.get_all_as_atoms() + train + test:
            assert set(atoms.get_chemical_symbols()) == {"H"}

    @pytest.mark.unit
    def test_database_import_excludes_structures_with_other_elements(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        from alomancy.database.global_database import GlobalDatabase

        monkeypatch.chdir(tmp_path)
        old = GlobalDatabase(str(tmp_path / "old_run" / "global_database"))
        old.add_structures([_labelled(0), _labelled(1)], split="train")
        old.add_structures([self._foreign(2)], split="test")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path,
            workflow_jobs_dict,
            shared_db,
            start_from={"database": "old_run/global_database"},
        )

        self._init(wf)

        assert shared_db.size == 2
        assert all(
            set(a.get_chemical_symbols()) == {"H"} for a in shared_db.get_all_as_atoms()
        )

    @pytest.mark.unit
    def test_xyz_with_every_structure_excluded_is_not_reread(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """No structure is stored to carry the file's marker when every one
        is excluded, so only imported_sources.json stops a re-read on each
        start."""
        from alomancy.utils.import_structures import read_structures

        monkeypatch.chdir(tmp_path)
        write("foreign.xyz", [self._foreign(i) for i in range(2)], format="extxyz")
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "foreign.xyz"}
        )

        with patch(f"{_MODULE}.read_structures", wraps=read_structures) as reader:
            assert wf._import_xyz("foreign.xyz") == 0
            assert wf._import_xyz("foreign.xyz") == 0

        assert reader.call_count == 1
        assert shared_db.size == 0
        (record,) = shared_db.imported_sources.values()
        assert record["n_added"] == 0

    @pytest.mark.unit
    def test_database_copy_keeps_splits_and_leaves_source_alone(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        from alomancy.database.global_database import GlobalDatabase

        monkeypatch.chdir(tmp_path)
        old = GlobalDatabase(str(tmp_path / "old_run" / "global_database"))
        with_prediction = _labelled(0)
        with_prediction.info["model_energy_loop_0_fit_0"] = -1.0
        old.add_structures([with_prediction, _labelled(1)], split="train")
        old.add_structures([_labelled(2)], split="test")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path,
            workflow_jobs_dict,
            shared_db,
            start_from={"database": "old_run/global_database"},
        )

        train, test = self._init(wf)
        self._init(wf)  # re-import is a no-op

        assert (len(train), len(test)) == (2, 1)
        assert shared_db.size == 3
        copied = shared_db.get_all_as_atoms()
        assert sorted(a.info["source_global_db_id"] for a in copied) == [0, 1, 2]
        assert not any(k.startswith("model_") for a in copied for k in a.info)
        assert GlobalDatabase(str(tmp_path / "old_run" / "global_database")).size == 3

    @pytest.mark.unit
    def test_databases_and_xyz_files_combine(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """Every source is imported; databases first, so their isolated-atom
        energy wins over an xyz file's, and their split tags are kept."""
        from alomancy.database.global_database import GlobalDatabase

        def isolated(energy: float) -> Atoms:
            a = Atoms("H", cell=[6] * 3, pbc=True)
            a.info["REF_energy"] = energy
            a.arrays["REF_forces"] = np.zeros((1, 3))
            a.info["config_type"] = "IsolatedAtom"
            return a

        monkeypatch.chdir(tmp_path)
        first = GlobalDatabase(str(tmp_path / "run_a" / "global_database"))
        first.add_structures([_labelled(0), isolated(-0.5)], split="train")
        first.add_structures([_labelled(1)], split="test")
        second = GlobalDatabase(str(tmp_path / "run_b" / "global_database"))
        second.add_structures([_labelled(2)], split="train")
        write("one.xyz", [_labelled(i) for i in range(3, 8)], format="extxyz")
        write(
            "two.xyz",
            [*(_labelled(i) for i in range(8, 13)), isolated(-0.6)],
            format="extxyz",
        )
        self._targets(workflow_jobs_dict, "init_amorphous")
        workflow_jobs_dict["general"]["dataset_kwargs"]["test_ratio"] = 0.2
        wf = _make_workflow(
            tmp_path,
            workflow_jobs_dict,
            shared_db,
            start_from={
                "database": ["run_a/global_database", "run_b/global_database"],
                "xyz": ["one.xyz", "two.xyz"],
            },
        )
        assert wf.start_mode == "combined"

        train, test = self._init(wf)
        self._init(wf)  # a restart imports nothing again

        # 3 + 1 from the databases, 10 from the files; the files' H atom is
        # a duplicate of the first database's.
        assert shared_db.size == 14
        assert len(train) + len(test) == 14
        assert shared_db.get_isolated_atom_energies() == {"H": -0.5}
        from_databases = sorted(
            a.info["split"]
            for a in shared_db.get_all_as_atoms()
            if "source_database" in a.info
            and a.info.get("config_type") == "init_amorphous"
        )
        assert from_databases == ["test", "train", "train"]
        from_files = [a for a in test if "source_dataset_sha256" in a.info]
        assert len(from_files) == 2

    @pytest.mark.unit
    def test_warm_start_generates_only_missing_targets(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("data.xyz", [_labelled(i) for i in range(6)], format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "data.xyz"}
        )
        initialiser = _no_needs_initialiser()
        initialiser.compute_needs.return_value = {
            **initialiser.compute_needs.return_value,
            "isolated_atoms": ["H"],
        }
        isolated = _atoms(config_type="IsolatedAtom")
        initialiser.generate.return_value = [isolated]

        train, test = self._init(wf, initialiser=initialiser, evaluated=[isolated])

        initialiser.compute_needs.assert_called_once()
        initialiser.generate.assert_called_once()
        assert shared_db.size == 7
        assert len(train) + len(test) == 7

    @pytest.mark.unit
    def test_warm_start_with_nothing_missing_skips_generation(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("data.xyz", [_labelled(i) for i in range(6)], format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "data.xyz"}
        )
        initialiser = _no_needs_initialiser()

        self._init(wf, initialiser=initialiser)

        initialiser.generate.assert_not_called()

    @pytest.mark.unit
    def test_no_initialization_section_uses_imported_data_only(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        write("data.xyz", [_labelled(i) for i in range(6)], format="extxyz")
        self._targets(workflow_jobs_dict, "init_amorphous")
        del workflow_jobs_dict["initialization"]
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, start_from={"xyz": "data.xyz"}
        )
        initialiser = _no_needs_initialiser()

        train, test = self._init(wf, initialiser=initialiser)

        initialiser.compute_needs.assert_not_called()
        initialiser.generate.assert_not_called()
        assert len(train) + len(test) == 6

    @pytest.mark.unit
    def test_cold_start_without_initialization_section_raises(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        del workflow_jobs_dict["initialization"]

        with pytest.raises(ValueError, match="cold start needs an 'initialization'"):
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)


# ---------------------------------------------------------------------------
# run() -- loop control flow, originally copied from the now-removed
# BaseActiveLearningWorkflow; these confirm the copy wires correctly to
# this skeleton's own internal method names.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestQualityFilterAndForceCeilingConfig:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("force_ceiling", "expected_fmax"),
        [("default", 100.0), (5.0, 5.0), (None, None)],
    )
    def test_force_ceiling_sets_dft_relaxation_target(
        self,
        tmp_path,
        workflow_jobs_dict,
        monkeypatch,
        shared_db,
        force_ceiling,
        expected_fmax,
    ):
        monkeypatch.chdir(tmp_path)
        if force_ceiling != "default":
            workflow_jobs_dict["high_accuracy_evaluation"]["force_ceiling"] = (
                force_ceiling
            )
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db, num_of_al_loops=1)
        configs = []

        def fake_evaluate(structures, config, **kwargs):
            configs.append(config)
            return []

        with (
            patch.object(wf, "_initialize_training_set", return_value=([], [])),
            patch.object(wf, "train_models", return_value=[]),
            patch.object(wf, "select_uncertain", return_value=[_atoms()]),
            patch(f"{_MODULE}._evaluator_orchestrate", side_effect=fake_evaluate),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        assert configs[0].get("fmax") == expected_fmax

    @pytest.mark.unit
    @pytest.mark.parametrize("bad", [0, -1.0, float("nan"), "100", True])
    def test_invalid_force_ceiling_raises(
        self, tmp_path, workflow_jobs_dict, shared_db, bad
    ):
        workflow_jobs_dict["high_accuracy_evaluation"]["force_ceiling"] = bad
        with pytest.raises(ValueError, match="force_ceiling"):
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

    @pytest.mark.unit
    @pytest.mark.parametrize("name", ["train_filter", "test_filter"])
    def test_invalid_split_filter_raises(
        self, tmp_path, workflow_jobs_dict, shared_db, name
    ):
        workflow_jobs_dict["general"][name] = {"max_force": -1}
        with pytest.raises(ValueError, match=f"general.{name}.max_force"):
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

    @pytest.mark.unit
    def test_filters_resolved_with_defaults_and_not_unknown_keys(
        self, tmp_path, workflow_jobs_dict, shared_db
    ):
        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append  # type: ignore[method-assign]
        module_logger = logging.getLogger("alomancy.core.active_learning_workflow")
        module_logger.addHandler(handler)
        try:
            wf = _make_workflow(
                tmp_path,
                workflow_jobs_dict,
                shared_db,
                test_filter={"formation_energy_per_atom": [None, 1.0]},
            )
        finally:
            module_logger.removeHandler(handler)

        assert wf.train_filter == {
            "max_force": 100.0,
            "formation_energy_per_atom": None,
            "exempt_config_types": [],
            "exclude_config_types": [],
        }
        assert wf.test_filter == {
            "max_force": None,
            "formation_energy_per_atom": [None, 1.0],
            "exempt_config_types": [],
            "exclude_config_types": [],
        }
        assert not any("unrecognised" in r.getMessage() for r in records)


@pytest.mark.unit
class TestRun:
    def _wf_with_mocks(self, tmp_path, workflow_jobs_dict, shared_db, **overrides):
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db, **overrides)
        return wf

    @pytest.mark.unit
    def test_loop_count(self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db):
        monkeypatch.chdir(tmp_path)
        wf = self._wf_with_mocks(tmp_path, workflow_jobs_dict, shared_db)
        train_calls = []

        with (
            patch.object(wf, "_initialize_training_set", return_value=([], [])),
            patch.object(
                wf,
                "train_models",
                side_effect=lambda *a, **kw: train_calls.append(1) or [],
            ),
            patch.object(wf, "select_uncertain", return_value=[]),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        assert len(train_calls) == 3  # num_of_al_loops=2, plus the final training

    @pytest.mark.unit
    def test_start_loop_respected(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = self._wf_with_mocks(
            tmp_path, workflow_jobs_dict, shared_db, num_of_al_loops=4, start_loop=2
        )
        train_calls = []

        with (
            patch.object(wf, "_initialize_training_set", return_value=([], [])),
            patch.object(
                wf,
                "train_models",
                side_effect=lambda *a, **kw: train_calls.append(1) or [],
            ),
            patch.object(wf, "select_uncertain", return_value=[]),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        assert len(train_calls) == 3  # loops 2 and 3, plus the final training

    @pytest.mark.unit
    def test_base_names_correct_for_loops(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = self._wf_with_mocks(tmp_path, workflow_jobs_dict, shared_db)
        train_calls = []

        def track_train(ctx, *args, **kwargs):
            train_calls.append(ctx.base_name)
            return []

        with (
            patch.object(wf, "_initialize_training_set", return_value=([], [])),
            patch.object(wf, "train_models", side_effect=track_train),
            patch.object(wf, "select_uncertain", return_value=[]),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        assert train_calls == ["al_loop_0", "al_loop_1", "al_loop_2"]

    @pytest.mark.unit
    def test_train_only_stops_before_generation(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        workflow_jobs_dict["general"]["train_only"] = True
        wf = self._wf_with_mocks(tmp_path, workflow_jobs_dict, shared_db)
        generate_calls = []

        with (
            patch.object(wf, "_initialize_training_set", return_value=([], [])),
            patch.object(wf, "train_models", return_value=[]),
            patch.object(
                wf,
                "select_uncertain",
                side_effect=lambda *a, **kw: generate_calls.append(1) or [],
            ),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        assert generate_calls == []

    @pytest.mark.unit
    def test_resumes_from_last_complete_loop(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        Path("results/al_loop_0").mkdir(parents=True)
        (Path("results/al_loop_0") / "loop.done").write_text("done\n")

        wf = self._wf_with_mocks(
            tmp_path, workflow_jobs_dict, shared_db, num_of_al_loops=3
        )
        init_calls = []
        train_calls = []

        with (
            patch.object(
                wf,
                "_initialize_training_set",
                side_effect=lambda *a, **kw: init_calls.append(1) or ([], []),
            ),
            patch.object(
                wf,
                "train_models",
                side_effect=lambda *a, **kw: train_calls.append(1) or [],
            ),
            patch.object(wf, "select_uncertain", return_value=[]),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        # Resumed past loop 0 -- initialize_training_set is skipped entirely,
        # and only loops 1, 2 run, then the final training (al_loop_3).
        assert init_calls == []
        assert len(train_calls) == 3

    @pytest.mark.unit
    def test_run_ends_on_training_the_last_loops_structures(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """The last AL loop's DFT structures reach a model: after loop
        num_of_al_loops - 1, one more training (al_loop_<n>, final) runs
        and nothing is generated or marked done."""
        monkeypatch.chdir(tmp_path)
        wf = self._wf_with_mocks(tmp_path, workflow_jobs_dict, shared_db)
        contexts = []
        generated = []
        with (
            patch.object(wf, "_initialize_training_set", return_value=([], [])),
            patch.object(
                wf,
                "train_models",
                side_effect=lambda ctx, *a, **kw: contexts.append(ctx) or [],
            ),
            patch.object(
                wf,
                "select_uncertain",
                side_effect=lambda ctx, *a, **kw: generated.append(ctx.loop) or [],
            ),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        assert [c.final for c in contexts] == [False, False, True]
        assert contexts[-1].base_name == "al_loop_2"
        assert generated == [0, 1]
        assert not Path("results/al_loop_2/loop.done").exists()

    @pytest.mark.unit
    def test_more_loops_after_a_finished_run_carry_on_from_the_final_loop(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """Raising num_of_al_loops after a finished run: the loop that held
        the final training now generates and runs DFT (its trained models
        are reused through train_mlip.done), then a new final training."""
        monkeypatch.chdir(tmp_path)
        for loop in (0, 1):
            Path(f"results/al_loop_{loop}").mkdir(parents=True)
            Path(f"results/al_loop_{loop}/loop.done").write_text("done\n")
        wf = self._wf_with_mocks(
            tmp_path, workflow_jobs_dict, shared_db, num_of_al_loops=3
        )
        contexts = []
        generated = []
        with (
            patch.object(
                wf,
                "train_models",
                side_effect=lambda ctx, *a, **kw: contexts.append(ctx) or [],
            ),
            patch.object(
                wf,
                "select_uncertain",
                side_effect=lambda ctx, *a, **kw: generated.append(ctx.loop) or [],
            ),
            patch(f"{_MODULE}._evaluator_orchestrate", return_value=[]),
            patch(f"{_MODULE}.write"),
        ):
            wf.run()

        assert [(c.loop, c.final) for c in contexts] == [(2, False), (3, True)]
        assert generated == [2]


# ---------------------------------------------------------------------------
# _is_user_specified / _resolve_effective_phase_dict / display_workflow_summary
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestIsUserSpecified:
    @pytest.mark.unit
    def test_absent_key_is_not_user_specified(self):
        assert _is_user_specified({}, "mace_kwargs.max_num_epochs") is False

    @pytest.mark.unit
    def test_present_nested_key_is_user_specified(self):
        raw = {"mace_kwargs": {"max_num_epochs": 40}}
        assert _is_user_specified(raw, "mace_kwargs.max_num_epochs") is True

    @pytest.mark.unit
    def test_sibling_key_not_present_is_not_user_specified(self):
        raw = {"mace_kwargs": {"batch_size": 8}}
        assert _is_user_specified(raw, "mace_kwargs.max_num_epochs") is False

    @pytest.mark.unit
    def test_nested_key_written_by_user_is_user_specified(self):
        raw = {"qe_kwargs": {"system": {"input_dft": "pbe"}}}
        assert _is_user_specified(raw, "qe_kwargs.system.input_dft") is True

    @pytest.mark.unit
    def test_nested_sibling_default_is_not_user_specified(self):
        # get_qe_input_data merges per namelist, so ecutwfc keeps its
        # default even though the user wrote another key under "system".
        raw = {"qe_kwargs": {"system": {"input_dft": "pbe"}}}
        assert _is_user_specified(raw, "qe_kwargs.system.ecutwfc") is False

    @pytest.mark.unit
    def test_top_level_key_present(self):
        assert _is_user_specified({"trainer": "mace"}, "trainer") is True

    @pytest.mark.unit
    def test_top_level_key_absent(self):
        assert _is_user_specified({}, "trainer") is False


@pytest.mark.unit
class TestResolveEffectivePhaseDict:
    @pytest.mark.unit
    def test_initialization_merges_defaults_per_namespace(self):
        phase_dict = {
            "dimer_kwargs": {"num_of_dimers_per_combo": 3},
            "mp_kwargs": {"enabled": False},
        }
        effective = _resolve_effective_phase_dict("initialization", phase_dict)
        assert effective["dimer_kwargs"]["num_of_dimers_per_combo"] == 3
        assert effective["dimer_kwargs"]["enabled"] is True  # default, not overridden
        assert effective["mp_kwargs"]["enabled"] is False
        assert effective["mp_kwargs"]["max_num_of_atoms"] == 20  # default
        assert "stretch_compress_targets_kwargs" in effective
        assert "isolated_atom_kwargs" in effective

    @pytest.mark.unit
    def test_training_merges_mace_defaults_and_e0s_placeholder(self):
        phase_dict = {"trainer": "mace", "mace_kwargs": {"max_num_epochs": 40}}
        effective = _resolve_effective_phase_dict("training", phase_dict)
        mk = effective["mace_kwargs"]
        assert mk["max_num_epochs"] == 40
        assert mk["energy_key"] == "REF_energy"  # default
        assert mk["E0s"] == "<resolved at train time from IsolatedAtom structures>"

    @pytest.mark.unit
    def test_training_e0s_not_placeholder_when_user_sets_it(self):
        phase_dict = {"trainer": "mace", "mace_kwargs": {"E0s": {"H": -1.0}}}
        effective = _resolve_effective_phase_dict("training", phase_dict)
        assert effective["mace_kwargs"]["E0s"] == {"H": -1.0}

    @pytest.mark.unit
    def test_structure_generation_merges_md_defaults(self):
        phase_dict = {"generator": "md", "md_kwargs": {"steps": 500}}
        effective = _resolve_effective_phase_dict("structure_generation", phase_dict)
        assert effective["md_kwargs"]["steps"] == 500
        assert effective["md_kwargs"]["temperature"] == 300  # default

    @pytest.mark.unit
    def test_general_defaults_num_of_structures_per_loop(self):
        effective = _resolve_effective_phase_dict("general", {})
        assert effective["num_of_structures_per_loop"] == 50

    @pytest.mark.unit
    def test_structure_generation_ezga_defaults(self):
        phase_dict = {"generator": "ezga", "ezga_kwargs": {"max_generations": 10}}
        effective = _resolve_effective_phase_dict("structure_generation", phase_dict)
        ek = effective["ezga_kwargs"]
        assert ek["max_generations"] == 10
        assert ek["variation"]["crossover_probability"] == 0.0  # default

    @pytest.mark.unit
    def test_high_accuracy_evaluation_merges_qe_defaults(self):
        phase_dict = {
            "evaluator": "qe",
            "qe_kwargs": {"system": {"input_dft": "pbesol"}},
        }
        effective = _resolve_effective_phase_dict(
            "high_accuracy_evaluation", phase_dict
        )
        system = effective["qe_kwargs"]["system"]
        assert system["input_dft"] == "pbesol"
        assert system["ecutwfc"] == 40.0  # per-namelist merge keeps defaults
        assert effective["qe_kwargs"]["control"]["calculation"] == "scf"  # default

    @pytest.mark.unit
    def test_high_accuracy_evaluation_merges_vasp_defaults(self):
        phase_dict = {"evaluator": "vasp", "vasp_kwargs": {"encut": 600}}
        effective = _resolve_effective_phase_dict(
            "high_accuracy_evaluation", phase_dict
        )
        vk = effective["vasp_kwargs"]
        assert vk["encut"] == 600
        assert vk["pp"] == "PBE"  # default

    @pytest.mark.unit
    def test_does_not_mutate_input_phase_dict(self):
        phase_dict = {"generator": "md", "md_kwargs": {"steps": 500}}
        _resolve_effective_phase_dict("structure_generation", phase_dict)
        assert phase_dict == {"generator": "md", "md_kwargs": {"steps": 500}}

    @pytest.mark.unit
    def test_general_merges_dataset_and_workflow_kwargs_defaults(self):
        phase_dict = {
            "al_workflow": "committee_uncertainty",
            "elements": ["H"],
            "dataset_kwargs": {"test_ratio": 0.2},
        }
        effective = _resolve_effective_phase_dict("general", phase_dict)
        assert effective["dataset_kwargs"]["test_ratio"] == 0.2
        assert effective["dataset_kwargs"]["valid_fraction"] == 0.05  # default
        assert (
            effective["committee_uncertainty_kwargs"]["num_of_models_in_committee"] == 3
        )
        assert effective["elements"] == ["H"]  # untouched sibling

    @pytest.mark.unit
    def test_general_defaults_al_workflow_to_committee_uncertainty(self):
        phase_dict = {"elements": ["H"]}
        effective = _resolve_effective_phase_dict("general", phase_dict)
        assert "committee_uncertainty_kwargs" in effective
        assert (
            effective["committee_uncertainty_kwargs"]["num_of_models_in_committee"] == 3
        )

    @pytest.mark.unit
    def test_general_random_selection_has_no_workflow_block(self):
        effective = _resolve_effective_phase_dict(
            "general", {"al_workflow": "random_selection"}
        )
        assert "committee_uncertainty_kwargs" not in effective
        assert "dataset_kwargs" in effective


@pytest.mark.unit
class TestDisplayWorkflowSummary:
    def _capture(self, fn):
        # setup_logging sets propagate=False on the "alomancy" logger, so
        # records are captured by attaching a handler directly to it,
        # rather than via pytest's caplog (see CLAUDE.md's logging note).
        import logging

        al_logger = logging.getLogger("alomancy")
        records: list[str] = []

        class _Collector(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record.getMessage())

        handler = _Collector()
        al_logger.addHandler(handler)
        try:
            fn()
        finally:
            al_logger.removeHandler(handler)
        return "\n".join(records)

    @pytest.mark.unit
    def test_marks_user_specified_values_and_shows_defaults(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        workflow_jobs_dict["structure_generation"]["md_kwargs"] = {"steps": 500}
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        summary = self._capture(wf.display_workflow_summary)

        assert "md_kwargs.steps: 500  [user-specified]" in summary
        # temperature wasn't set by the user -- shown, but unmarked.
        assert "md_kwargs.temperature: 300\n" in summary + "\n"
        assert "md_kwargs.temperature: 300  [user-specified]" not in summary

    @pytest.mark.unit
    def test_hpc_table_shows_the_executable(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """`alomancy list-hpc` leaves the executable out; the run's own
        startup table is where it is shown."""
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        summary = self._capture(wf.display_workflow_summary)

        assert "--- HPC Profiles ---" in summary
        assert "executable" in summary.split("--- HPC Profiles ---")[1]

    @pytest.mark.unit
    def test_max_time_never_marked(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        workflow_jobs_dict["training"]["max_time"] = "12:00:00"
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        summary = self._capture(wf.display_workflow_summary)

        assert "max_time: 12:00:00\n" in summary + "\n"
        assert "max_time: 12:00:00  [user-specified]" not in summary

    @pytest.mark.unit
    def test_empty_but_present_initialization_still_shown(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        """An empty initialization section ("initialization: {}") is a
        valid, meaningful config now -- every one of its settings defaults
        to enabled -- so it must still show its resolved defaults, not be
        silently skipped the way a genuinely absent section is."""
        monkeypatch.chdir(tmp_path)
        workflow_jobs_dict["initialization"] = {}
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        summary = self._capture(wf.display_workflow_summary)

        assert "--- Initialisation (initialization) ---" in summary
        assert "dimer_kwargs.enabled: True" in summary

    @pytest.mark.unit
    def test_general_block_shown_first_with_defaults_and_markers(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

        summary = self._capture(wf.display_workflow_summary)

        general_pos = summary.index("--- General ---")
        first_phase_pos = summary.index("--- Initialisation")
        assert general_pos < first_phase_pos
        # test_ratio was set by workflow_jobs_dict's fixture -- user-specified.
        assert "dataset_kwargs.test_ratio: 0.1  [user-specified]" in summary
        # num_of_models_in_committee was also set by the fixture.
        assert "committee_uncertainty_kwargs.num_of_models_in_committee:" in summary
        # grouped_splits wasn't set by the user -- shown, but unmarked.
        assert "dataset_kwargs.grouped_splits: False\n" in summary + "\n"
        assert "dataset_kwargs.grouped_splits: False  [user-specified]" not in summary
        assert "elements: ['H']  [user-specified]" in summary


@pytest.mark.unit
class TestFlattenSettingsDepth:
    @pytest.mark.unit
    def test_flattens_three_levels_deep(self):
        d = {"a": {"b": {"c": 1}}}
        assert _flatten_settings(d) == [("a.b.c", 1)]


# ---------------------------------------------------------------------------
# phase decorator, abstract parent, train_models edge cases
# ---------------------------------------------------------------------------


class _Probe(CommitteeUncertaintyWorkflow):
    """A child with one extra phase, to exercise the decorator directly."""

    ran: list

    @phase("probe", load=lambda self, ctx, value: f"loaded {value}")
    def probe(self, ctx, value):
        self.ran.append(value)
        return f"ran {value}"


@pytest.mark.unit
class TestPhaseDecorator:
    def _probe(self, tmp_path, workflow_jobs_dict, shared_db):
        workflow_jobs_dict.setdefault("general", {})
        wf = _Probe(jobs_dict=workflow_jobs_dict)
        wf.db = shared_db
        wf.ran = []
        return wf

    @pytest.mark.unit
    def test_runs_then_marks_done(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = self._probe(tmp_path, workflow_jobs_dict, shared_db)

        assert wf.probe(_ctx(0), 1) == "ran 1"
        assert wf.ran == [1]
        assert Path("results/al_loop_0/probe.done").exists()

    @pytest.mark.unit
    def test_done_phase_uses_loader(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        Path("results/al_loop_0").mkdir(parents=True)
        Path("results/al_loop_0/probe.done").write_text("done\n")
        wf = self._probe(tmp_path, workflow_jobs_dict, shared_db)

        assert wf.probe(_ctx(0), 2) == "loaded 2"
        assert wf.ran == []

    @pytest.mark.unit
    def test_second_call_in_same_loop_raises(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = self._probe(tmp_path, workflow_jobs_dict, shared_db)
        wf.probe(_ctx(0), 1)

        with pytest.raises(RuntimeError, match="already ran in al_loop_0"):
            wf.probe(_ctx(0), 2)
        # A different loop, or an explicit phase_name, is fine.
        assert wf.probe(_ctx(1), 3) == "ran 3"
        assert wf.probe(_ctx(0), 4, phase_name="probe_again") == "ran 4"
        assert Path("results/al_loop_0/probe_again.done").exists()


@pytest.mark.unit
def test_parent_cannot_be_instantiated(workflow_jobs_dict):
    from alomancy.core.active_learning_workflow import ActiveLearningWorkflow

    with pytest.raises(TypeError, match="abstract"):
        ActiveLearningWorkflow(jobs_dict=workflow_jobs_dict)


@pytest.mark.unit
class TestTrainModelsEdgeCases:
    def _prepare(self):
        workdir = Path("results/al_loop_0")
        workdir.mkdir(parents=True)
        write(str(workdir / "train_set.xyz"), [_atoms() for _ in range(5)])
        write(str(workdir / "test_set.xyz"), [_atoms()])

    @pytest.mark.unit
    def test_single_seed_single_model(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare()
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(lambda fit_idx, attempt: "ok")

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit) as submit_n,
            patch(f"{_MODULE}.get_remote_info"),
        ):
            (model,) = wf.train_models(_ctx(0), [42])

        job_configs = submit_n.call_args.args[1]
        assert calls == [[0]]
        assert job_configs[0]["function_kwargs"]["seed"] == 42
        assert model.seed == 42 and model.fit_idx == 0
        recorded = Path("results/al_loop_0/training/fit_0/fit_seed.json")
        assert json.loads(recorded.read_text()) == {"seed": 42}

    @pytest.mark.unit
    def test_min_successful_one_tolerates_failures(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare()
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        trainer = _FakeTrainer()
        fake_submit, calls = trainer.submit_n(
            lambda fit_idx, attempt: "fail" if fit_idx == 0 else "ok"
        )

        with (
            patch.object(wf, "trainer", return_value=trainer),
            patch(f"{_MODULE}.submit_n", side_effect=fake_submit),
            patch(f"{_MODULE}.get_remote_info"),
        ):
            models = wf.train_models(_ctx(0), wf.seeds(2))

        assert calls == [[0, 1], [0]]
        assert [m.fit_idx for m in models] == [1]

    @pytest.mark.unit
    def test_cached_fit_with_other_seed_is_reused_with_warning(
        self, tmp_path, workflow_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        self._prepare()
        fit_dir = Path("results/al_loop_0/training/fit_0")
        fit_dir.mkdir(parents=True)
        (fit_dir / "fit_seed.json").write_text(json.dumps({"seed": 1}))
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        fake_entry = MagicMock()
        fake_entry.output_paths.return_value = [fit_dir]
        fake_entry.read_existing_result.return_value = ("cached.pt", None, {})
        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append  # type: ignore[method-assign]
        module_logger = logging.getLogger(_MODULE)
        module_logger.addHandler(handler)
        try:
            with (
                patch.object(wf, "trainer", return_value=fake_entry),
                patch(f"{_MODULE}.submit_n") as submit_n,
            ):
                (model,) = wf.train_models(_ctx(0), [803])
        finally:
            module_logger.removeHandler(handler)

        submit_n.assert_not_called()
        assert model.model_path == "cached.pt"
        assert any(
            "trained with seed 1" in r.getMessage()
            for r in records
            if r.levelno == logging.WARNING
        )


# ---------------------------------------------------------------------------
# End to end through the generic trainer path (no MACE)
# ---------------------------------------------------------------------------


class _EMTTrainer(ALomancyTrainer):
    """A backend-free trainer: fit() writes a placeholder model, the
    "model" is ASE's EMT, and a fake compiled copy is what gets deployed."""

    NAME = "emt_e2e"
    KWARGS_KEY = "emt_e2e_kwargs"

    def model_path(self, fit_dir):
        return Path(fit_dir) / f"{self.name}.model"

    def deployable_model_path(self, fit_dir):
        path = Path(fit_dir) / f"{self.name}_deployed.model"
        return path if path.exists() else None

    def get_calculator(self, model_path):
        from ase.calculators.emt import EMT

        return EMT()

    def fit(
        self,
        train_path,
        valid_path,
        test_path,
        seed,
        fit_dir,
        *,
        isolated_atom_energies,
        elements=None,
    ):
        (fit_dir / f"{self.name}_deployed.model").write_bytes(
            f"deployed {seed}".encode()
        )
        model = self.model_path(fit_dir)
        model.write_bytes(f"model {seed}".encode())
        return model


@pytest.mark.unit
def test_train_models_end_to_end_through_a_registered_trainer(
    tmp_path, workflow_jobs_dict, monkeypatch, shared_db
):
    from alomancy.registry import _REGISTRY, register

    monkeypatch.chdir(tmp_path)
    register("mlip_trainer", "emt_e2e", __name__, trainer_class="_EMTTrainer")
    try:
        workflow_jobs_dict["training"]["trainer"] = "emt_e2e"
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        cu = [
            Atoms(
                "Cu2",
                positions=[[0, 0, 0], [2.3 + 0.05 * i, 0, 0]],
                cell=[8] * 3,
                pbc=True,
            )
            for i in range(6)
        ]
        for a in cu:
            a.info.update(config_type="init_dimer", REF_energy=0.5)
            a.arrays["REF_forces"] = np.zeros((2, 3))
        shared_db.add_structures(cu[:5], split="train", skip_duplicates=False)
        shared_db.add_structures(cu[5:], split="test", skip_duplicates=False)
        workdir = Path("results/al_loop_0")
        workdir.mkdir(parents=True)
        write(workdir / "train_set.xyz", shared_db.get_train_atoms(), format="extxyz")
        write(workdir / "test_set.xyz", shared_db.get_test_atoms(), format="extxyz")

        def in_process(function, job_configs, remote_info, **kwargs):
            return [function(**jc["function_kwargs"]) for jc in job_configs]

        with (
            patch(f"{_MODULE}.submit_n", side_effect=in_process),
            patch(f"{_MODULE}.get_remote_info"),
        ):
            models = wf.train_models(_ctx(0), wf.seeds(2))
    finally:
        del _REGISTRY["mlip_trainer"]["emt_e2e"]

    assert [m.fit_idx for m in models] == [0, 1]
    fit_dir = Path("results/al_loop_0/training/fit_0")
    for name in (
        "training.model",
        "train_pred.xyz",
        "test_pred.xyz",
        "evaluation_metrics.json",
    ):
        assert (fit_dir / name).exists(), name
    assert models[0].compiled_model_path == str(fit_dir / "training_deployed.model")
    assert (
        Path("results/best_model/ALomancy_best_model.model")
        .read_bytes()
        .startswith(b"deployed")
    )
    assert shared_db.get_model_predictions(0, 0) is not None


@pytest.mark.unit
@pytest.mark.parametrize("legacy_input_files", [False, True])
def test_every_split_keeps_its_predictions_through_the_training_chain(
    tmp_path, workflow_jobs_dict, monkeypatch, shared_db, legacy_input_files
):
    """Regression: quality_filter_reasons=[] (every structure that passes
    the filters) was written as a bare "quality_filter_reasons=" in
    test_pred.xyz, which swallowed model_energy on read. No test predictions
    reached the DB and no test parity plot was drawn, while train/valid
    survived by accident. Runs the real chain: DB -> filters -> set files ->
    train_models (split files, evaluate, pred files) -> DB -> parity plot.
    legacy_input_files: set files written by an older version, still
    carrying the empty value -- evaluate must strip it itself."""
    from alomancy.analysis.mlip_plots import plot_dft_vs_model
    from alomancy.mlip.base import read_predictions
    from alomancy.registry import _REGISTRY, register
    from alomancy.utils.split_filter import apply_split_filter

    monkeypatch.chdir(tmp_path)
    register("mlip_trainer", "emt_e2e", __name__, trainer_class="_EMTTrainer")
    try:
        workflow_jobs_dict["training"]["trainer"] = "emt_e2e"
        wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
        cu = [
            Atoms(
                "Cu2",
                positions=[[0, 0, 0], [2.3 + 0.05 * i, 0, 0]],
                cell=[8] * 3,
                pbc=True,
            )
            for i in range(8)
        ]
        for a in cu:
            a.info.update(config_type="init_dimer", REF_energy=0.5)
            a.arrays["REF_forces"] = np.zeros((2, 3))
        shared_db.add_structures(cu[:6], split="train", skip_duplicates=False)
        shared_db.add_structures(cu[6:], split="test", skip_duplicates=False)
        shared_db.assign_global_db_ids()
        for split in ("train", "test"):
            apply_split_filter(shared_db, split, {"max_force": 100.0})
        train_atoms = shared_db.get_train_atoms()
        test_atoms = shared_db.get_test_atoms()
        if legacy_input_files:
            for a in train_atoms + test_atoms:
                a.info["quality_filter_reasons"] = []
        workdir = Path("results/al_loop_0")
        workdir.mkdir(parents=True)
        write(workdir / "train_set.xyz", train_atoms, format="extxyz")
        write(workdir / "test_set.xyz", test_atoms, format="extxyz")

        def in_process(function, job_configs, remote_info, **kwargs):
            return [function(**jc["function_kwargs"]) for jc in job_configs]

        with (
            patch(f"{_MODULE}.submit_n", side_effect=in_process),
            patch(f"{_MODULE}.get_remote_info"),
        ):
            wf.train_models(_ctx(0, train=train_atoms, test=test_atoms), wf.seeds(1))
    finally:
        del _REGISTRY["mlip_trainer"]["emt_e2e"]

    fit_dir = Path("results/al_loop_0/training/fit_0")
    predicted = set(read_predictions(fit_dir))
    test_ids = {a.info["global_db_id"] for a in test_atoms}
    train_ids = {a.info["global_db_id"] for a in train_atoms}
    assert test_ids <= predicted, "test structures lost their model_energy"
    assert train_ids <= predicted

    stored = shared_db.get_model_predictions(0, 0)
    assert stored is not None
    assert len(stored["test"][0]) == len(test_atoms)

    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    plot_dft_vs_model(
        "al_loop_0",
        {"name": "training", "num_of_models_in_committee": 1},
        seed=wf.seed,
        plots_dir=plots_dir,
        db=shared_db,
        loop_idx=0,
    )
    assert (plots_dir / "fit_parity_test_al_loop_0.png").exists()


@pytest.mark.unit
@pytest.mark.parametrize("key", ["trainer", "trainer_config"])
def test_md_kwargs_trainer_keys_are_rejected(
    tmp_path, workflow_jobs_dict, shared_db, key
):
    """MD used to choose its own calculator backend (default MACE), which
    loaded a SevenNet model with MACE; it now always uses training.trainer."""
    workflow_jobs_dict["structure_generation"]["md_kwargs"] = {key: "mace"}
    with pytest.raises(ValueError, match=f"md_kwargs.{key}.*training.trainer"):
        _make_workflow(tmp_path, workflow_jobs_dict, shared_db)


class _NotMaceTrainer(_EMTTrainer):
    """A non-MACE backend whose model file MACE cannot load."""

    NAME = "not_mace"
    KWARGS_KEY = "not_mace_kwargs"
    built_on: ClassVar[list] = []

    def get_calculator(self, model_path, *, device=None):
        from ase.calculators.emt import EMT

        type(self).built_on.append(str(model_path))
        return EMT()


@pytest.mark.unit
def test_md_explores_with_the_calculator_of_the_trained_mlip(
    tmp_path, workflow_jobs_dict, monkeypatch, shared_db
):
    """Regression: MD built its calculator from md_kwargs.trainer (default
    "mace") instead of training.trainer, so a SevenNet run handed its .pth
    checkpoint to MACE and every MD job failed with "'dict' object has no
    attribute 'to'". Runs the real MD generator (jobs in-process) with a
    non-MACE trainer: the dynamics must use that trainer's calculator."""
    from alomancy.registry import _REGISTRY, register

    monkeypatch.chdir(tmp_path)
    register("mlip_trainer", "not_mace", __name__, trainer_class="_NotMaceTrainer")
    _NotMaceTrainer.built_on = []
    try:
        workflow_jobs_dict["training"]["trainer"] = "not_mace"
        workflow_jobs_dict["structure_generation"].update(
            generator="md",
            md_kwargs={
                "steps": 20,
                "temperature": 300,
                "structure_selection_kwargs": {"num_of_md_starts": 2},
            },
        )
        wf = _make_workflow(
            tmp_path, workflow_jobs_dict, shared_db, num_of_structures_per_loop=2
        )
        model_file = tmp_path / "not_mace.pth"
        model_file.write_bytes(b"not a MACE model")
        model = TrainedModel(
            fit_idx=0,
            seed=803,
            model_path=str(model_file),
            compiled_model_path=None,
            metrics={},
            fit_dir=tmp_path,
        )
        train = [
            Atoms(
                "Cu2",
                positions=[[0, 0, 0], [2.4 + 0.05 * i, 0, 0]],
                cell=[8] * 3,
                pbc=True,
                info={"config_type": "init_dimer"},
            )
            for i in range(4)
        ]

        def in_process(function, job_configs, remote_info, **kwargs):
            return [function(**jc["function_kwargs"]) for jc in job_configs]

        md_module = "alomancy.structure_generation.md.md_wfl"
        with (
            patch(f"{md_module}.submit_n", side_effect=in_process),
            patch(f"{md_module}.get_remote_info"),
        ):
            candidates = wf.generate_candidates(_ctx(0, train=train), model)
    finally:
        del _REGISTRY["mlip_trainer"]["not_mace"]

    assert _NotMaceTrainer.built_on == [str(model_file)] * 2  # once per MD run
    assert len(candidates) > 0


def _dft_frame(x: float, job_id: int, force: float = 0.0, initial: bool = False):
    a = Atoms("H2", positions=[[0, 0, 0], [x, 0, 0]], cell=[8, 8, 8], pbc=True)
    a.info["job_id"] = job_id
    if initial:
        a.info["geometry_initial"] = True
    forces = np.zeros((2, 3))
    forces[0, 0], forces[1, 0] = force, -force
    a.calc = SinglePointCalculator(a, energy=-x, forces=forces)
    a.info["REF_energy"] = -x
    a.arrays["REF_forces"] = forces
    return a


@pytest.mark.unit
class TestAddToDatasetInitialFrames:
    """GO starting frames are stored with their relaxed partner's split;
    the train filter, not the add step, decides whether they are used."""

    @pytest.mark.unit
    def test_initial_frames_follow_their_final_frames_split(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)
        wf.dataset_kwargs["test_ratio"] = 0.5
        finals = [_dft_frame(0.7 + 0.05 * i, job_id=i) for i in range(10)]
        initial = [
            _dft_frame(1.5 + 0.05 * i, job_id=i, force=5.0, initial=True)
            for i in range(0, 10, 2)
        ]
        loop_dir = Path("results/al_loop_0")
        loop_dir.mkdir(parents=True)
        write(str(loop_dir / "high_accuracy_eval_initial_frames.xyz"), initial)

        wf.add_to_dataset(_ctx(0), wf._label_new_structures(_ctx(0), finals))

        stored = shared_db.get_all_as_atoms()
        assert len(stored) == 15
        split_of = {
            a.info["job_id"]: a.info["split"]
            for a in stored
            if not a.info.get("geometry_initial")
        }
        assert set(split_of.values()) == {"train", "test"}
        for a in stored:
            if a.info.get("geometry_initial"):
                assert a.info["split"] == split_of[a.info["job_id"]]
                assert a.info["al_loop"] == 0
                assert a.info["config_type"] == wf.NEW_STRUCTURE_CONFIG_TYPE

    @pytest.mark.unit
    def test_train_filter_decides_whether_initial_frames_train(
        self, tmp_path, minimal_jobs_dict, monkeypatch, shared_db
    ):
        monkeypatch.chdir(tmp_path)
        wf = _make_workflow(tmp_path, minimal_jobs_dict, shared_db)
        wf.dataset_kwargs["test_ratio"] = 0.0
        loop_dir = Path("results/al_loop_0")
        loop_dir.mkdir(parents=True)
        write(
            str(loop_dir / "high_accuracy_eval_initial_frames.xyz"),
            [_dft_frame(1.5, job_id=0, force=50.0, initial=True)],
        )
        wf.add_to_dataset(
            _ctx(0), wf._label_new_structures(_ctx(0), [_dft_frame(0.74, 0)])
        )

        wf.train_filter = {**wf.train_filter, "max_force": 10.0}
        wf._apply_split_filters()
        train = shared_db.get_train_atoms()
        assert len(shared_db.get_all_as_atoms()) == 2
        assert not any(a.info.get("geometry_initial") for a in train)

        wf.train_filter = {**wf.train_filter, "max_force": 100.0}
        wf._apply_split_filters()
        train = shared_db.get_train_atoms()
        assert sum(bool(a.info.get("geometry_initial")) for a in train) == 1


class _NoLoopsEvents(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        if getattr(record, "event", None) == "no_loops_to_run":
            self.records.append(record)


def _no_loops_records(wf, start):
    handler = _NoLoopsEvents()
    logger = logging.getLogger("alomancy.core.active_learning_workflow")
    logger.addHandler(handler)
    try:
        contexts = list(wf.iterate_loops(start))
    finally:
        logger.removeHandler(handler)
    return contexts, handler.records


def _mark_done(*names):
    for name in names:
        Path("results", name).mkdir(parents=True, exist_ok=True)
        Path("results", name, "loop.done").touch()


@pytest.mark.unit
def test_warns_when_num_of_al_loops_is_already_reached(
    tmp_path, workflow_jobs_dict, shared_db, monkeypatch
):
    """Five loops already in results/ and num_of_al_loops 3: nothing runs,
    and the warning says num_of_al_loops counts every loop so far."""
    monkeypatch.chdir(tmp_path)
    wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db, num_of_al_loops=3)
    _mark_done(*(f"al_loop_{i}" for i in range(5)))

    contexts, records = _no_loops_records(wf, start=3)

    assert contexts == []
    (record,) = records
    assert record.data == {"num_of_al_loops": 3, "completed": 5}
    message = record.getMessage()
    assert "already holds 5 completed AL loop(s)" in message
    assert "total over every loop" in message


@pytest.mark.unit
def test_warns_when_the_closing_training_is_already_done(
    tmp_path, workflow_jobs_dict, shared_db, monkeypatch
):
    """A finished run rerun with the same num_of_al_loops only reloads its
    closing training: that's nothing to run, too."""
    monkeypatch.chdir(tmp_path)
    wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db, num_of_al_loops=2)
    _mark_done("al_loop_0", "al_loop_1")
    Path("results/al_loop_2").mkdir(parents=True)
    Path("results/al_loop_2/train_mlip.done").touch()

    _, records = _no_loops_records(wf, start=2)

    (record,) = records
    assert record.data == {"num_of_al_loops": 2, "completed": 2}


@pytest.mark.unit
def test_no_warning_while_loops_remain(
    tmp_path, workflow_jobs_dict, shared_db, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db, num_of_al_loops=2)
    _mark_done("al_loop_0")

    contexts, records = _no_loops_records(wf, start=1)

    assert [c.loop for c in contexts] == [1, 2]
    assert records == []


# ---------------------------------------------------------------------------
# live panel
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_panel_run_info_describes_each_block(
    tmp_path, monkeypatch, workflow_jobs_dict, shared_db
):
    monkeypatch.chdir(tmp_path)
    wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
    info = wf.panel_run_info()
    assert info["name"] == tmp_path.name
    assert info["workflow"] == wf.NAME
    assert info["num_of_al_loops"] == wf.num_of_al_loops
    rows = {row["block"]: row for row in info["settings"]}
    assert list(rows) == ["selector", "trainer", "generator", "evaluator"]
    assert rows["selector"]["hpc"] == ""
    assert rows["selector"]["information"].endswith(
        f" · {wf.num_of_structures_per_loop} structures/loop"
    )
    assert "committee" not in rows["trainer"]["information"]
    assert "committee" not in rows["generator"]["information"]
    if isinstance(wf, CommitteeUncertaintyWorkflow):
        size = wf.workflow_kwargs["num_of_models_in_committee"]
        assert rows["selector"]["information"].startswith(
            f"{size}-model committee uncertainty"
        )
    json.dumps(info)  # goes into the status file


@pytest.mark.unit
def test_loop_time_counts_from_the_loops_first_event(tmp_path):
    from alomancy.core.active_learning_workflow import _loop_started_at

    events = tmp_path / "events.jsonl"
    assert _loop_started_at(2, events) is None  # no file yet
    events.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {"time": "2026-11-01T10:00:00", "loop": 1, "event": "phase_started"},
                {"time": "2026-11-01T12:00:00", "loop": 2, "event": "phase_started"},
                {"time": "2026-11-02T09:00:00", "loop": 2, "event": "phase_started"},
            ]
        )
        + "\nnot json\n"
    )
    from datetime import datetime

    assert _loop_started_at(2, events) == datetime(2026, 11, 1, 12).timestamp()
    assert _loop_started_at(3, events) is None


class _NotInstalledTrainer(ALomancyTrainer):
    """A trainer whose backend package is never installed."""

    NAME = "not_installed"
    REQUIRES = ("alomancy_backend_that_is_not_installed",)
    INSTALL_EXTRA = "not_installed"


@pytest.mark.unit
def test_construction_refuses_a_trainer_that_is_not_installed(
    tmp_path, workflow_jobs_dict, shared_db
):
    """Each backend is its own install: a run whose trainer's backend is
    missing stops at construction with the install command, before any
    DFT, never at the first training job."""
    from alomancy.registry import _REGISTRY, register

    register(
        "mlip_trainer", "not_installed", __name__, trainer_class="_NotInstalledTrainer"
    )
    try:
        workflow_jobs_dict["training"]["trainer"] = "not_installed"
        with pytest.raises(ValueError, match=r"alomancy\[not_installed\]"):
            _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
    finally:
        del _REGISTRY["mlip_trainer"]["not_installed"]


@pytest.mark.unit
def test_construction_refuses_an_hpc_profile_without_the_backend(
    tmp_path, workflow_jobs_dict, shared_db
):
    """The training and structure_generation profiles load the model
    remotely: their venv (the profile's extras) must have the trainer's
    backend, checked before any job is submitted."""
    other = next(b for b in ("mace", "sevennet") if b != installed_trainers()[0])
    workflow_jobs_dict["structure_generation"]["hpc"]["extras"] = [other]
    with pytest.raises(ValueError, match="structure_generation runs on HPC profile"):
        _make_workflow(tmp_path, workflow_jobs_dict, shared_db)


@pytest.mark.unit
@pytest.mark.skipif(
    "mace" not in installed_trainers(), reason="a profile without extras is MACE"
)
def test_a_profile_without_extras_warns_once_that_it_is_taken_as_mace(
    tmp_path, workflow_jobs_dict, shared_db
):
    import logging

    for section in ("training", "structure_generation"):
        workflow_jobs_dict[section]["hpc"].pop("extras")
    workflow_jobs_dict["training"]["trainer"] = "mace"
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    module_logger = logging.getLogger("alomancy.core.active_learning_workflow")
    module_logger.addHandler(handler)
    try:
        _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
    finally:
        module_logger.removeHandler(handler)
    assumed = [
        r for r in records if getattr(r, "event", None) == "hpc_profile_extras_assumed"
    ]
    assert len(assumed) == 1  # both phases share one profile
    assert assumed[0].data == {"hpc_name": "test-hpc", "assumed": ["mace"]}
    assert "upgrade-hpc" in assumed[0].getMessage()


@pytest.mark.unit
def test_lammps_engine_rechecks_the_probe_before_the_run(
    tmp_path, workflow_jobs_dict, shared_db
):
    """engine: lammps needs a profile whose probe passed (construction), and
    the probe is rerun over ssh before the run starts (pre_run_checks)."""
    trainer = installed_trainers()[0]
    workflow_jobs_dict["training"]["engine"] = "lammps"
    workflow_jobs_dict["structure_generation"]["hpc"]["lammps"] = {
        "pre_cmds": ["module load lammps"],
        "probe": {"ok": True, "backends": [trainer]},
    }
    wf = _make_workflow(tmp_path, workflow_jobs_dict, shared_db)

    passing = {"ok": True, "problems": [], "backends": [trainer], "kokkos": ["cuda"]}
    with patch(
        "alomancy.cli.setup_lammps.run_probe", return_value=(passing, "")
    ) as probe:
        wf._recheck_lammps()
    assert probe.call_args.args[1] == ["module load lammps"]

    failing = {"ok": False, "problems": ["LAMMPS is built without the KOKKOS package"]}
    with (
        patch("alomancy.cli.setup_lammps.run_probe", return_value=(failing, "")),
        pytest.raises(RuntimeError, match="without the KOKKOS package"),
    ):
        wf._recheck_lammps()

    del workflow_jobs_dict["structure_generation"]["hpc"]["lammps"]
    with pytest.raises(ValueError, match="alomancy setup-lammps test-hpc"):
        _make_workflow(tmp_path, workflow_jobs_dict, shared_db)
