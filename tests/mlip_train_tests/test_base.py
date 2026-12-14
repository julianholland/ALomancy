"""Tests for mlip/base.py's ALomancyTrainer, run through a tiny backend
(EMTTrainer: fit() writes a placeholder model file, get_calculator()
returns ASE's EMT) so the generic train/evaluate/restart path runs for real
without MACE."""

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.io import read, write

from alomancy.mlip import base
from alomancy.mlip.base import (
    ALomancyTrainer,
    get_trainer,
    read_predictions,
    run_training,
)
from alomancy.registry import _REGISTRY, register


class EMTTrainer(ALomancyTrainer):
    NAME = "emt_test"
    KWARGS_KEY = "emt_test_kwargs"
    KWARGS_DEFAULTS: ClassVar[dict] = {"steps": 1}
    ISOLATED_ATOM_ENERGIES_KWARG = "reference"

    fit_calls: ClassVar[list] = []

    def model_path(self, fit_dir: Path) -> Path:
        return Path(fit_dir) / f"{self.name}.model"

    calculator_devices: ClassVar[list] = []

    def get_calculator(self, model_path, *, device=None):
        type(self).calculator_devices.append(device)
        return EMT()

    def cleanup_paths(self, fit_dir: Path) -> list[Path]:
        return [Path(fit_dir) / "scratch"]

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
        type(self).fit_calls.append(
            {
                "seed": seed,
                "valid": valid_path,
                "energies": isolated_atom_energies,
                "elements": elements,
            }
        )
        (fit_dir / "scratch").mkdir(exist_ok=True)
        if self.kwargs.get("fail"):
            return None
        model = self.model_path(fit_dir)
        model.write_bytes(f"model seed {seed}".encode())
        return model


@pytest.fixture
def emt_registered():
    register("mlip_trainer", "emt_test", __name__, trainer_class="EMTTrainer")
    EMTTrainer.fit_calls = []
    yield
    del _REGISTRY["mlip_trainer"]["emt_test"]


def _cu(n: int, gid0: int = 0) -> list[Atoms]:
    out = []
    for i in range(n):
        a = Atoms(
            "Cu2", positions=[[0, 0, 0], [2.3 + 0.05 * i, 0, 0]], cell=[8] * 3, pbc=True
        )
        a.info.update(config_type="init_dimer", REF_energy=0.5, global_db_id=gid0 + i)
        a.arrays["REF_forces"] = np.zeros((2, 3))
        out.append(a)
    return out


@pytest.fixture
def splits(tmp_path):
    paths = {}
    for name, n, gid0 in (("train", 3, 0), ("valid", 1, 10), ("test", 2, 20)):
        paths[name] = tmp_path / f"{name}.xyz"
        write(paths[name], _cu(n, gid0), format="extxyz")
    return paths


@pytest.mark.unit
def test_train_fits_evaluates_and_cleans_up(tmp_path, splits):
    trainer = EMTTrainer({"emt_test_kwargs": {}}, name="training")
    fit_dir = tmp_path / "fit_0"

    model = trainer.train(
        splits["train"], splits["valid"], splits["test"], 7, fit_dir=fit_dir
    )

    assert model == str(fit_dir.resolve() / "training.model")
    assert EMTTrainer.fit_calls[-1]["seed"] == 7
    for split in ("train", "valid", "test"):
        predicted = read(fit_dir / f"{split}_pred.xyz", ":")
        assert all("model_energy" in a.info for a in predicted)
        assert all(a.arrays["model_forces"].shape == (2, 3) for a in predicted)
    record = json.loads((fit_dir / "evaluation_metrics.json").read_text())
    assert record["checkpoint"] == "training.model"
    assert set(record["splits"]) == {"train", "valid", "test"}
    assert not (fit_dir / "scratch").exists()

    model_path, deployable, metrics = trainer.read_existing_result(fit_dir)
    assert model_path == str(fit_dir / "training.model")
    assert deployable == model_path  # default: the model itself
    assert set(metrics) == {"train", "valid", "test"}
    assert trainer.output_paths(fit_dir) == [
        fit_dir / "training.model",
        fit_dir / "evaluation_metrics.json",
    ]


@pytest.mark.unit
def test_train_returns_none_without_a_model(tmp_path, splits):
    trainer = EMTTrainer({"emt_test_kwargs": {"fail": True}})
    fit_dir = tmp_path / "fit_0"
    assert (
        trainer.train(splits["train"], None, splits["test"], 1, fit_dir=fit_dir) is None
    )
    assert not (fit_dir / "evaluation_metrics.json").exists()


@pytest.mark.unit
def test_train_raises_on_missing_split_file(tmp_path, splits):
    with pytest.raises(FileNotFoundError):
        EMTTrainer({}).train(
            tmp_path / "nope.xyz", None, splits["test"], 1, fit_dir=tmp_path / "f"
        )


@pytest.mark.unit
def test_kwargs_merge_defaults_and_effective_kwargs():
    trainer = EMTTrainer({"emt_test_kwargs": {"extra": 2}})
    assert trainer.kwargs == {"steps": 1, "extra": 2}
    assert trainer.effective_kwargs()["reference"].startswith("<resolved at train time")
    explicit = EMTTrainer({"emt_test_kwargs": {"reference": {"Cu": -1.0}}})
    assert explicit.effective_kwargs()["reference"] == {"Cu": -1.0}


# ---------------------------------------------------------------------------
# Isolated-atom energies
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolveIsolatedAtomEnergies:
    @pytest.mark.unit
    def test_database_energies_used_when_unset(self):
        assert EMTTrainer({}).resolve_isolated_atom_energies(["Cu"], {"Cu": -3.0}) == {
            "Cu": -3.0
        }

    @pytest.mark.unit
    def test_explicit_setting_wins(self):
        trainer = EMTTrainer({"emt_test_kwargs": {"reference": {"Cu": -1.0}}})
        assert trainer.resolve_isolated_atom_energies(["Cu"], {"Cu": -3.0}) == {
            "Cu": -1.0
        }

    @pytest.mark.unit
    def test_string_passes_through_unchecked(self):
        trainer = EMTTrainer({"emt_test_kwargs": {"reference": "average"}})
        assert trainer.resolve_isolated_atom_energies(["Cu", "O"], None) == "average"

    @pytest.mark.unit
    def test_atomic_number_keys_cover_elements(self):
        trainer = EMTTrainer({"emt_test_kwargs": {"reference": {29: -1.0}}})
        assert trainer.resolve_isolated_atom_energies(["Cu"], None) == {29: -1.0}

    @pytest.mark.unit
    def test_missing_element_raises(self):
        with pytest.raises(ValueError, match=r"emt_test_kwargs\.reference.*\['O'\]"):
            EMTTrainer({}).resolve_isolated_atom_energies(["Cu", "O"], {"Cu": -3.0})

    @pytest.mark.unit
    def test_no_source_with_elements_raises(self):
        with pytest.raises(ValueError, match="IsolatedAtom"):
            EMTTrainer({}).resolve_isolated_atom_energies(["Cu"], {})

    @pytest.mark.unit
    def test_no_source_and_no_elements_gives_none(self):
        assert EMTTrainer({}).resolve_isolated_atom_energies(None, None) is None

    @pytest.mark.unit
    def test_backend_without_the_setting_skips_everything(self, monkeypatch):
        monkeypatch.setattr(EMTTrainer, "ISOLATED_ATOM_ENERGIES_KWARG", None)
        assert EMTTrainer({}).resolve_isolated_atom_energies(["Cu"], {}) is None
        assert "reference" not in EMTTrainer({}).effective_kwargs()

    @pytest.mark.unit
    def test_resolved_energies_reach_fit(self, tmp_path, splits):
        EMTTrainer({}).train(
            splits["train"],
            None,
            splits["test"],
            1,
            fit_dir=tmp_path / "f",
            elements=["Cu"],
            isolated_atom_energies={"Cu": -3.0},
        )
        assert EMTTrainer.fit_calls[-1]["energies"] == {"Cu": -3.0}
        # general.elements reaches the backend too (MACE's atomic_numbers).
        assert EMTTrainer.fit_calls[-1]["elements"] == ["Cu"]


# ---------------------------------------------------------------------------
# Remote worker and helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_run_training_builds_trainer_by_registry_name(tmp_path, splits, emt_registered):
    fit_dir = tmp_path / "fit_3"
    model = run_training(
        "emt_test",
        {"emt_test_kwargs": {}},
        str(splits["train"]),
        None,
        str(splits["test"]),
        42,
        fit_dir=str(fit_dir),
        fit_name="committee",
    )
    assert model == str(fit_dir.resolve() / "committee.model")
    assert EMTTrainer.fit_calls[-1]["seed"] == 42
    assert isinstance(get_trainer("emt_test", {}), EMTTrainer)


@pytest.mark.unit
def test_run_training_is_module_level_for_expyre():
    """ExPyRe pickles remote functions by reference."""
    assert base.run_training.__qualname__ == "run_training"


@pytest.mark.unit
def test_read_predictions_maps_global_db_ids(tmp_path, splits):
    fit_dir = tmp_path / "fit_0"
    EMTTrainer({}).train(splits["train"], None, splits["test"], 1, fit_dir=fit_dir)

    preds = read_predictions(fit_dir)

    assert set(preds) == {0, 1, 2, 20, 21}
    assert isinstance(preds[0]["energy"], float)
    assert np.asarray(preds[0]["forces"]).shape == (2, 3)
    assert read_predictions(tmp_path / "missing") == {}


# ---------------------------------------------------------------------------
# Evaluation failure reporting (regression: a near-total per-structure
# prediction failure, 1 of 1405 structures succeeding, was once invisible
# and silently reduced every parity plot to a single point)
# ---------------------------------------------------------------------------


def _collect_alomancy_logs():
    """setup_logging sets propagate=False on "alomancy", so caplog can't see
    these records; attach a handler directly."""
    import logging

    al_logger = logging.getLogger("alomancy")
    al_logger.setLevel(logging.DEBUG)
    records: list = []

    class _Collector(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Collector(level=logging.DEBUG)
    al_logger.addHandler(handler)
    return al_logger, handler, records


@pytest.mark.unit
def test_first_prediction_failure_warns_with_traceback_rest_are_debug(
    tmp_path, splits, monkeypatch
):
    import logging

    calls = {"n": 0}
    real = Atoms.get_potential_energy

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError(f"boom {calls['n']}")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Atoms, "get_potential_energy", flaky)
    al_logger, handler, records = _collect_alomancy_logs()
    try:
        EMTTrainer({}).train(
            splits["train"], None, splits["test"], 1, fit_dir=tmp_path / "f"
        )
    finally:
        al_logger.removeHandler(handler)

    failures = [
        r for r in records if "Prediction failed for structure" in r.getMessage()
    ]
    assert [r.levelno for r in failures] == [logging.WARNING, logging.DEBUG]
    assert failures[0].exc_info is not None
    summary = [r for r in records if "succeeded" in r.getMessage()]
    assert "1 succeeded, 2 failed out of 3 structures" in summary[0].getMessage()


@pytest.mark.unit
def test_no_failure_logs_when_every_prediction_succeeds(tmp_path, splits):
    al_logger, handler, records = _collect_alomancy_logs()
    try:
        EMTTrainer({}).train(
            splits["train"], None, splits["test"], 1, fit_dir=tmp_path / "f"
        )
    finally:
        al_logger.removeHandler(handler)
    assert not [r for r in records if "Prediction failed" in r.getMessage()]


@pytest.mark.unit
def test_prediction_files_carry_no_calculator_results(tmp_path, splits):
    """Only the explicit model_* fields are written: ASE would otherwise
    serialise the calculator's results, some not per-atom, which breaks
    extxyz writing for real MACE models."""
    fit_dir = tmp_path / "f"
    EMTTrainer({}).train(splits["train"], None, splits["test"], 1, fit_dir=fit_dir)
    for atoms in read(fit_dir / "train_pred.xyz", ":"):
        assert atoms.calc is None or "energy" not in (atoms.calc.results or {})
        assert "model_energy" in atoms.info


@pytest.mark.unit
def test_read_predictions_warns_about_structures_it_cannot_use(tmp_path):
    """Frames without model_energy were skipped silently, which hid the
    test parity plots disappearing; now each file with any gets a warning."""
    import logging

    good = Atoms("H", cell=[3.0] * 3, pbc=True)
    good.info.update(global_db_id=0, model_energy=-1.0)
    bad = Atoms("H", cell=[3.0] * 3, pbc=True)
    bad.info["global_db_id"] = 1
    write(tmp_path / "test_pred.xyz", [good, bad], format="extxyz")

    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    module_logger = logging.getLogger("alomancy.mlip.base")
    module_logger.addHandler(handler)
    try:
        preds = read_predictions(tmp_path)
    finally:
        module_logger.removeHandler(handler)

    assert set(preds) == {0}
    (warning,) = [r for r in records if r.levelno == logging.WARNING]
    assert "1 of 2" in warning.getMessage()
    assert "test_pred.xyz" in warning.getMessage()
    assert warning.event == "predictions_unreadable"


@pytest.mark.unit
def test_calculator_spec_survives_pickling_and_builds_its_trainers_calculator(
    emt_registered,
):
    """ExPyRe pickles the spec into each remote MD job; build() there must
    ask the spec's own trainer for the calculator."""
    import pickle

    from alomancy.mlip.base import CalculatorSpec

    spec = CalculatorSpec(trainer="emt_test", trainer_config={}, model_path="m.model")
    copy = pickle.loads(pickle.dumps(spec))
    EMTTrainer.calculator_devices = []

    assert copy == spec
    assert isinstance(copy.build(), EMT)
    assert isinstance(copy.build(device="cpu"), EMT)
    assert EMTTrainer.calculator_devices == [None, "cpu"]


@pytest.mark.unit
def test_read_predictions_recovers_energies_lost_by_older_files(
    tmp_path, write_pred_file_like_before_fix
):
    import logging

    frames = []
    for gid in range(3):
        a = Atoms("H", cell=[3.0] * 3, pbc=True)
        a.info.update(global_db_id=gid, model_energy=-1.0 - gid)
        a.set_array("model_forces", np.zeros((1, 3)))
        frames.append(a)
    write_pred_file_like_before_fix(tmp_path / "test_pred.xyz", frames)
    assert all(
        "model_energy" not in a.info
        for a in read(tmp_path / "test_pred.xyz", ":", format="extxyz")
    )

    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    module_logger = logging.getLogger("alomancy.mlip.base")
    module_logger.addHandler(handler)
    try:
        preds = read_predictions(tmp_path)
    finally:
        module_logger.removeHandler(handler)

    assert {gid: p["energy"] for gid, p in preds.items()} == {
        0: -1.0,
        1: -2.0,
        2: -3.0,
    }
    (warning,) = [r for r in records if r.levelno == logging.WARNING]
    assert warning.event == "predictions_recovered"
    assert "3 of 3" in warning.getMessage()


# --------------------------------------------------------------------------
# A backend's install (REQUIRES), checked at workflow construction
# --------------------------------------------------------------------------


class _NeedsPackageTrainer(EMTTrainer):
    """EMT, declared as needing the package ``alomancy_fake_backend``."""

    REQUIRES: ClassVar[tuple[str, ...]] = ("alomancy_fake_backend",)
    INSTALL_EXTRA: ClassVar[str | None] = "fake"


@pytest.fixture
def needs_package_registered():
    register(
        "mlip_trainer", "needs_package", __name__, trainer_class="_NeedsPackageTrainer"
    )
    yield
    del _REGISTRY["mlip_trainer"]["needs_package"]


@pytest.mark.unit
def test_a_missing_backend_raises_with_its_install_command(needs_package_registered):
    with pytest.raises(ValueError) as raised:
        base.check_trainer_installed("needs_package")
    message = str(raised.value)
    assert "['alomancy_fake_backend']" in message
    assert "pip install 'alomancy[fake]'" in message
    assert "needs_package" not in base.installed_trainers()


@pytest.mark.unit
def test_an_installed_backend_passes(needs_package_registered, tmp_path, monkeypatch):
    package = tmp_path / "alomancy_fake_backend"
    package.mkdir()
    (package / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    base.check_trainer_installed("needs_package")
    assert "needs_package" in base.installed_trainers()


@pytest.mark.unit
def test_a_bare_directory_of_that_name_is_not_an_install(
    needs_package_registered, tmp_path, monkeypatch
):
    """A source checkout next to the working directory (no __init__.py at
    its top) imports as an empty namespace package: not the backend."""
    (tmp_path / "alomancy_fake_backend").mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError, match="alomancy_fake_backend"):
        base.check_trainer_installed("needs_package")


@pytest.mark.unit
def test_a_trainer_without_requirements_is_always_installed(emt_registered):
    base.check_trainer_installed("emt_test")
    assert "emt_test" in base.installed_trainers()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "package"), [("mace", "mace"), ("sevennet", "sevenn")]
)
def test_the_backends_declare_their_packages(name, package):
    from alomancy.registry import resolve

    trainer_class = resolve("mlip_trainer", name).trainer_class
    assert (package,) == trainer_class.REQUIRES
    assert name == trainer_class.INSTALL_EXTRA
