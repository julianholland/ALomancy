"""Unit tests for validation/runner.py: which tests run on which structure,
the committee aggregate, and run_validation end to end.

The models are EMT with energies, forces and stress scaled by a factor
read from the model file: B0 scales with it and V0 does not, so every fit
of a committee gives a different, predictable bulk modulus."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from tests.mlip_train_tests.test_base import EMTTrainer

from alomancy import registry
from alomancy.validation.config import resolve_validation_config
from alomancy.validation.runner import _aggregate, _test_by_structure, run_validation

_SEED = 803
_MODEL_FILE = "scaled.model"
_TRAINER = "scaled_emt"
_TRAINING = {"trainer": _TRAINER}
_B0_EMT_PD = 179.0  # GPa, EMT Pd fcc


class _ScaledEMT(Calculator):
    """EMT times *factor*; *factor* None raises on every call (a model
    that blows up)."""

    implemented_properties: ClassVar[list[str]] = [
        "energy",
        "free_energy",
        "forces",
        "stress",
    ]

    def __init__(self, factor: float | None):
        super().__init__()
        self.factor = factor

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self.factor is None:
            raise RuntimeError("model blew up")
        emt_atoms = self.atoms.copy()
        emt_atoms.calc = EMT()
        energy = self.factor * emt_atoms.get_potential_energy()
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": self.factor * emt_atoms.get_forces(),
            "stress": self.factor * emt_atoms.get_stress(),
        }


class ScaledEMTTrainer(EMTTrainer):
    """The model file holds the scale factor, or "fail"."""

    NAME = _TRAINER
    devices: ClassVar[list] = []

    def model_path(self, fit_dir: Path) -> Path:
        return Path(fit_dir) / _MODEL_FILE

    def get_calculator(self, model_path, *, device=None):
        type(self).devices.append(device)
        text = Path(model_path).read_text()
        return _ScaledEMT(None if text == "fail" else float(text))


# Fake validation tests, registered by the fixtures below.
def _boom_run(atoms, calc, kwargs, *, seed):
    raise RuntimeError("test exploded")


def _value_run(atoms, calc, kwargs, *, seed):
    return {"structure": atoms.info.get("validation_name"), "value": 1.0}


def _boom_plot(result, out_dir):
    raise RuntimeError("plot exploded")


# --------------------------------------------------------------------------
# fixtures and helpers
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def scaled_trainer(monkeypatch):
    monkeypatch.setitem(
        registry._REGISTRY["mlip_trainer"],
        _TRAINER,
        {"module": __name__, "entry_points": {"trainer_class": "ScaledEMTTrainer"}},
    )
    monkeypatch.setattr(ScaledEMTTrainer, "devices", [])


@pytest.fixture
def fake_tests(monkeypatch):
    """Registers "boom" (run raises) and "no_plot" (run works, plot raises)."""
    for name, run, plot in (
        ("boom", "_boom_run", "_boom_plot"),
        ("no_plot", "_value_run", "_boom_plot"),
    ):
        monkeypatch.setitem(
            registry._REGISTRY["validation_test"],
            name,
            {"module": __name__, "entry_points": {"run": run, "plot": plot}},
        )


@pytest.fixture
def events() -> Iterator[list[str]]:
    """The "event" of every warning logged by alomancy (caplog doesn't see
    them: propagate=False on the "alomancy" logger)."""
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


def _results(tmp_path: Path, best: str = "1.0", fits: tuple[str, ...] = ()) -> Path:
    """results/ with best_model/ and one fit per entry of *fits* in
    al_loop_1; each model file holds its scale factor (or "fail")."""
    results = tmp_path / "results"
    best_dir = results / "best_model"
    best_dir.mkdir(parents=True)
    (best_dir / _MODEL_FILE).write_text(best)
    (best_dir / "model_metadata.json").write_text(
        json.dumps(
            {"al_loop": 1, "fit_idx": 0, "model_file": _MODEL_FILE, "trainer": _TRAINER}
        )
    )
    for i, factor in enumerate(fits):
        fit_dir = results / "al_loop_1" / "training" / f"fit_{i}"
        fit_dir.mkdir(parents=True)
        (fit_dir / _MODEL_FILE).write_text(factor)
    return results


def _cfg(structures: list[dict] | None = None, **test) -> dict:
    """The resolved validation section; eos on Pd_fcc unless *test* says
    otherwise."""
    structures = structures or [{"name": "Pd_fcc", "bulk": "Pd", "a": 3.9}]
    test = test or {"eos": {"structures": ["Pd_fcc"]}}
    known = {k: v for k, v in test.items() if k in ("eos",)}
    cfg = resolve_validation_config(
        {"enabled": True, "structures": structures, "test": known}
    )
    for name, kwargs in test.items():  # fake tests aren't in TEST_DEFAULTS
        cfg["test"].setdefault(name, kwargs)
    return cfg


def _run(tmp_path: Path, cfg: dict, results: Path, *, committee: bool) -> dict:
    return run_validation(
        cfg,
        results_dir=results,
        out_dir=tmp_path / "current_plots" / "al_loop_1" / "validation",
        trainer=_TRAINER,
        training_config=_TRAINING,
        seed=_SEED,
        committee=committee,
    )


# --------------------------------------------------------------------------
# _test_by_structure
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_tests_are_grouped_by_structure_and_untested_ones_dropped():
    cfg = {
        "structures": [{"name": "A"}, {"name": "B"}, {"name": "C"}],
        "test": {"eos": {"structures": ["A", "C"]}, "phonons": {"structures": ["A"]}},
    }
    assert _test_by_structure(cfg) == {"A": ["eos", "phonons"], "C": ["eos"]}


@pytest.mark.unit
def test_no_tests_means_nothing_to_run():
    assert _test_by_structure({"structures": [{"name": "A"}], "test": {}}) == {}


# --------------------------------------------------------------------------
# _aggregate
# --------------------------------------------------------------------------


def _entry(**tests) -> dict:
    return {"S": {"relaxed": True, "tests": tests, "seconds": {}}}


@pytest.mark.unit
def test_aggregate_spread_is_over_the_fits_only():
    per_model = {
        "best": _entry(t={"x": 1.0}),
        "fit_0": _entry(t={"x": 1.0}),
        "fit_1": _entry(t={"x": 3.0}),
    }
    stats = _aggregate(per_model)["S"]["t"]["x"]
    assert stats["best"] == 1.0
    assert stats["n"] == 2
    assert stats["mean"] == pytest.approx(2.0)
    assert stats["std"] == pytest.approx(np.sqrt(2))  # ddof=1


@pytest.mark.unit
def test_aggregate_keeps_finite_floats_only():
    best = {"x": 1.0, "n_atoms": 4, "ok": True, "nan": float("nan"), "curve": {}}
    per_model = {"best": _entry(t=best), "fit_0": _entry(t=best)}
    assert list(_aggregate(per_model)["S"]["t"]) == ["x"]


@pytest.mark.unit
def test_aggregate_without_committee_has_no_spread():
    stats = _aggregate({"best": _entry(t={"x": 1.0})})["S"]["t"]["x"]
    assert stats == {"best": 1.0, "n": 0}


@pytest.mark.unit
def test_aggregate_skips_failures():
    per_model = {
        "best": _entry(t={"x": 1.0}, broken={"error": "boom"}),
        "fit_0": _entry(t={"x": 2.0}),
        "fit_1": _entry(t={"error": "boom"}),
        "fit_2": {},  # structure failed for this model
        "fit_3": _entry(t={"x": 4.0}),
    }
    aggregate = _aggregate(per_model)["S"]
    assert "broken" not in aggregate
    assert aggregate["t"]["x"]["n"] == 2
    assert aggregate["t"]["x"]["mean"] == pytest.approx(3.0)


# --------------------------------------------------------------------------
# run_validation
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_best_model_only(tmp_path):
    summary = _run(tmp_path, _cfg(), _results(tmp_path), committee=False)

    assert summary["models"] == ["best"]
    assert summary["seed"] == _SEED
    best = summary["structures"]["Pd_fcc"]["per_model"]["best"]
    assert best["relaxed"] is True
    assert best["tests"]["eos"]["bulk_modulus_GPa"] == pytest.approx(
        _B0_EMT_PD, rel=0.05
    )
    assert best["seconds"]["eos"] > 0
    assert (
        summary["structures"]["Pd_fcc"]["aggregate"]["eos"]["bulk_modulus_GPa"]["n"]
        == 0
    )
    assert ScaledEMTTrainer.devices == ["cpu"]  # validation.device


@pytest.mark.unit
def test_summary_and_plots_are_written(tmp_path):
    summary = _run(tmp_path, _cfg(), _results(tmp_path), committee=False)

    out_dir = tmp_path / "current_plots" / "al_loop_1" / "validation"
    assert json.loads((out_dir / "validation_summary.json").read_text()) == summary
    assert (out_dir / "eos_Pd_fcc.png").stat().st_size > 0
    assert not list(out_dir.glob("*.tmp"))


@pytest.mark.unit
def test_committee_gives_best_plus_minus_sigma(tmp_path):
    results = _results(tmp_path, best="1.0", fits=("0.9", "1.0", "1.1"))
    summary = _run(tmp_path, _cfg(), results, committee=True)

    assert summary["models"] == ["best", "fit_0", "fit_1", "fit_2"]
    b0 = summary["structures"]["Pd_fcc"]["aggregate"]["eos"]["bulk_modulus_GPa"]
    assert b0["n"] == 3
    assert b0["mean"] == pytest.approx(b0["best"], rel=1e-3)
    assert b0["std"] == pytest.approx(0.1 * b0["best"], rel=0.02)
    # V0 doesn't depend on the energy scale: no spread.
    v0 = summary["structures"]["Pd_fcc"]["aggregate"]["eos"]["volume_per_atom"]
    assert v0["std"] == pytest.approx(0, abs=1e-3)
    # Only the best model is plotted.
    out_dir = tmp_path / "current_plots" / "al_loop_1" / "validation"
    assert sorted(p.name for p in out_dir.glob("*.png")) == ["eos_Pd_fcc.png"]


@pytest.mark.unit
def test_every_model_uses_the_same_seed(tmp_path):
    results = _results(tmp_path, fits=("0.9", "1.1"))
    cfg = _cfg(eos={"structures": ["Pd_fcc"], "n_random_windows": 2})
    per_model = _run(tmp_path, cfg, results, committee=True)["structures"]["Pd_fcc"][
        "per_model"
    ]

    bounds = {
        label: [(w["v_min"], w["v_max"]) for w in entry["tests"]["eos"]["windows"]]
        for label, entry in per_model.items()
    }
    assert bounds["best"] == bounds["fit_0"] == bounds["fit_1"]


@pytest.mark.unit
def test_unbuildable_structure_is_recorded_and_the_rest_runs(tmp_path, events):
    structures = [
        {"name": "Pd_fcc", "bulk": "Pd", "a": 3.9},
        {"name": "ghost", "file": str(tmp_path / "missing.xyz")},
    ]
    cfg = _cfg(structures, eos={"structures": ["Pd_fcc", "ghost"]})
    summary = _run(tmp_path, cfg, _results(tmp_path), committee=False)

    ghost = summary["structures"]["ghost"]["per_model"]["best"]
    assert ghost["relaxed"] is False
    assert ghost["error"].startswith("could not build")
    assert summary["structures"]["ghost"]["aggregate"] == {}
    assert (
        "bulk_modulus_GPa"
        in (summary["structures"]["Pd_fcc"]["per_model"]["best"]["tests"]["eos"])
    )
    assert "validation_structure_failed" in events


@pytest.mark.unit
def test_model_that_fails_to_relax_is_left_out_of_the_spread(tmp_path, events):
    results = _results(tmp_path, fits=("0.9", "fail", "1.1"))
    summary = _run(tmp_path, _cfg(), results, committee=True)

    structure = summary["structures"]["Pd_fcc"]
    failed = structure["per_model"]["fit_1"]
    assert failed["relaxed"] is False
    assert "model blew up" in failed["error"]
    assert structure["aggregate"]["eos"]["bulk_modulus_GPa"]["n"] == 2
    assert "validation_relax_failed" in events


@pytest.mark.unit
def test_failing_test_is_recorded_and_the_others_run(tmp_path, fake_tests, events):
    cfg = _cfg(eos={"structures": ["Pd_fcc"]}, boom={"structures": ["Pd_fcc"]})
    summary = _run(tmp_path, cfg, _results(tmp_path), committee=False)

    best = summary["structures"]["Pd_fcc"]["per_model"]["best"]
    assert best["tests"]["boom"] == {"error": "test exploded"}
    assert "boom" in best["seconds"]  # failures are timed too
    assert "bulk_modulus_GPa" in best["tests"]["eos"]
    assert "boom" not in summary["structures"]["Pd_fcc"]["aggregate"]
    assert "validation_test_failed" in events


@pytest.mark.unit
def test_failing_plot_does_not_stop_the_summary(tmp_path, fake_tests, events):
    cfg = _cfg(no_plot={"structures": ["Pd_fcc"]})
    summary = _run(tmp_path, cfg, _results(tmp_path), committee=False)

    out_dir = tmp_path / "current_plots" / "al_loop_1" / "validation"
    assert (out_dir / "validation_summary.json").is_file()
    assert summary["structures"]["Pd_fcc"]["aggregate"]["no_plot"]["value"] == {
        "best": 1.0,
        "n": 0,
    }
    assert "validation_plot_failed" in events


@pytest.mark.unit
def test_no_best_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="No best model"):
        _run(tmp_path, _cfg(), tmp_path / "results", committee=False)
