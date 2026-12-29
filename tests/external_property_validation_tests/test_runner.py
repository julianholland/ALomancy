"""Unit tests for external_property_validation/runner.py: which tests run on
which structure, the committee aggregate, the comparison with reference
records, and run_external_property_validation end to end.

The models are EMT with energies, forces and stress scaled by a factor read
from the model file (_trainers.ScaledEMTTrainer): B0 scales with it and V0
does not, so every fit of a committee gives a different, predictable bulk
modulus."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
from ase.build import bulk

from alomancy import registry
from alomancy.external_property_validation.config import (
    resolve_external_property_validation_config,
)
from alomancy.external_property_validation.models import validation_models
from alomancy.external_property_validation.references import make_record
from alomancy.external_property_validation.runner import (
    COMPARISON_FILE,
    SUMMARY_FILE,
    _aggregate,
    _tests_by_structure,
    comparison_table,
    models_for_job,
    run_external_property_validation_job,
)
from alomancy.high_accuracy_evaluation.level_of_theory import LevelOfTheory

from . import _trainers
from ._trainers import MODEL_FILE, ScaledEMTTrainer

_SEED = 803
_TRAINER = ScaledEMTTrainer.NAME
_TRAINING = {"trainer": _TRAINER}
_B0_EMT_PD = 179.0  # GPa, EMT Pd fcc
_PBE = LevelOfTheory(code="qe", method="PBE", dispersion="none")
_PBE_D3 = LevelOfTheory(code="qe", method="PBE", dispersion="D3(BJ)")


# Fake QoIs, registered by the fake_tests fixture.
def _boom_run(atoms, calc, kwargs, *, seed, relaxation):
    raise RuntimeError("test exploded")


def _value_run(atoms, calc, kwargs, *, seed, relaxation):
    return {"structure": atoms.info["validation_name"], "value": 1.0}


def _boom_plot(result, out_dir):
    raise RuntimeError("plot exploded")


def _unused(*args, **kwargs):  # pragma: no cover
    raise NotImplementedError


# --------------------------------------------------------------------------
# fixtures and helpers
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def scaled_trainer(monkeypatch):
    monkeypatch.setitem(
        registry._REGISTRY["mlip_trainer"],
        _TRAINER,
        {
            "module": _trainers.__name__,
            "entry_points": {"trainer_class": "ScaledEMTTrainer"},
        },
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
            registry._REGISTRY["external_property_qoi"],
            name,
            {
                "module": __name__,
                "entry_points": {
                    "run": run,
                    "plot": plot,
                    "reference_frames": "_unused",
                    "fit_reference": "_unused",
                    "compared_keys": "_COMPARED",
                },
            },
        )


_COMPARED = ("value",)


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
    (best_dir / MODEL_FILE).write_text(best)
    # best_model/ is a copy of its fit: the fit with the same factor, if any.
    (best_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "al_loop": 1,
                "fit_idx": fits.index(best) if best in fits else None,
                "model_file": MODEL_FILE,
                "trainer": _TRAINER,
            }
        )
    )
    for i, factor in enumerate(fits):
        fit_dir = results / "al_loop_1" / "training" / f"fit_{i}"
        fit_dir.mkdir(parents=True)
        (fit_dir / MODEL_FILE).write_text(factor)
    return results


def _pd(gid: int = 0, config_type: str = "init_MP", a: float = 3.9, **info):
    atoms = bulk("Pd", "fcc", a=a, cubic=True)
    atoms.info.update(
        config_type=config_type,
        global_db_id=gid,
        validation_name=f"Pd_{config_type}_{gid}",
        **info,
    )
    return atoms


def _cfg(*, committee: bool = False, config_types=None, **section) -> dict:
    """The resolved section; eos on init_MP unless *config_types* says
    otherwise. Resolving doesn't validate, so fake properties registered by
    a test (not in TEST_DEFAULTS) resolve to their options only."""
    return resolve_external_property_validation_config(
        {
            "enabled": True,
            "config_types": config_types or {"init_MP": ["eos"]},
            "committee_uncertainty": committee,
            **section,
        }
    )


def _run(tmp_path, cfg, structures, **kwargs):
    """What the workflow does: the models looked up locally, then the remote
    job's entry point (run here in-process)."""
    results = kwargs.pop("results", None) or _results(tmp_path)
    models = validation_models(
        results, _TRAINER, _TRAINING, committee=cfg["committee_uncertainty"]
    )
    return run_external_property_validation_job(
        cfg,
        structures,
        models=models_for_job(models),
        trainer=_TRAINER,
        training_config=_TRAINING,
        out_dir=str(tmp_path / "out"),
        seed=_SEED,
        **kwargs,
    )


# --------------------------------------------------------------------------
# grouping and aggregation
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_tests_follow_config_types_and_unlisted_structures_are_dropped():
    cfg = _cfg(
        config_types={
            "init_MP": ["eos", {"elastic_constants": {"strain": 0.02}}],
            "init_crystal": ["eos"],
        },
    )
    structures = [_pd(0), _pd(1, "init_crystal"), _pd(2, "other")]
    assert _tests_by_structure(cfg, structures) == {
        "Pd_init_MP_0": ["eos", "elastic_constants"],
        "Pd_init_crystal_1": ["eos"],
    }


def _per_model(**values_by_label):
    return {
        label: {"Pd": {"tests": {"eos": {"bulk_modulus_GPa": value, "n_atoms": 4}}}}
        for label, value in values_by_label.items()
    }


@pytest.mark.unit
def test_aggregate_spread_is_over_the_fits_of_the_same_variant():
    per_model = _per_model(
        best=2.0,
        fit_0=1.0,
        fit_1=3.0,
        **{"best+D3": 5.0, "fit_0+D3": 4.0, "fit_1+D3": 6.0},
    )
    plain = _aggregate(per_model, "Pd", "best")["eos"]["bulk_modulus_GPa"]
    assert plain == {
        "best": 2.0,
        "n": 2,
        "mean": 2.0,
        "std": pytest.approx(1.4142, rel=1e-3),
    }
    d3 = _aggregate(per_model, "Pd", "best+D3")["eos"]["bulk_modulus_GPa"]
    assert d3["best"] == 5.0
    assert d3["mean"] == 5.0


@pytest.mark.unit
def test_aggregate_keeps_finite_floats_only():
    agg = _aggregate(_per_model(best=2.0), "Pd", "best")
    assert list(agg["eos"]) == ["bulk_modulus_GPa"]  # n_atoms is an int
    assert agg["eos"]["bulk_modulus_GPa"] == {"best": 2.0, "n": 0}


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_summary_csv_and_plots_are_written(tmp_path):
    summary = _run(tmp_path, _cfg(), [_pd()], al_loop=3)
    out = tmp_path / "out"
    assert json.loads((out / SUMMARY_FILE).read_text()) == summary
    assert summary["al_loop"] == 3
    assert summary["models"] == ["best"]
    entry = summary["structures"]["Pd_init_MP_0"]
    assert entry["config_type"] == "init_MP"
    assert entry["per_model"]["best"]["tests"]["eos"][
        "bulk_modulus_GPa"
    ] == pytest.approx(_B0_EMT_PD, rel=0.02)
    assert (out / COMPARISON_FILE).is_file()
    assert (out / "plots" / "best" / "eos_Pd_init_MP_0.png").is_file()


@pytest.mark.unit
def test_error_plots_follow_the_plots_switch(tmp_path):
    atoms = _pd(qoi_eos={"bulk_modulus_GPa": 170.0})
    _run(tmp_path, _cfg(), [atoms])
    assert (tmp_path / "out" / "plots" / "errors" / "qoi_error_eos.png").is_file()
    assert (tmp_path / "out" / "plots" / "errors" / "qoi_parity_eos.png").is_file()

    quiet = tmp_path / "quiet"
    quiet.mkdir()
    _run(quiet, _cfg(), [atoms], plots=False)
    assert (quiet / "out" / COMPARISON_FILE).is_file()
    assert not (quiet / "out" / "plots").exists()


@pytest.mark.unit
def test_best_is_compared_with_each_comparable_record(tmp_path):
    atoms = _pd(
        qoi_eos=[
            make_record(
                {"bulk_modulus_GPa": 170.0, "volume_per_atom": 14.6},
                source="dft",
                level=_PBE,
            ),
            make_record({"bulk_modulus_GPa": 190.0}, source="user", level=None),
            # with dispersion: only model + D3 is compared with it
            make_record({"bulk_modulus_GPa": 200.0}, source="user", level=_PBE_D3),
        ]
    )
    summary = _run(tmp_path, _cfg(), [atoms])
    comparisons = summary["structures"]["Pd_init_MP_0"]["comparison"]["eos"]
    assert [(c["model"], c["source"]) for c in comparisons] == [
        ("best", "dft"),
        ("best", "user"),
    ]
    dft = comparisons[0]["keys"]
    assert set(dft) == {"bulk_modulus_GPa", "volume_per_atom"}
    assert dft["bulk_modulus_GPa"]["error"] == pytest.approx(
        dft["bulk_modulus_GPa"]["model"] - 170.0
    )
    assert comparisons[1]["dispersion_unspecified"] is True

    table = pl.read_csv(tmp_path / "out" / COMPARISON_FILE)
    assert table.height == 3
    assert set(table["source"]) == {"dft", "user"}


@pytest.mark.unit
def test_no_reference_reports_the_model_only_and_warns(tmp_path, events):
    summary = _run(tmp_path, _cfg(), [_pd()])
    entry = summary["structures"]["Pd_init_MP_0"]
    assert entry["comparison"]["eos"] == []
    assert "bulk_modulus_GPa" in entry["per_model"]["best"]["tests"]["eos"]
    assert "external_property_validation_no_reference" in events


@pytest.mark.unit
def test_committee_gives_best_plus_minus_sigma(tmp_path):
    results = _results(tmp_path, best="1.0", fits=("1.0", "1.1", "0.9"))
    atoms = _pd(qoi_eos={"bulk_modulus_GPa": 170.0, "level_of_theory": _PBE.to_dict()})
    summary = _run(tmp_path, _cfg(committee=True), [atoms], results=results)
    assert summary["models"] == ["best", "fit_0", "fit_1", "fit_2"]
    stats = summary["structures"]["Pd_init_MP_0"]["aggregate"]["best"]["eos"][
        "bulk_modulus_GPa"
    ]
    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(_B0_EMT_PD, rel=0.02)
    assert stats["std"] == pytest.approx(0.1 * _B0_EMT_PD, rel=0.05)
    (comparison,) = summary["structures"]["Pd_init_MP_0"]["comparison"]["eos"]
    assert comparison["keys"]["bulk_modulus_GPa"]["committee_std"] == stats["std"]


@pytest.mark.unit
def test_models_are_built_on_the_configured_device(tmp_path):
    _run(tmp_path, _cfg(device="cuda:1"), [_pd()])
    assert ScaledEMTTrainer.devices == ["cuda:1"]


@pytest.mark.unit
def test_model_that_fails_to_relax_is_recorded_and_left_out(tmp_path, events):
    results = _results(tmp_path, best="1.0", fits=("1.0", "fail", "1.1"))
    summary = _run(tmp_path, _cfg(committee=True), [_pd()], results=results)
    per_model = summary["structures"]["Pd_init_MP_0"]["per_model"]
    assert per_model["fit_1"]["relaxed"] is False
    assert "relaxation failed" in per_model["fit_1"]["error"]
    stats = summary["structures"]["Pd_init_MP_0"]["aggregate"]["best"]["eos"]
    assert stats["bulk_modulus_GPa"]["n"] == 2
    assert "external_property_validation_relax_failed" in events


@pytest.mark.unit
def test_failing_test_is_recorded_and_the_others_run(tmp_path, fake_tests, events):
    summary = _run(tmp_path, _cfg(config_types={"init_MP": ["boom", "eos"]}), [_pd()])
    tests = summary["structures"]["Pd_init_MP_0"]["per_model"]["best"]["tests"]
    assert tests["boom"] == {"error": "test exploded"}
    assert "bulk_modulus_GPa" in tests["eos"]
    assert "external_property_validation_test_failed" in events


@pytest.mark.unit
def test_failing_plot_does_not_stop_the_summary(tmp_path, fake_tests, events):
    _run(tmp_path, _cfg(config_types={"init_MP": ["no_plot"]}), [_pd()])
    assert (tmp_path / "out" / SUMMARY_FILE).is_file()
    assert "external_property_validation_plot_failed" in events


@pytest.mark.unit
def test_the_job_needs_models(tmp_path):
    with pytest.raises(ValueError, match="no models"):
        run_external_property_validation_job(
            _cfg(),
            [_pd()],
            models=[],
            trainer=_TRAINER,
            training_config=_TRAINING,
            out_dir=str(tmp_path / "out"),
            seed=_SEED,
        )


@pytest.mark.unit
def test_auto_device_is_resolved_on_the_node(tmp_path):
    """device: auto (the default) becomes what the node has: here no GPU."""
    import torch

    _run(tmp_path, _cfg(), [_pd()])
    assert ScaledEMTTrainer.devices == ["cuda" if torch.cuda.is_available() else "cpu"]


@pytest.mark.unit
def test_empty_comparison_table_has_its_columns():
    table = comparison_table({"structures": {}})
    assert table.height == 0
    assert "reference_value" in table.columns


# --------------------------------------------------------------------------
# dispersion: model + D3 as a second variant
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.slow
def test_dispersion_config_types_get_a_d3_variant(tmp_path):
    """Real D3 (torch-dftd) on top of the EMT model."""
    atoms = _pd(
        qoi_eos=[
            make_record({"bulk_modulus_GPa": 170.0}, source="dft", level=_PBE),
            make_record({"bulk_modulus_GPa": 200.0}, source="user", level=_PBE_D3),
        ]
    )
    other = _pd(1, "init_crystal")
    cfg = _cfg(
        config_types={"init_MP": [{"eos": {"d3": True}}], "init_crystal": ["eos"]}
    )
    summary = _run(tmp_path, cfg, [atoms, other])

    entry = summary["structures"]["Pd_init_MP_0"]
    assert set(entry["per_model"]) == {"best", "best+D3"}
    # d3 is per property: init_crystal's eos doesn't set it
    assert set(summary["structures"]["Pd_init_crystal_1"]["per_model"]) == {"best"}
    plain = entry["per_model"]["best"]["tests"]["eos"]["bulk_modulus_GPa"]
    d3 = entry["per_model"]["best+D3"]["tests"]["eos"]["bulk_modulus_GPa"]
    assert d3 != pytest.approx(plain, rel=1e-3)
    comparisons = entry["comparison"]["eos"]
    assert [
        (c["model"], c["keys"]["bulk_modulus_GPa"]["reference"]) for c in comparisons
    ] == [
        ("best", 170.0),
        ("best+D3", 200.0),
    ]
    assert set(entry["aggregate"]) == {"best", "best+D3"}
    # only the dispersion config_types get the variant
    assert set(summary["structures"]["Pd_init_crystal_1"]["per_model"]) == {"best"}
    assert (tmp_path / "out" / "plots" / "best_D3" / "eos_Pd_init_MP_0.png").is_file()


@pytest.mark.unit
@pytest.mark.slow
def test_with_d3_adds_torch_dftd():
    from ase.calculators.emt import EMT

    from alomancy.external_property_validation.dispersion import with_d3

    atoms = bulk("Cu", "fcc", a=3.6)
    atoms.calc = EMT()
    plain = atoms.get_potential_energy()
    atoms.calc = with_d3(EMT(), {"damping": "bj", "xc": "pbe", "cutoff": 21.167}, "cpu")
    assert atoms.get_potential_energy() < plain  # dispersion is attractive
    assert atoms.get_stress().shape == (6,)


@pytest.mark.unit
@pytest.mark.slow
def test_surface_energy_is_compared_per_facet_and_plotted_with_its_reference(
    tmp_path,
):
    """A model 1.2 x EMT against an EMT reference: every surface energy is
    20 % high, the Wulff shape the same, and the Wulff figure is drawn."""
    from ase.calculators.emt import EMT
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    from alomancy.external_property_validation.qoi import surface_energy

    atoms = _pd()
    atoms.calc = EMT()
    BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=1e-4, steps=300)
    atoms.calc = None
    cfg = _cfg(config_types={"init_MP": ["surface_energy"]})
    kwargs = cfg["config_types"]["init_MP"]["surface_energy"]
    labelled = []
    for frame in surface_energy.reference_frames(atoms, kwargs, seed=_SEED):
        frame = frame.copy()
        frame.calc = EMT()
        target = FrechetCellFilter(frame) if frame.info.get("relax_cell") else frame
        BFGS(target, logfile=None).run(fmax=0.01, steps=300)
        frame.info["REF_energy"] = float(frame.get_potential_energy())
        frame.calc = None
        labelled.append(frame)
    reference = surface_energy.fit_reference(labelled, kwargs)
    atoms.info["qoi_surface_energy"] = [
        make_record(reference, source="dft", level=_PBE)
    ]

    summary = _run(tmp_path, cfg, [atoms], results=_results(tmp_path, best="1.2"))
    (comparison,) = summary["structures"]["Pd_init_MP_0"]["comparison"][
        "surface_energy"
    ]
    keys = comparison["keys"]
    facets = [k for k in keys if k.startswith("surface_energy_J_m2[")]
    assert len(facets) == 3
    for key in facets:
        assert keys[key]["relative_error"] == pytest.approx(0.2, abs=0.01)
    assert keys["n_wulff_facets"]["error"] == 0
    assert (
        tmp_path / "out" / "plots" / "best" / "surface_energy_wulff_Pd_init_MP_0.png"
    ).is_file()
