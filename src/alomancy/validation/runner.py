import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from alomancy.registry import resolve
from alomancy.validation.models import ValidationModel, validation_models
from alomancy.validation.structures import build_structure, relax_structure

logger = logging.getLogger(__name__)


def run_validation(
    cfg: dict,
    *,
    results_dir: Path,
    out_dir: Path,
    trainer: str,
    training_config: dict,
    seed: int,
    committee: bool,
) -> dict:
    """Run every validation test of *cfg* (the resolved validation section)
    on the best model and, if *committee*, on every fit of its loop.

    Writes out_dir/validation_summary.json and the plots of the best model;
    returns the summary. A structure, model or test that fails is recorded
    with its error and never stops the others."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    models = validation_models(
        Path(results_dir), trainer, training_config, committee=committee
    )
    structures = _build_structures(cfg, Path(results_dir) / "validation_cache")
    test_by_structure = _test_by_structure(cfg)

    per_model = {
        model.label: _validate_model(model, structures, test_by_structure, cfg, seed)
        for model in models
    }
    aggregate = _aggregate(per_model)

    summary: dict[str, Any] = {
        "models": [model.label for model in models],
        "seed": seed,
        "structures": {
            name: {
                "per_model": {
                    label: results[name]
                    for label, results in per_model.items()
                    if name in results
                },
                "aggregate": aggregate.get(name, {}),
            }
            for name in test_by_structure
        },
    }
    _write_summary(summary, out_dir / "validation_summary.json")
    _plot_best(per_model.get("best", {}), out_dir)

    logger.info(
        "validation: %d model(s), %d structure(s) done in %.1f s",
        len(models),
        len(test_by_structure),
        time.perf_counter() - started,
        extra={
            "event": "validation_done",
            "data": {
                "models": summary["models"],
                "structures": list(test_by_structure),
                "out_dir": str(out_dir),
            },
        },
    )
    return summary


def _write_summary(summary: dict, path: Path) -> None:
    """Write *summary* atomically: a crash never leaves half a JSON."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, path)


def _plot_best(best: dict, out_dir: Path) -> None:
    """Plots of the best model's successful tests (committee members are
    summarised by the aggregate, not plotted). A failing plot is logged."""
    for name, entry in best.items():
        for test_name, result in entry["tests"].items():
            if "error" in result:
                continue
            plot = getattr(resolve("validation_test", test_name), "plot", None)
            if plot is None:
                continue
            try:
                plot(result, out_dir)
            except Exception as exc:
                logger.warning(
                    "validation: plot of %s on %s failed: %s",
                    test_name,
                    name,
                    exc,
                    extra={
                        "event": "validation_plot_failed",
                        "data": {"structure": name, "test": test_name},
                    },
                )


def _build_structures(cfg: dict, cache_dir: Path) -> dict[str, Atoms | str]:
    """name -> Atoms, or name -> error message when it cant be built"""
    structures: dict[str, Atoms | str] = {}
    for spec in cfg["structures"]:
        try:
            structures[spec["name"]] = build_structure(spec, cache_dir=cache_dir)
        except Exception as exc:
            logger.warning(
                "validation: could not build structure %s: %s",
                spec["name"],
                exc,
                extra={
                    "event": "validation_structure_failed",
                    "data": {"structure": spec["name"]},
                },
            )
            structures[spec["name"]] = f"could not build: {exc}"
    return structures


def _test_by_structure(cfg: dict) -> dict[str, list[str]]:
    by_structure: dict[str, list[str]] = {
        spec["name"]: [] for spec in cfg["structures"]
    }
    for test_name, kwargs in cfg["test"].items():
        for structure_name in kwargs["structures"]:
            by_structure[structure_name].append(test_name)
    return {name: tests for name, tests in by_structure.items() if tests}


def _validate_model(
    model: ValidationModel,
    structures: dict[str, Atoms | str],
    test_by_structure: dict[str, list[str]],
    cfg: dict,
    seed: int,
) -> dict[str, dict]:
    """Raw results of *model*: structure name -> {"relaxed", "tests",
    "seconds"} (or {"relaxed": False, "tests": {}, "error"} when the
    structure could not be built or relaxed). Each test result is what its
    run() returns, or {"error": message} when it failed. Nothing is judged
    here: references and committee spread come later."""
    logger.info(
        "validation: starting model %s",
        model.label,
        extra={"event": "validation_model_start", "data": {"model": model.label}},
    )
    calc = model.spec.build(cfg["device"])
    results: dict[str, dict] = {}
    for name, test_names in test_by_structure.items():
        atoms = structures[name]
        if isinstance(atoms, str):
            results[name] = {"relaxed": False, "tests": {}, "error": atoms}
            continue
        try:
            relaxed, converged = relax_structure(
                atoms, calc, cfg["relaxation"], cell=True
            )
        except Exception as exc:
            logger.warning(
                "validation: model %s could not relax %s: %s",
                model.label,
                name,
                exc,
                extra={
                    "event": "validation_relax_failed",
                    "data": {"model": model.label, "structure": name},
                },
            )
            results[name] = {
                "relaxed": False,
                "tests": {},
                "error": f"relaxation failed: {exc}",
            }
            continue

        entry: dict[str, Any] = {"relaxed": converged, "tests": {}, "seconds": {}}
        for test_name in test_names:
            start = time.perf_counter()
            try:
                entry["tests"][test_name] = resolve("validation_test", test_name).run(
                    relaxed, calc, cfg["test"][test_name], seed=seed
                )
            except Exception as exc:
                logger.warning(
                    "validation: %s on %s failed for model %s: %s",
                    test_name,
                    name,
                    model.label,
                    exc,
                    extra={
                        "event": "validation_test_failed",
                        "data": {
                            "model": model.label,
                            "structure": name,
                            "test": test_name,
                        },
                    },
                )
                entry["tests"][test_name] = {"error": str(exc)}
            entry["seconds"][test_name] = time.perf_counter() - start
        results[name] = entry
    del calc
    return results


def _is_scalar(value: Any) -> bool:
    """aggregate finite values (bool is an int and counting
    n_atoms which is an int can collide)"""
    return isinstance(value, float) and bool(np.isfinite(value))


def _aggregate(per_model: dict) -> dict:
    fits = [label for label in per_model if label != "best"]
    aggregate: dict = {}
    for structure, best_entry in per_model.get("best", {}).items():
        for test_name, best_result in best_entry["tests"].items():
            if "error" in best_result:
                continue
            for key, best_value in best_result.items():
                if not _is_scalar(best_value):
                    continue
                values = [
                    per_model[fit][structure]["tests"].get(test_name, {}).get(key)
                    for fit in fits
                    if structure in per_model[fit]
                ]
                values = [v for v in values if _is_scalar(v)]
                stats = {"best": best_value, "n": len(values)}
                if len(values) >= 2:
                    stats["mean"] = float(np.mean(values))
                    stats["std"] = float(np.std(values, ddof=1))
                aggregate.setdefault(structure, {}).setdefault(test_name, {})[key] = (
                    stats
                )
    return aggregate
