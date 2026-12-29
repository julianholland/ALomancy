"""Run the external property validation: every configured QoI on every
validated structure, with the best model and (committee_uncertainty) every
fit of its loop, compared with the structures' reference records.

Nothing here touches the database or submits anything: the workflow
passes the structures (structures.validation_structures) and the models
(models.validation_models) in. It runs as a remote job,
``run_external_property_validation_job``, on structure generation's HPC
profile, in the background of the loop (ActiveLearningWorkflow's
``_start_external_property_validation``); the models run on ``device``.

Output, in *out_dir*:

- ``external_property_validation_summary.json``: per structure, every
  model's raw results, the committee statistics, and the comparison of the
  best model with each reference record;
- ``external_property_validation_comparison.csv``: the comparisons as one
  row per (structure, test, model variant, reference, key);
- the plots of the best model's results.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from ase import Atoms

from alomancy.external_property_validation.config import (
    properties_for,
    resolve_device,
)
from alomancy.external_property_validation.dispersion import D3_SUFFIX, with_d3
from alomancy.external_property_validation.models import ValidationModel
from alomancy.external_property_validation.plots import plot_errors
from alomancy.external_property_validation.references import (
    comparable_records,
    compare,
)
from alomancy.external_property_validation.relaxation import relax_structure
from alomancy.external_property_validation.structures import (
    NAME_KEY,
    reference_records,
)
from alomancy.mlip.base import CalculatorSpec
from alomancy.registry import resolve

logger = logging.getLogger(__name__)

SUMMARY_FILE = "external_property_validation_summary.json"
COMPARISON_FILE = "external_property_validation_comparison.csv"
_BEST = "best"


def run_external_property_validation_job(
    cfg: dict,
    structures: list[Atoms],
    *,
    models: list[dict],
    trainer: str,
    training_config: dict,
    out_dir: str,
    seed: int,
    al_loop: int | None = None,
    plots: bool = True,
) -> dict:
    """The remote job: ``run_external_property_validation`` with the models
    given as ``{"label", "model_path", "is_best"}`` dicts (what
    ``models_for_job`` makes of ``validation_models``), on ``cfg["device"]``
    resolved on the node (``auto``: cuda if there is one). Writes everything
    to *out_dir*, the job's registered output, and returns the summary."""
    if not models:
        raise ValueError("external property validation job: no models given.")
    specs = [
        ValidationModel(
            label=m["label"],
            spec=CalculatorSpec(trainer, training_config, str(m["model_path"])),
            is_best=bool(m["is_best"]),
        )
        for m in models
    ]
    return run_external_property_validation(
        {**cfg, "device": resolve_device(cfg["device"])},
        structures,
        models=specs,
        out_dir=Path(out_dir),
        seed=seed,
        al_loop=al_loop,
        plots=plots,
    )


def models_for_job(models: list[ValidationModel]) -> list[dict]:
    """*models* as plain dicts for ``run_external_property_validation_job``
    (the remote side builds its own CalculatorSpecs)."""
    return [
        {"label": m.label, "model_path": m.spec.model_path, "is_best": m.is_best}
        for m in models
    ]


def run_external_property_validation(
    cfg: dict,
    structures: list[Atoms],
    *,
    models: list[ValidationModel],
    out_dir: Path,
    seed: int,
    al_loop: int | None = None,
    plots: bool = True,
) -> dict:
    """Run every test of *cfg* (the resolved
    general.external_property_validation) on *structures* and write the
    summary and the comparison table to *out_dir*, and with *plots* the
    best model's QoI plots (plots/<variant>/) and the error plots
    (plots/errors/, see plots.plot_errors).
    Returns the summary. A structure, model or test that fails is recorded
    with its error and never stops the others."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    by_name = {str(a.info[NAME_KEY]): a for a in structures}
    tests_by_structure = _tests_by_structure(cfg, structures)
    d3_tests = {
        name: [t for t in tests if _settings(cfg, by_name[name], t)["d3"]]
        for name, tests in tests_by_structure.items()
    }
    d3_tests = {name: tests for name, tests in d3_tests.items() if tests}

    per_model: dict[str, dict[str, dict]] = {}
    for model in models:
        per_model.update(
            _validate_model(model, by_name, tests_by_structure, d3_tests, cfg, seed)
        )

    summary: dict[str, Any] = {
        "al_loop": al_loop,
        "models": [model.label for model in models],
        "seed": seed,
        "structures": {},
    }
    missing: list[str] = []
    references = _combined_references(cfg, by_name, tests_by_structure)
    for name, test_names in tests_by_structure.items():
        atoms = by_name[name]
        entry = {
            "config_type": atoms.info.get("config_type"),
            "global_db_id": atoms.info.get("global_db_id"),
            "formula": atoms.get_chemical_formula(),
            "per_model": {
                label: results[name]
                for label, results in per_model.items()
                if name in results
            },
            "aggregate": {},
            "comparison": {},
        }
        variants = [_BEST, f"{_BEST}{D3_SUFFIX}"] if name in d3_tests else [_BEST]
        for variant in variants:
            entry["aggregate"][variant] = _aggregate(per_model, name, variant)
        for test_name in test_names:
            comparisons = _compare_test(
                references[name][test_name], test_name, entry, variants
            )
            entry["comparison"][test_name] = comparisons
            if not comparisons:
                missing.append(f"{name}:{test_name}")
        summary["structures"][name] = entry

    if missing:
        logger.warning(
            "external property validation: no reference to compare with for "
            "%d structure/test pair(s) (model values reported only): %s",
            len(missing),
            ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""),
            extra={
                "event": "external_property_validation_no_reference",
                "data": {"pairs": missing},
            },
        )

    _write_json(summary, out_dir / SUMMARY_FILE)
    table = comparison_table(summary)
    table.write_csv(out_dir / COMPARISON_FILE)
    if plots:
        for variant in {_BEST, f"{_BEST}{D3_SUFFIX}"} & set(per_model):
            _plot(
                per_model[variant],
                out_dir / "plots" / variant.replace("+", "_"),
                references,
                with_dispersion=variant.endswith(D3_SUFFIX),
            )
        try:
            plot_errors(table, out_dir / "plots" / "errors")
        except Exception as exc:
            logger.warning(
                "external property validation: error plots failed: %s",
                exc,
                extra={
                    "event": "external_property_validation_plot_failed",
                    "data": {"plot": "errors"},
                },
            )

    logger.info(
        "external property validation: %d model(s), %d structure(s) done in %.1f s",
        len(models),
        len(tests_by_structure),
        time.perf_counter() - started,
        extra={
            "event": "external_property_validation_done",
            "data": {
                "models": summary["models"],
                "structures": list(tests_by_structure),
                "out_dir": str(out_dir),
            },
        },
    )
    return summary


def comparison_table(summary: dict) -> pl.DataFrame:
    """One row per (structure, test, model variant, reference, key) of a
    summary's comparisons; list-valued keys (eigenvalues) give one row per
    element, ``key[i]``."""
    rows = []
    for name, entry in summary["structures"].items():
        for test_name, comparisons in entry["comparison"].items():
            for comparison in comparisons:
                for key, values in comparison["keys"].items():
                    model, reference = values["model"], values["reference"]
                    pairs = (
                        [
                            (f"{key}[{i}]", m, r)
                            for i, (m, r) in enumerate(
                                zip(model, reference, strict=True)
                            )
                        ]
                        if isinstance(model, list)
                        else [(key, model, reference)]
                    )
                    for row_key, m, r in pairs:
                        rows.append(
                            {
                                "structure": name,
                                "config_type": entry["config_type"],
                                "test": test_name,
                                "al_loop": summary.get("al_loop"),
                                "model": comparison["model"],
                                "source": comparison["source"],
                                "level_of_theory": comparison["level_of_theory"],
                                "key": row_key,
                                "model_value": float(m),
                                "reference_value": float(r),
                                "error": float(m) - float(r),
                                "relative_error": (float(m) - float(r)) / float(r)
                                if float(r)
                                else None,
                                "committee_std": values.get("committee_std")
                                if not isinstance(model, list)
                                else None,
                            }
                        )
    schema = {
        "structure": pl.String,
        "config_type": pl.String,
        "test": pl.String,
        "al_loop": pl.Int64,
        "model": pl.String,
        "source": pl.String,
        "level_of_theory": pl.String,
        "key": pl.String,
        "model_value": pl.Float64,
        "reference_value": pl.Float64,
        "error": pl.Float64,
        "relative_error": pl.Float64,
        "committee_std": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def _write_json(summary: dict, path: Path) -> None:
    """Write *summary* atomically: a crash never leaves half a JSON."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, path)


def _settings(cfg: dict, atoms: Atoms, test_name: str) -> dict:
    """The settings of *test_name* for *atoms*'s config_type."""
    settings: dict = properties_for(cfg, atoms.info.get("config_type"))[test_name]
    return settings


def _tests_by_structure(cfg: dict, structures: list[Atoms]) -> dict[str, list[str]]:
    """structure name -> the properties listed for its config_type
    (structures with none are left out)."""
    by_structure: dict[str, list[str]] = {}
    for atoms in structures:
        tests = list(properties_for(cfg, atoms.info.get("config_type")))
        if tests:
            by_structure[str(atoms.info[NAME_KEY])] = tests
    return by_structure


def _validate_model(
    model: ValidationModel,
    structures: dict[str, Atoms],
    tests_by_structure: dict[str, list[str]],
    d3_tests: dict[str, list[str]],
    cfg: dict,
    seed: int,
) -> dict[str, dict[str, dict]]:
    """Raw results of *model*, {label: {structure name: {"relaxed",
    "tests", "seconds"}}}; with *d3_tests* ({structure name: properties
    with d3}), also {label+D3: ...} for the model plus D3 on those. A structure that can't be
    relaxed gets {"relaxed": False, "tests": {}, "error"}; a failed test
    {"error": message}. Nothing is judged here."""
    logger.info(
        "external property validation: starting model %s",
        model.label,
        extra={
            "event": "external_property_validation_model_start",
            "data": {"model": model.label},
        },
    )
    calc = model.spec.build(cfg["device"])
    results: dict[str, dict[str, dict]] = {
        model.label: _validate_with(
            model.label, calc, structures, tests_by_structure, cfg, seed
        )
    }
    if d3_tests:
        label = f"{model.label}{D3_SUFFIX}"
        results[label] = _validate_with(
            label,
            with_d3(calc, cfg["d3_settings"], cfg["device"]),
            structures,
            d3_tests,
            cfg,
            seed,
        )
    return results


def _validate_with(
    label: str,
    calc: Any,
    structures: dict[str, Atoms],
    tests_by_structure: dict[str, list[str]],
    cfg: dict,
    seed: int,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for name, test_names in tests_by_structure.items():
        try:
            relaxed, converged = relax_structure(
                structures[name], calc, cfg["relaxation"], cell=True
            )
        except Exception as exc:
            logger.warning(
                "external property validation: model %s could not relax %s: %s",
                label,
                name,
                exc,
                extra={
                    "event": "external_property_validation_relax_failed",
                    "data": {"model": label, "structure": name},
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
                entry["tests"][test_name] = resolve(
                    "external_property_qoi", test_name
                ).run(
                    relaxed,
                    calc,
                    _settings(cfg, structures[name], test_name),
                    seed=seed,
                    relaxation=cfg["relaxation"],
                )
            except Exception as exc:
                logger.warning(
                    "external property validation: %s on %s failed for model %s: %s",
                    test_name,
                    name,
                    label,
                    exc,
                    extra={
                        "event": "external_property_validation_test_failed",
                        "data": {"model": label, "structure": name, "test": test_name},
                    },
                )
                entry["tests"][test_name] = {"error": str(exc)}
            entry["seconds"][test_name] = time.perf_counter() - start
        results[name] = entry
    for test_name in {t for tests in tests_by_structure.values() for t in tests}:
        _combine_model(results, test_name, structures, cfg)
    return results


def _combine_model(
    results: dict[str, dict], test_name: str, structures: dict[str, Atoms], cfg: dict
) -> None:
    """Run the QoI's ``combine`` (results that need other structures'
    results, e.g. surface_energy's elemental bulks) over one model's
    successful *test_name* results, in place."""
    combine = getattr(resolve("external_property_qoi", test_name), "combine", None)
    if combine is None:
        return
    done = {
        name: entry["tests"][test_name]
        for name, entry in results.items()
        if "error" not in entry["tests"].get(test_name, {"error": None})
    }
    if not done:
        return
    try:
        combined = combine(
            done, {name: _settings(cfg, structures[name], test_name) for name in done}
        )
    except Exception as exc:
        _combine_failed(test_name, exc)
        return
    for name, result in combined.items():
        results[name]["tests"][test_name] = result


def _combine_failed(test_name: str, exc: Exception) -> None:
    logger.warning(
        "external property validation: combining the %s results failed: %s",
        test_name,
        exc,
        extra={
            "event": "external_property_validation_test_failed",
            "data": {"test": test_name, "stage": "combine"},
        },
    )


def _combined_references(
    cfg: dict, by_name: dict[str, Atoms], tests_by_structure: dict[str, list[str]]
) -> dict[str, dict[str, list[dict]]]:
    """{structure name: {test: reference records}}, the records of a QoI
    with ``combine`` combined across the structures, per source and level of
    theory (a binary's surface energies need the elemental bulks' records
    of the same level)."""
    records = {
        name: {test: reference_records(by_name[name], test) for test in tests}
        for name, tests in tests_by_structure.items()
    }
    for test_name in {t for tests in tests_by_structure.values() for t in tests}:
        combine = getattr(resolve("external_property_qoi", test_name), "combine", None)
        if combine is None:
            continue
        groups: dict[tuple, dict[str, int]] = {}
        for name, tests in records.items():
            for i, record in enumerate(tests.get(test_name, [])):
                group = (record.get("source"), record.get("level_of_theory_id"))
                groups.setdefault(group, {})[name] = i
        for members in groups.values():
            try:
                combined = combine(
                    {name: records[name][test_name][i] for name, i in members.items()},
                    {
                        name: _settings(cfg, by_name[name], test_name)
                        for name in members
                    },
                )
            except Exception as exc:
                _combine_failed(test_name, exc)
                continue
            for name, i in members.items():
                records[name][test_name][i] = combined[name]
    return records


def _is_scalar(value: Any) -> bool:
    """A finite float (ints are counts such as n_atoms, bools flags: neither
    is aggregated)."""
    return isinstance(value, float) and bool(np.isfinite(value))


def _flatten(result: dict) -> dict:
    """*result* with each dict value's entries as ``key[sub]`` (the keys
    references.compare gives them)."""
    flat: dict = {}
    for key, value in result.items():
        if isinstance(value, dict):
            flat.update({f"{key}[{sub}]": v for sub, v in value.items()})
        else:
            flat[key] = value
    return flat


def _aggregate(per_model: dict, name: str, variant: str) -> dict:
    """{test: {key: {"best", "n", "mean", "std"}}}: the best model's value of
    every finite float result and the committee statistics over the fits
    (of the same variant: plain or +D3). mean/std need two fits."""
    suffix = variant.removeprefix(_BEST)
    fits = [
        label
        for label in per_model
        if label != variant
        and label.endswith(suffix)
        and (suffix or not label.endswith(D3_SUFFIX))
    ]
    best_entry = per_model.get(variant, {}).get(name)
    aggregate: dict = {}
    if not best_entry:
        return aggregate
    for test_name, best_result in best_entry["tests"].items():
        if "error" in best_result:
            continue
        for key, best_value in _flatten(best_result).items():
            if not _is_scalar(best_value):
                continue
            found = [
                _flatten(per_model[fit][name]["tests"].get(test_name, {})).get(key)
                for fit in fits
                if name in per_model[fit]
            ]
            values: list[float] = [
                v for v in found if isinstance(v, float) and _is_scalar(v)
            ]
            stats: dict[str, Any] = {"best": best_value, "n": len(values)}
            if len(values) >= 2:
                stats["mean"] = float(np.mean(values))
                stats["std"] = float(np.std(values, ddof=1))
            aggregate.setdefault(test_name, {})[key] = stats
    return aggregate


def _compare_test(
    records: list[dict], test_name: str, entry: dict, variants: list[str]
) -> list[dict]:
    """The best model (each variant) against every comparable reference
    record of *test_name* (*records*, combined where the QoI combines)."""
    compared_keys = resolve("external_property_qoi", test_name).compared_keys
    comparisons = []
    for variant in variants:
        result = entry["per_model"].get(variant, {}).get("tests", {}).get(test_name)
        if not result or "error" in result:
            continue
        for record in comparable_records(
            records, model_has_dispersion=variant.endswith(D3_SUFFIX)
        ):
            comparison = compare(
                result,
                record,
                compared_keys,
                entry["aggregate"].get(variant, {}).get(test_name),
            )
            if comparison["keys"]:
                comparisons.append({"model": variant, **comparison})
    return comparisons


def _plot(
    results: dict,
    out_dir: Path,
    references: dict[str, dict[str, list[dict]]],
    *,
    with_dispersion: bool,
) -> None:
    """Plots of one model's successful tests; a QoI with
    ``plot_with_references`` gets the comparable reference records too. A
    failing plot is logged."""
    for name, entry in results.items():
        for test_name, result in entry["tests"].items():
            if "error" in result:
                continue
            try:
                qoi = resolve("external_property_qoi", test_name)
                if getattr(qoi, "plot_with_references", False):
                    qoi.plot(
                        result,
                        out_dir,
                        references=comparable_records(
                            references.get(name, {}).get(test_name, []),
                            model_has_dispersion=with_dispersion,
                        ),
                    )
                else:
                    qoi.plot(result, out_dir)
            except Exception as exc:
                logger.warning(
                    "external property validation: plot of %s on %s failed: %s",
                    test_name,
                    name,
                    exc,
                    extra={
                        "event": "external_property_validation_plot_failed",
                        "data": {"structure": name, "test": test_name},
                    },
                )
