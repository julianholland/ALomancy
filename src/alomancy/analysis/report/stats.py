"""Collect one AL loop's statistics into a plain, JSON-safe dict (saved as
report.json). Triggers, the trends table and ``alomancy report`` all read
these dicts, so everything here is a number, string, list or dict.

Sources: the GlobalDatabase (composition, redundancy, quality filters), the
loop's high_accuracy_eval_results.xyz (per-structure DFT data), each fit's
evaluation_metrics.json (model errors), alomancy.log (phase timings, via
parse_timing_log) and events.jsonl (warnings and coded events, see
utils/logging_config.JsonlEventHandler).
"""

import json
import logging
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read

from alomancy.analysis.report.current_events import current_events
from alomancy.utils.logging_config import EVENTS_FILENAME, read_events

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


def load_dft_results(base_name: str) -> list[Atoms]:
    """This loop's DFT-labelled structures ([] if the loop has none yet)."""
    path = Path("results", base_name, "high_accuracy_eval_results.xyz")
    if not path.exists():
        return []
    try:
        return list(read(path, ":", format="extxyz"))
    except Exception as exc:
        logger.warning("Could not read %s for the loop report: %s", path, exc)
        return []


def _summary(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
    }


def _max_force(atoms: Atoms) -> float | None:
    forces = atoms.arrays.get("REF_forces")
    if forces is None:
        return None
    return float(np.linalg.norm(np.asarray(forces), axis=1).max())


REDUNDANCY_PROBE_FILENAME = "redundancy_probe.json"


def read_redundancy_probe(base_name: str) -> dict[str, Any] | None:
    """The loop's saved redundancy tolerance probe (utils/remove_redundancy
    .probe_redundancy_tolerance), or None if this loop didn't save one."""
    path = Path("results", base_name, REDUNDANCY_PROBE_FILENAME)
    if not path.exists():
        return None
    try:
        return dict(json.loads(path.read_text()))
    except (OSError, ValueError) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None


def _redundancy_probe_stats(base_name: str) -> dict[str, Any] | None:
    """The probe's outcome, without the sweep itself (that only feeds the
    plot)."""
    record = read_redundancy_probe(base_name)
    if record is None:
        return None
    return {
        key: record.get(key)
        for key in (
            "n_structures",
            "n_flagged",
            "chosen_tolerance",
            "outcome",
            "plateaus",
            "settings",
            "descriptor",
        )
    }


def _model_stats(base_name: str) -> dict[str, Any] | None:
    """The loop's best fit (rank_committee, as for MD) and its per-split
    errors from evaluation_metrics.json."""
    from alomancy.mlip.evaluation import rank_committee

    committee_dir = Path("results", base_name, "training")
    fit_dirs = {
        int(p.parent.name.rsplit("_", 1)[1]): p.parent
        for p in committee_dir.glob("fit_*/evaluation_metrics.json")
    }
    if not fit_dirs:
        return None
    n_fits = len(list(committee_dir.glob("fit_*")))
    try:
        best_fit, _, split_used = rank_committee(fit_dirs, label=base_name)
    except (RuntimeError, ValueError, KeyError) as exc:
        logger.warning("Loop report: no best model for %s: %s", base_name, exc)
        return {"n_fits": n_fits, "n_fits_evaluated": len(fit_dirs)}
    record = json.loads((fit_dirs[best_fit] / "evaluation_metrics.json").read_text())
    errors = {}
    for split, result in record.get("splits", {}).items():
        if result.get("complete"):
            errors[split] = {
                k: result[k]
                for k in ("n_structures", "mae_e_per_atom", "mae_f", "mae_stress")
                if k in result
            }
    return {
        "best_fit_idx": best_fit,
        "selected_on_split": split_used,
        "n_fits": n_fits,
        "n_fits_evaluated": len(fit_dirs),
        "errors": errors,
    }


def _dataset_stats(db: Any, loop: int) -> dict[str, Any]:
    """Composition by config_type and status, plus what redundancy removal
    and the quality filters took out. Flags are the database's current
    ones; structures from later loops (al_loop > loop) are left out so a
    regenerated report for an old loop counts only what existed then."""
    composition: dict[str, Counter] = defaultdict(Counter)
    reasons: Counter = Counter()
    new: Counter = Counter()
    new_reasons: Counter = Counter()
    # GO starting frames (geometry_initial) are counted on their own: they
    # are mostly high-force by design and would skew the new-structure
    # filter statistics.
    initial: Counter = Counter()
    flagged_total = 0
    for container in db.partition.list_containers():
        meta = container.AtomPositionManager.metadata
        al_loop = meta.get("al_loop")
        if al_loop is not None and int(al_loop) > loop:
            continue
        this_loop = al_loop is not None and int(al_loop) == loop
        starting_frame = bool(meta.get("geometry_initial", False))
        if meta.get("is_duplicate", False):
            status = "redundant"
            flagged_total += 1
        elif meta.get("is_quality_filtered", False):
            status = "quality_filtered"
            for reason in meta.get("quality_filter_reasons") or []:
                reasons[reason] += 1
                if this_loop and not starting_frame:
                    new_reasons[reason] += 1
        else:
            status = meta.get("split") or "unsplit"
        composition[meta.get("config_type", "unknown")][status] += 1
        if this_loop:
            (initial if starting_frame else new)[status] += 1
    totals: Counter = Counter()
    for counts in composition.values():
        totals.update(counts)
    return {
        "composition": {k: dict(v) for k, v in sorted(composition.items())},
        "totals": dict(totals),
        "quality_filter_reasons": dict(reasons),
        "redundant_total": flagged_total,
        "new_this_loop": dict(new),
        "new_quality_filter_reasons": dict(new_reasons),
        "initial_frames_this_loop": dict(initial),
    }


def _dft_stats(base_name: str, events: dict, force_ceiling: float | None) -> dict:
    results = load_dft_results(base_name)
    summaries = events["data"].get("dft_summary") or []
    submitted = summaries[-1].get("submitted") if summaries else None
    # The DFT orchestrator's triage (high_accuracy_evaluation/failures.py):
    # failures by class after its one retry of transient ones.
    triages = events["data"].get("dft_failures") or []
    go = [a for a in results if "geometry_converged" in a.info]
    steps = [int(a.info["geometry_steps"]) for a in go if "geometry_steps" in a.info]
    budgets = [
        int(a.info["geometry_max_steps"]) for a in go if "geometry_max_steps" in a.info
    ]
    by_type: dict[str, list[float]] = defaultdict(list)
    for a in results:
        if "dft_wall_time_s" in a.info:
            kind = "go" if "geometry_converged" in a.info else "sp"
            by_type[kind].append(float(a.info["dft_wall_time_s"]))
    forces = [f for f in (_max_force(a) for a in results) if f is not None]
    return {
        "submitted": submitted,
        "returned": len(results),
        "n_go": len(go),
        "n_sp": len(results) - len(go),
        "go_not_converged": sum(1 for a in go if not a.info["geometry_converged"]),
        "go_steps": _summary(steps),
        "go_step_budget": max(budgets) if budgets else None,
        "wall_time_s": {k: _summary(v) for k, v in by_type.items()},
        "max_force": _summary(forces),
        "force_ceiling": force_ceiling,
        "failures": triages[-1] if triages else None,
    }


def _operator_counts(structures: list[Atoms], names: list[str]) -> dict[str, float]:
    """How many of *structures* each EZGA operator produced: crossover, or
    each mutation in ezga_mutation_list (indices into mutation_funcs).
    Each structure counts once in total: a child of k mutations gives 1/k
    to each, so the counts sum to the number of structures (the stacked
    bars match the totals above them). Structures from before
    ezga_mutation_list was recorded count as "mutation"."""
    counts: defaultdict[str, float] = defaultdict(float)
    for atoms in structures:
        operation = atoms.info.get("ezga_operation")
        if operation is None:
            continue
        mutations = np.atleast_1d(atoms.info.get("ezga_mutation_list", []))
        if operation == "crossover" or not mutations.size:
            counts[operation] += 1
            continue
        share = 1.0 / mutations.size
        for i in mutations:
            i = int(i)
            counts[names[i] if 0 <= i < len(names) else f"mut_{i}"] += share
    return dict(counts)


def _offspring_key(atoms: Atoms) -> tuple[int, float] | None:
    """(generation, model energy): what a high-SD structure shares with its
    entry in EZGA's database."""
    energy = atoms.info.get("ezga_energy")
    if energy is None or "ezga_generation" not in atoms.info:
        return None
    return int(atoms.info["ezga_generation"]), round(float(energy), 6)


def _seed_types(db: Any) -> dict[int, str]:
    """global_db_id -> config_type of every structure in the database, to
    name the seed an EZGA structure descends from. Two metadata columns
    read straight from sage_lib's index (Partition.get_all_metadata, one
    SQL query each, ordered by object id), without building any
    structures."""
    ids = db.partition.get_all_metadata("global_db_id")
    config_types = db.partition.get_all_metadata("config_type")
    return {
        int(db_id): str(config_type) if config_type is not None else "unknown"
        for db_id, config_type in zip(ids, config_types, strict=True)
        if db_id is not None
    }


def _ezga_duplicates(logger_dir: Path) -> dict[int, int]:
    """Duplicates EZGA filtered out per generation (hash collisions with a
    structure it already had, every operator). Its logger/gen_*_full.json
    hold running totals: a generation's count is the difference from the
    previous file."""
    totals = {}
    for path in logger_dir.glob("gen_*_full.json"):
        record = json.loads(path.read_text())
        variation = record.get("variation_stats") or {}
        totals[int(record["generation"])] = sum(
            variation.get("mutation_hashcolition_counts") or []
        ) + sum(variation.get("crossover_hashcolition_counts") or [])
    duplicates, previous = {}, 0
    for generation in sorted(totals):
        duplicates[generation] = int(totals[generation] - previous)
        previous = totals[generation]
    return duplicates


def _ezga_generation_stats(
    base_name: str, mutation_funcs: list, db: Any
) -> dict | None:
    """EZGA's run per generation (structures generated, duplicates filtered,
    operators applied) and the structures selected for DFT (high_sd_structures.xyz) by the
    config_type of their seed. None when the loop didn't use EZGA or hasn't
    reached selection; never raises."""
    from alomancy.structure_generation.ezga.generate_structures import read_offspring

    path = Path("results", base_name, "structure_generation")
    db_path = path / "ezga" / "db"
    selected_path = path / "high_sd_structures.xyz"
    if not (db_path.exists() and selected_path.exists()):
        return None
    try:
        offspring = read_offspring(db_path)
        high_sd = read(selected_path, ":")
        duplicates = _ezga_duplicates(path / "ezga" / "logger")
        seed_types = _seed_types(db)
    except Exception as exc:
        logger.warning(
            "Loop report: could not read EZGA output for %s: %s", base_name, exc
        )
        return None
    if not offspring:
        return None
    names = [
        str(m.get("type") or m.get("factory") or m).rsplit(".", 1)[-1]
        if isinstance(m, dict)
        else str(m).rsplit(".", 1)[-1]
        for m in mutation_funcs
    ]

    by_generation: dict[int, list[Atoms]] = defaultdict(list)
    for atoms in offspring:
        by_generation[atoms.info["ezga_generation"]].append(atoms)
    # high_sd_structures.xyz may lack the mutations and the seed (written
    # before they were recorded): take them from the database entry.
    lookup = {_offspring_key(a): a for a in offspring}
    selected = [lookup[k] for k in map(_offspring_key, high_sd) if k in lookup]
    by_seed: dict[str, list[Atoms]] = defaultdict(list)
    for atoms in selected:
        seed = atoms.info.get("ezga_seed_db_id")
        by_seed[seed_types.get(seed, "unknown")].append(atoms)

    return {
        "operator_names": [*names, "crossover"],
        "by_generation": {
            str(g): {
                "generated": len(s),
                "duplicates": duplicates.get(g),
                "operators": _operator_counts(s, names),
            }
            for g, s in sorted(by_generation.items())
        },
        "selected": len(selected),
        "selected_unmatched": len(high_sd) - len(selected),
        "operators": _operator_counts(selected, names),
        "generations_selected": sorted(
            int(a.info["ezga_generation"]) for a in selected
        ),
        "by_seed_type": {
            t: {"selected": len(s), "operators": _operator_counts(s, names)}
            for t, s in sorted(by_seed.items())
        },
    }


def _events_for_loop(log_file: str | None, loop: int) -> dict[str, Any]:
    events_path = (
        Path(log_file).with_name(EVENTS_FILENAME)
        if log_file
        else Path("results", EVENTS_FILENAME)
    )
    by_event: Counter = Counter()
    by_level: Counter = Counter()
    data: dict[str, list] = defaultdict(list)
    uncoded: Counter = Counter()
    # Only what still stands: a step's latest attempt, minus failures whose
    # retry succeeded (current_events.py).
    log_path = Path(log_file) if log_file else Path("results", "alomancy.log")
    for event in current_events(read_events(events_path), loop, log_path):
        by_level[event.get("level", "?")] += 1
        code = event.get("event")
        if code:
            by_event[code] += 1
            if event.get("data") is not None:
                data[code].append(event["data"])
        elif event.get("level") in ("WARNING", "ERROR", "CRITICAL"):
            uncoded[event.get("message", "")[:200]] += 1
    return {
        "by_event": dict(by_event),
        "by_level": dict(by_level),
        "data": dict(data),
        "uncoded_warnings": [
            {"message": m, "count": c} for m, c in uncoded.most_common(10)
        ],
    }


def _timing_for_loop(log_file: str | None, loop: int) -> dict[str, Any] | None:
    if not log_file or not Path(log_file).exists():
        return None
    from alomancy.analysis.timing_plots import parse_timing_log

    df = parse_timing_log(log_file)
    if df.is_empty():
        return None
    rows = df.filter(df["loop"] == loop)
    if rows.is_empty():
        return None
    row = rows.row(0, named=True)
    return {
        k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()
    }


def collect_loop_stats(workflow: Any, loop: int) -> dict[str, Any]:
    """Everything the report needs for AL loop *loop* of *workflow*."""
    base_name = f"al_loop_{loop}"
    jobs = workflow.jobs_dict
    events = _events_for_loop(workflow.log_file, loop)
    generation = jobs.get("structure_generation", {})
    ezga = (
        _ezga_generation_stats(
            base_name,
            (generation.get("ezga_kwargs") or {}).get("mutation_funcs") or [],
            workflow.db,
        )
        if generation.get("generator") == "ezga"
        else None
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "loop": loop,
        "base_name": base_name,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "workflow": workflow.NAME,
        "seed": workflow.seed,
        "modules": {
            "trainer": jobs.get("training", {}).get("trainer", "mace"),
            "generator": jobs.get("structure_generation", {}).get("generator", "md"),
            "evaluator": jobs.get("high_accuracy_evaluation", {}).get(
                "evaluator", "qe"
            ),
        },
        "num_of_structures_per_loop": workflow.num_of_structures_per_loop,
        "num_of_structures_to_generate": jobs.get("structure_generation", {}).get(
            "num_of_structures_to_generate"
        ),
        "train_filter": workflow.train_filter,
        "model": _model_stats(base_name),
        "dataset": _dataset_stats(workflow.db, loop),
        "redundancy_probe": _redundancy_probe_stats(base_name),
        "dft": _dft_stats(base_name, events, workflow.force_ceiling),
        "ezga": ezga,
        "timing": _timing_for_loop(workflow.log_file, loop),
        "events": events,
    }


def save_stats(stats: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2, default=str) + "\n")


def load_all_stats(reports_dir: Path) -> list[dict]:
    """Every saved report.json under *reports_dir*, ordered by loop."""
    stats = []
    for path in reports_dir.glob("al_loop_*/report.json"):
        try:
            stats.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable %s: %s", path, exc)
    return sorted(stats, key=lambda s: s.get("loop", 0))
