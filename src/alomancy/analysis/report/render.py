"""Render a loop's stats, sections and findings as Markdown. Plot paths are
written relative to the report file (``plots/<name>.png``)."""

from pathlib import Path

from alomancy.analysis.report.plots import (
    PERCENT_ENERGY_FLOOR,
    PERCENT_FORCE_FLOOR,
    STATUS_COLORS,
    STATUS_LABELS,
)
from alomancy.analysis.report.rules import Finding
from alomancy.analysis.report.sections import Section, _fmt

_ICONS = {"error": "✖", "warning": "⚠", "info": "💡"}

# Caption of the loop's added-structures GIF; true for every workflow. It
# shows the DFT results as returned, before curation and the training
# filters (a single point keeps its input geometry).
ADDED_STRUCTURES_TITLE = "Structures evaluated with DFT this loop (final geometries)"

# Short descriptions for the event table; unknown codes show as-is.
EVENT_DESCRIPTIONS = {
    "jobs_started": "remote jobs started",
    "job_failed": "remote job failed",
    "job_died": "remote job died (killed / lost)",
    "job_resumed": "transient remote error, polling resumed",
    "ssh_auth_lost": "ssh login lost (waited for a new login)",
    "job_resubmitted": "died job resubmitted",
    "no_loops_to_run": "nothing to run: num_of_al_loops already reached",
    "md_no_steps": "MD runs replaced (no MD step)",
    "md_unfinished": "MD runs still failing after replacement",
    "md_volume_expanded": "MD runs cut after expanding past max_volume_ratio",
    "md_summary": "MD summary",
    "ezga_summary": "EZGA summary",
    "ezga_restarted": "unfinished EZGA search moved aside and restarted",
    "ezga_few_structures_configured": "EZGA makes under 2x to-generate (config)",
    "ezga_atom_range_seeds_only": "atom_number_range only filters EZGA seeds (HiSE)",
    "short_bond_excluded": "structures dropped for a short bond",
    "blown_up_excluded": "blown-up cells kept from DFT (volume >> vdW volume)",
    "dft_inputs_changed": "DFT restart found results for structures no longer listed",
    "too_many_atoms_for_method": "structures above the evaluator method's atom cap",
    "level_of_theory_mismatch": "database labels from another level of theory",
    "level_of_theory_unknown": "database labels with no recorded level of theory",
    "aims_stack_limit": "FHI-aims HPC profile without ulimit -s",
    "aims_meta_gga_stress": "FHI-aims meta-GGA with analytical stress",
    "orca_method_unrecognised": "ORCA method not recognised (no atom cap applied)",
    "numerical_gradients": "evaluator method without analytic gradients",
    "init_density_too_low": "initialization densities the blown-up filter drops",
    "init_density_too_high": "initialization densities tighter than any solid",
    "quality_filtered": "train/test quality filter passes",
    "redundancy_flagged": "redundancy removal passes",
    "redundancy_cap_hit": "redundancy removal skipped (would flag too many)",
    "selection_redundant_replaced": "redundant picks replaced before DFT",
    "selection_redundant_shortfall": "too few non-redundant candidates",
    "config_key_ignored": "config keys no longer read (ignored)",
    "database_recovered": "database restored after being replaced on disk",
    "fit_retry": "model fits retried",
    "fit_retry_skipped": "model fits not retried (all failed the same way)",
    "few_target_structures": "few structures for the test set",
    "initialization_needs_unmet": "initialisation needs never met (not retried)",
    "initialization_stage_started": "initialisation stage started",
    "initialization_stage_done": "initialisation stage stored",
    "initialization_parent_failed": "target structures without DFT: nothing derived",
    "surface_bulk_hull_unknown": "MP compounds without energy above hull: no surfaces",
    "surface_slab_too_large": "slabs over surface_kwargs.max_num_of_atoms, left out",
    "initial_surface_energies_failed": "initial DFT surface energies not written",
    "surface_energy_no_elemental_reference": "binaries without elemental bulks: stoichiometric surface energies only",
    "fit_missing": "model fits missing after retry",
    "dft_retry": "DFT structures retried after a transient failure",
    "dft_failures": "DFT structures without a result (by class)",
    "prediction_retry": "committee prediction jobs retried",
    "prediction_retry_skipped": (
        "committee prediction jobs not retried (all failed the same way)"
    ),
    "prediction_missing": "committee members left out after a failed prediction",
    "fewer_candidates": "fewer candidates than requested",
    "predictions_unreadable": "prediction files with unreadable structures",
    "predictions_recovered": "model energies recovered from pre-1.0.2 files",
    "config_key_misplaced": "config keys in the wrong block (ignored)",
    "fit_not_evaluated": "fits that finished without an evaluation",
    "config_key_unused": "settings for modules this run doesn't use",
    "config_key_unrecognised": "unrecognised config keys (ignored)",
    "few_candidates_generated": "fewer than 2x per-loop candidates generated",
    "few_candidates_configured": "to-generate below 2x per-loop (config)",
    "mlip_relax_fallback": "MLIP relaxation job failed (candidates unrelaxed)",
    "mlip_relax_dropped": "candidates dropped by MLIP relaxation",
    "job_still_queued": "jobs still queued after their time limit (waiting on)",
    "novelty_inexact": "novelty tolerance not exact",
    "novelty_selected": "novelty selection",
    "dft_summary": "DFT batch summary",
    "hpc_profile_extras_assumed": "HPC profiles without extras (taken as MACE)",
    "orphaned_jobs": "Previous-run jobs submitted again instead of reconnected",
}


def _mae_f(stats: dict, split: str = "test") -> float | None:
    errors = (stats.get("model") or {}).get("errors") or {}
    return (errors.get(split) or {}).get("mae_f")


def _mae_e_mev(stats: dict, split: str = "test") -> float | None:
    errors = (stats.get("model") or {}).get("errors") or {}
    value = (errors.get(split) or {}).get("mae_e_per_atom")
    return None if value is None else value * 1000


def _change(now: float | None, before: float | None) -> str:
    if now is None or before is None:
        return ""
    if before == 0:
        return f"{now - before:+.3g}"
    return f"{(now - before) / abs(before):+.0%}"


def _warnings(stats: dict) -> int:
    levels = stats["events"]["by_level"]
    return sum(levels.get(k, 0) for k in ("WARNING", "ERROR", "CRITICAL"))


# Kept upper case in image alt text built from a file name.
_ACRONYMS = {"md": "MD", "dft": "DFT", "mae": "MAE", "go": "GO"}


def _percent_error_lines(model: dict) -> list[str]:
    """The median relative error of the best model per split, and what the
    percentage-error plot leaves out."""
    parts = []
    for split, medians in (model.get("percent_error") or {}).items():
        values = ", ".join(
            f"{quantity} {medians[quantity]:.1f}%"
            for quantity in ("energy", "force")
            if quantity in medians
        )
        if values:
            parts.append(f"{split} {values}")
    lines = [f"Median relative error: {'; '.join(parts)}."] if parts else []
    if model.get("percent_error_formation", True):
        lines.append(
            f"Energies with |formation energy| < {PERCENT_ENERGY_FLOOR} eV/atom "
            f"and atoms with |F| < {PERCENT_FORCE_FLOOR} eV/Å are left out; force "
            "error is |ΔF|/|F| per atom."
        )
    else:
        lines.append(
            "No relative energy error: there is no isolated-atom energy for every "
            f"element, so no formation energies. Atoms with |F| < "
            f"{PERCENT_FORCE_FLOOR} eV/Å are left out; force error is |ΔF|/|F| "
            "per atom."
        )
    return lines


def _image(path: Path, alt: str | None = None) -> str:
    if not alt:
        words = path.stem.replace("_", " ").capitalize().split()
        alt = " ".join(_ACRONYMS.get(w.lower(), w) for w in words)
    return f"![{alt}](plots/{path.name})"


def _headline(stats: dict, previous: dict | None) -> list[str]:
    totals = stats["dataset"]["totals"]
    rows = [
        (
            "Best model test force MAE (eV/Å)",
            _mae_f(stats),
            _mae_f(previous) if previous else None,
        ),
        (
            "Best model test energy MAE (meV/atom)",
            _mae_e_mev(stats),
            _mae_e_mev(previous) if previous else None,
        ),
        (
            "Training structures",
            totals.get("train"),
            (previous or {}).get("dataset", {}).get("totals", {}).get("train"),
        ),
        (
            "Test structures",
            totals.get("test"),
            (previous or {}).get("dataset", {}).get("totals", {}).get("test"),
        ),
        (
            "New structures this loop",
            sum(stats["dataset"]["new_this_loop"].values()),
            sum((previous or {}).get("dataset", {}).get("new_this_loop", {}).values())
            if previous
            else None,
        ),
        (
            "Warnings / errors logged",
            _warnings(stats),
            _warnings(previous) if previous else None,
        ),
    ]
    prev_name = f"loop {previous['loop']}" if previous else "previous"
    lines = [
        f"| | {prev_name} | loop {stats['loop']} | change |",
        "|---|---:|---:|---:|",
    ]
    for label, now, before in rows:
        lines.append(
            f"| {label} | {_fmt(before)} | {_fmt(now)} | {_change(now, before)} |"
        )
    model = stats.get("model") or {}
    if model.get("best_fit_idx") is not None:
        lines.append("")
        lines.append(
            f"Best model: fit_{model['best_fit_idx']} of {model.get('n_fits')} "
            f"(chosen on the `{model.get('selected_on_split')}` split)."
        )
    return lines


def _trends(all_stats: list[dict]) -> list[str]:
    lines = [
        "| loop | test F-MAE (eV/Å) | train | new | DFT returned | DFT failed | GO converged | new redundant | warnings |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in all_stats:
        dft = s["dft"]
        go = (
            f"{(dft['n_go'] - dft['go_not_converged']) / dft['n_go']:.0%}"
            if dft.get("n_go")
            else "n/a"
        )
        submitted = dft.get("submitted")
        returned = (
            f"{dft['returned']}/{submitted}" if submitted else str(dft["returned"])
        )
        new = s["dataset"]["new_this_loop"]
        failures = dft.get("failures")
        failed = (
            f"{failures.get('failed', 0)}"
            + (
                f" ({_failure_counts({'by_class': failures.get('by_class')})})"
                if failures.get("failed")
                else ""
            )
            if failures
            else "n/a"
        )
        lines.append(
            f"| {s['loop']} | {_fmt(_mae_f(s))} | {s['dataset']['totals'].get('train', 0)} "
            f"| {sum(new.values())} | {returned} | {failed} | {go} "
            f"| {new.get('redundant', 0)} | {_warnings(s)} |"
        )
    return lines


def _dataset(stats: dict) -> list[str]:
    dataset = stats["dataset"]
    statuses = [s for s in STATUS_COLORS if s in dataset["totals"]]
    lines = [
        "| config_type | "
        + " | ".join(STATUS_LABELS[s] for s in statuses)
        + " | total |",
        "|---|" + "---:|" * (len(statuses) + 1),
    ]
    for config_type, counts in dataset["composition"].items():
        cells = " | ".join(str(counts.get(s, 0)) for s in statuses)
        lines.append(f"| {config_type} | {cells} | {sum(counts.values())} |")
    total_cells = " | ".join(f"**{dataset['totals'].get(s, 0)}**" for s in statuses)
    lines.append(f"| **all** | {total_cells} | **{sum(dataset['totals'].values())}** |")
    lines.append("")
    new = dataset["new_this_loop"]
    lines.append(
        f"- Redundancy removal: {dataset['redundant_total']} structure(s) flagged in "
        f"total, {new.get('redundant', 0)} of this loop's {sum(new.values())} new."
    )
    initial = dataset.get("initial_frames_this_loop") or {}
    if initial:
        used = initial.get("train", 0) + initial.get("test", 0)
        lines.append(
            f"- DFT geometry-optimisation starting frames: {sum(initial.values())} "
            f"stored this loop, {used} used (the rest excluded by the "
            "train/test filters or redundancy removal)."
        )
    if dataset["quality_filter_reasons"]:
        reasons = ", ".join(
            f"{k}: {v}" for k, v in dataset["quality_filter_reasons"].items()
        )
        lines.append(f"- Quality filters: {reasons}.")
    return lines


def _redundancy(stats: dict, core_plots: dict) -> list[str]:
    """What redundancy removal's tolerance probe shows, with this loop's
    numbers and plot; nothing for loops that saved no probe."""
    probe = stats.get("redundancy_probe")
    if not probe:
        return []
    descriptor = probe.get("descriptor") or {}
    key = descriptor.get("key", "char_vec_128")
    dimensions = descriptor.get("dimensions", 128)
    lines = [
        "### Redundancy removal",
        "",
        "Redundancy removal flags near-duplicate training structures, so the "
        f"model isn't trained on many copies of the same geometry. Each structure "
        f"is described by `{key}`: all of its interatomic distances, sorted and "
        f"resampled to {dimensions} values "
        "(`global_descriptor/atomic_distance_descriptor.make_char_vec`). Two "
        "structures count as duplicates when the Euclidean distance between "
        "their descriptors is below a tolerance: in database order, each "
        "structure still in the training set is kept unless it is within the "
        "tolerance of one already kept. The plot sweeps that tolerance and counts "
        "how many structures are kept at each value. **We are looking for "
        "plateaus** (shaded): ranges where the count doesn't change, so the "
        "result doesn't depend on the exact tolerance. The orange line (right "
        "axis) is the number of structures removed between consecutive tolerance "
        "steps, the gradient of the count: zero on a plateau. The start of the "
        "lowest plateau at least `general.redundancy_kwargs.min_plateau_width` "
        "of the swept range wide is used (dashed line). Nothing is flagged when "
        "no plateau qualifies, or when it would flag more than "
        "`max_flagged_fraction` of the structures; "
        "`general.redundancy_kwargs.tolerance` sets the tolerance directly.",
        "",
    ]
    n = probe.get("n_structures")
    if probe.get("chosen_tolerance") is not None:
        lines.append(
            f"- This loop: {n:,} structures probed, tolerance "
            f"{probe['chosen_tolerance']:.4f}, {probe.get('n_flagged', 0):,} flagged "
            f"as duplicates ({len(probe.get('plateaus') or [])} plateau(s) found)."
        )
    elif probe.get("outcome") == "cap_exceeded":
        cap = (probe.get("settings") or {}).get("max_flagged_fraction")
        lines.append(
            f"- This loop: {n:,} structures probed; the lowest plateau would flag "
            f"more than {cap:.0%} of them, so nothing was flagged."
            if cap is not None
            else f"- This loop: {n:,} structures probed; the lowest plateau would "
            "flag too many, so nothing was flagged."
        )
    else:
        lines.append(
            f"- This loop: {n:,} structures probed; no plateau, nothing flagged."
        )
    lines.append("")
    if "redundancy" in core_plots:
        lines += [_image(core_plots["redundancy"], "Redundancy tolerance probe"), ""]
    return lines


def _failure_counts(failures: dict) -> str:
    """'2 srun, 1 SCF not converged (3 retried, 2 recovered)', or '' when
    nothing failed."""
    from alomancy.high_accuracy_evaluation.failures import LABELS

    counts = ", ".join(
        f"{n} {LABELS.get(c, c)}" for c, n in (failures.get("by_class") or {}).items()
    )
    retried = failures.get("retried") or 0
    if retried:
        retry = f"{retried} retried, {failures.get('recovered') or 0} recovered"
        counts = f"{counts} ({retry})" if counts else f"none after a retry ({retry})"
    return counts


def _dft(stats: dict) -> list[str]:
    dft = stats["dft"]
    if not dft["returned"] and not dft.get("submitted"):
        return ["No DFT this loop."]
    submitted = dft.get("submitted")
    lines = [
        f"- Structures: {dft['returned']} returned"
        + (f" of {submitted} submitted" if submitted else "")
        + f" ({dft['n_go']} relaxed, {dft['n_sp']} single point)."
    ]
    failures = dft.get("failures")
    if failures:
        lines.append(f"- Failed: {_failure_counts(failures) or 'none'}.")
    if dft["n_go"]:
        steps = dft.get("go_steps")
        lines.append(
            f"- Geometry optimisation: {dft['n_go'] - dft['go_not_converged']}/{dft['n_go']} "
            f"reached the force ceiling ({_fmt(dft.get('force_ceiling'))} eV/Å)"
            + (
                f"; steps mean {steps['mean']:.1f}, median {steps['median']:.0f}, "
                f"max {steps['max']:.0f} of {dft.get('go_step_budget')} allowed."
                if steps
                else "; step counts not recorded."
            )
        )
    for kind, summary in (dft.get("wall_time_s") or {}).items():
        if summary:
            lines.append(
                f"- Average DFT time per {'relaxation' if kind == 'go' else 'single point'}: "
                f"{summary['mean'] / 60:.1f} min (median {summary['median'] / 60:.1f}, "
                f"max {summary['max'] / 60:.1f}; {summary['n']} "
                f"structure{'s' if summary['n'] != 1 else ''})."
            )
    if not dft.get("wall_time_s"):
        lines.append("- Per-structure DFT time not recorded for this loop.")
    if dft.get("max_force"):
        mf = dft["max_force"]
        lines.append(
            f"- Largest per-atom force after DFT: median {mf['median']:.2f}, "
            f"max {mf['max']:.2f} eV/Å."
        )
    timing = stats.get("timing")
    if timing and timing.get("high_accuracy_evaluation_s"):
        queued = timing.get("high_accuracy_evaluation_queue_s")
        lines.append(
            f"- DFT phase wall-clock: {timing['high_accuracy_evaluation_s'] / 3600:.1f} h"
            + (f" (mean queue time {queued / 60:.0f} min)" if queued else "")
            + "."
        )
    return lines


def _events(stats: dict) -> list[str]:
    events = stats["events"]
    if not events["by_event"] and not events["uncoded_warnings"]:
        return ["No warnings or coded events logged for this loop."]
    lines = []
    if events["by_event"]:
        lines += ["| event | meaning | count |", "|---|---|---:|"]
        for code, count in sorted(events["by_event"].items()):
            lines.append(f"| `{code}` | {EVENT_DESCRIPTIONS.get(code, '')} | {count} |")
    if events["uncoded_warnings"]:
        lines += ["", "Other warnings (most frequent first):", ""]
        for item in events["uncoded_warnings"]:
            lines.append(f"- ({item['count']}x) {item['message']}")
    return lines


def _findings(findings: list[Finding], notes: list[str]) -> list[str]:
    if not findings:
        lines = ["No issues detected."]
    else:
        lines = [
            f"- {_ICONS[f.severity]} **{f.trigger}**: {f.message}" for f in findings
        ]
    if notes:
        lines += ["", "<details><summary>Suggestions file notes</summary>", ""]
        lines += [f"- {n}" for n in notes]
        lines += ["", "</details>"]
    return lines


def _status(stats: dict, findings: list[Finding]) -> str:
    counts = {s: sum(1 for f in findings if f.severity == s) for s in _ICONS}
    parts = [
        f"{_ICONS[s]} {n} {s}{'s' if n != 1 else ''}" for s, n in counts.items() if n
    ]
    return (
        "**Status:** "
        + (" · ".join(parts) if parts else "✓ no issues")
        + (f" · {_warnings(stats)} warning(s) logged")
    )


def render_markdown(
    stats: dict,
    *,
    previous: dict | None,
    all_stats: list[dict],
    core_plots: dict[str, Path],
    sections: list[Section],
    findings: list[Finding],
    notes: list[str],
) -> str:
    modules = stats["modules"]
    out: list[str] = [
        f"# ALomancy report: {stats['base_name']}",
        "",
        f"Workflow `{stats['workflow']}` · trainer `{modules['trainer']}` · "
        f"generator `{modules['generator']}` · evaluator `{modules['evaluator']}` · "
        f"generated {stats['generated']}",
        "",
        _status(stats, findings),
        "",
        "## Headline",
        "",
        *_headline(stats, previous),
        "",
        "## Issues & suggestions",
        "",
        *_findings(findings, notes),
        "",
        "## Trends",
        "",
        *_trends(all_stats),
        "",
    ]
    for key, alt in (
        ("mae", "Best-model MAE per loop"),
        ("timing", "Time per phase and loop"),
    ):
        if key in core_plots:
            out += [_image(core_plots[key], alt), ""]
    out += ["## Best model", ""]
    if "parity" in core_plots:
        out += [_image(core_plots["parity"], "Best model parity"), ""]
        model = stats.get("model") or {}
        if "test" not in model.get("parity_splits", ["test"]):
            out += [
                f"No test-set predictions for fit_{model.get('best_fit_idx')}; "
                "the plot shows the training set only.",
                "",
            ]
        if "percent_error" in core_plots:
            out += [*_percent_error_lines(model), ""]
            out += [_image(core_plots["percent_error"], "Best model percentage error")]
            out += [""]
    else:
        out += ["No predictions stored for this loop's best model.", ""]
    out += ["## Training set", "", *_dataset(stats), ""]
    if "composition" in core_plots:
        out += [_image(core_plots["composition"], "Training set composition"), ""]
    out += _redundancy(stats, core_plots)
    out += ["## DFT", "", *_dft(stats), ""]
    if "added_structures" in core_plots:
        out += [
            f"**{ADDED_STRUCTURES_TITLE}**",
            "",
            _image(core_plots["added_structures"], ADDED_STRUCTURES_TITLE),
            "",
        ]
    for section in sections:
        out += [f"## {section.title}", ""]
        if section.lines:
            out += [*section.lines, ""]
        for plot in section.plots:
            out += [_image(plot), ""]
    out += ["## Warnings and events", "", *_events(stats), ""]
    return "\n".join(out)


def relink_for_latest(markdown: str, base_name: str) -> str:
    """The same report with plot links pointing at <base_name>/plots/, for
    results/reports/latest.md."""
    return markdown.replace("](plots/", f"]({base_name}/plots/")
