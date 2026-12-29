"""Generic name -> module dispatch for ALomancy's pluggable module categories.

One shared mechanism used identically for every category: MLIP trainer, structure
generator, DFT evaluator, initialiser, and any future category (e.g. a
domain-classification module) that wants the same name -> entry-points
dispatch for free.

Registration is added incrementally as each module lands (see
docs/refactor plan) -- ``register()`` never imports anything, so recording
a name before its target module exists is harmless as long as nothing
calls ``resolve()`` for it yet.
"""

import importlib
import logging
from types import SimpleNamespace

logger = logging.getLogger(__name__)

_REGISTRY: dict[str, dict[str, dict]] = {}


# Entry points every module of a category must name: shared code calls them
# unconditionally. Checked at registration, so a plugin missing one fails
# with its name, not an AttributeError deep in a run. (Optional ones, e.g.
# validate_kwargs and report_section, are looked up with getattr.)
REQUIRED_ENTRY_POINTS: dict[str, tuple[str, ...]] = {
    "dft_evaluator": (
        "sp",
        "go",
        "max_output_dir_len",
        "supports_periodic",
        "supports_non_periodic",
        "max_num_of_atoms",
        "level_of_theory",
        "resolve_effective_kwargs",
    ),
    "external_property_qoi": (
        "run",
        "plot",
        "reference_frames",
        "fit_reference",
        "compared_keys",
    ),
}


def register(category: str, name: str, module: str, **entry_points: str) -> None:
    """Record a name -> (module path, entry-point attribute names) mapping.

    Registration is purely string bookkeeping -- it never imports `module`,
    so registering every known backend across all categories costs nothing
    at package-import time (heavy deps like torch/mace/lammps stay lazy,
    only ever imported inside ``resolve()``).

    Calling this twice for the same (category, name) overwrites the earlier
    entry -- deliberate, so a later registration (e.g. from an optional
    plugin package) can override a default without needing a separate API.
    """
    missing = [
        ep for ep in REQUIRED_ENTRY_POINTS.get(category, ()) if ep not in entry_points
    ]
    if missing:
        raise ValueError(
            f"register({category!r}, {name!r}): missing entry point(s) "
            f"{missing}. Every {category} must name "
            f"{list(REQUIRED_ENTRY_POINTS[category])} (see "
            "docs/architecture/high_accuracy_evaluation.md, 'Adding an "
            "evaluator')."
        )
    _REGISTRY.setdefault(category, {})[name] = {
        "module": module,
        "entry_points": dict(entry_points),
    }


def resolve(category: str, name: str) -> SimpleNamespace:
    """Lazily import the registered module; return its named entry points
    as attributes on a SimpleNamespace.

    Raises ValueError (never AssertionError -- see CLAUDE.md's guidance on
    guarding config errors, since a bad `category`/`name` combination is
    always ultimately traceable back to user config) naming what *is*
    available, for both an unknown category and an unknown name within a
    known category.
    """
    known_names = _REGISTRY.get(category, {})
    if name not in known_names:
        if category in _REGISTRY:
            raise ValueError(
                f"Unknown {category} {name!r}. Available names: {sorted(known_names)}"
            )
        raise ValueError(
            f"Unknown {category} {name!r}. Available categories: {sorted(_REGISTRY)}"
        )
    entry = known_names[name]
    mod = importlib.import_module(entry["module"])
    return SimpleNamespace(
        **{
            attr: getattr(mod, fn_name)
            for attr, fn_name in entry["entry_points"].items()
        }
    )


def registered(category: str | None = None) -> dict:
    """Introspection helper: what's registered, optionally scoped to one
    category. Returns a shallow copy -- never a live reference to
    ``_REGISTRY`` -- so callers can't mutate registration state through it.
    """
    if category is None:
        return {cat: dict(names) for cat, names in _REGISTRY.items()}
    return dict(_REGISTRY.get(category, {}))


# ---------------------------------------------------------------------------
# Registration: every currently-known backend, added incrementally as each
# module lands. One place answers "what does ALomancy support" -- adding a
# backend means editing this file plus the new module, never scattering
# registration calls across the codebase (see module docstring).
# ---------------------------------------------------------------------------

# MLIP trainers (training.trainer): each entry's trainer_class is an
# ALomancyTrainer subclass (mlip/base.py); build one with
# mlip.base.get_trainer(name, config).
register(
    "mlip_trainer",
    "mace",
    "alomancy.mlip.mace.trainer",
    trainer_class="MaceTrainer",
)
register(
    "mlip_trainer",
    "sevennet",
    "alomancy.mlip.sevennet.trainer",
    trainer_class="SevenNetTrainer",
)

register(
    "dft_evaluator",
    "qe",
    "alomancy.high_accuracy_evaluation.dft.run_qe",
    sp="run_sp_qe",
    go="run_go_qe",
    max_output_dir_len="MAX_OUTPUT_DIR_LEN",
    supports_periodic="SUPPORTS_PERIODIC",
    supports_non_periodic="SUPPORTS_NON_PERIODIC",
    max_num_of_atoms="max_num_of_atoms",
    level_of_theory="level_of_theory",
    validate_kwargs="validate_kwargs",
    resolve_effective_kwargs="resolve_effective_kwargs",
    report_section="report_section",
)
register(
    "dft_evaluator",
    "vasp",
    "alomancy.high_accuracy_evaluation.dft.run_vasp",
    sp="run_sp_vasp",
    go="run_go_vasp",
    max_output_dir_len="MAX_OUTPUT_DIR_LEN",
    supports_periodic="SUPPORTS_PERIODIC",
    supports_non_periodic="SUPPORTS_NON_PERIODIC",
    max_num_of_atoms="max_num_of_atoms",
    level_of_theory="level_of_theory",
    validate_kwargs="validate_kwargs",
    resolve_effective_kwargs="resolve_effective_kwargs",
    report_section="report_section",
)

# ORCA: molecular (non-periodic only), DFT and wavefunction methods; the
# only evaluator with construction-time kwargs validation so far.
register(
    "dft_evaluator",
    "orca",
    "alomancy.high_accuracy_evaluation.orca.run_orca",
    sp="run_sp_orca",
    go="run_go_orca",
    max_output_dir_len="MAX_OUTPUT_DIR_LEN",
    supports_periodic="SUPPORTS_PERIODIC",
    supports_non_periodic="SUPPORTS_NON_PERIODIC",
    max_num_of_atoms="max_num_of_atoms",
    level_of_theory="level_of_theory",
    validate_kwargs="validate_kwargs",
    resolve_effective_kwargs="resolve_effective_kwargs",
    report_section="report_section",
)

# FHI-aims: all-electron, periodic and non-periodic (mixed pbc padded,
# IsolatedAtom run without a cell), launched through srun like QE/VASP.
register(
    "dft_evaluator",
    "aims",
    "alomancy.high_accuracy_evaluation.dft.run_aims",
    sp="run_sp_aims",
    go="run_go_aims",
    max_output_dir_len="MAX_OUTPUT_DIR_LEN",
    supports_periodic="SUPPORTS_PERIODIC",
    supports_non_periodic="SUPPORTS_NON_PERIODIC",
    max_num_of_atoms="max_num_of_atoms",
    level_of_theory="level_of_theory",
    validate_kwargs="validate_kwargs",
    resolve_effective_kwargs="resolve_effective_kwargs",
    report_section="report_section",
)

register(
    "structure_generator",
    "md",
    "alomancy.structure_generation.md.md_wfl",
    generate="generate",
    output_paths="output_paths",
    read_existing_result="read_existing_result",
    kwargs_defaults="_MD_KWARGS_DEFAULTS",
    kwargs_schema="_MD_KWARGS_SCHEMA",
    validate_kwargs="validate_kwargs",
    report_section="report_section",
)
register(
    "structure_generator",
    "ezga",
    "alomancy.structure_generation.ezga.generate_structures",
    generate="generate",
    output_paths="output_paths",
    read_existing_result="read_existing_result",
    kwargs_defaults="_EZGA_KWARGS_DEFAULTS",
    validate_kwargs="validate_kwargs",
    report_section="report_section",
)

register(
    "initialiser",
    "default",
    "alomancy.initialize.initialiser_interface",
    compute_needs="compute_needs",
    last_stage="last_stage",
    projected_test_counts="projected_test_counts",
    generate="generate",
    output_paths="output_paths",
    read_existing_result="read_existing_result",
    kwargs_defaults="_CREATION_KWARGS_DEFAULTS",
    kwargs_defaults_for="kwargs_defaults",
    kwargs_schema="_CREATION_KWARGS_SCHEMA",
    validate_kwargs="validate_kwargs",
)

# AL workflows (general.al_workflow): each entry's workflow_class is an
# ActiveLearningWorkflow subclass (core/active_learning_workflow.py).
register(
    "al_workflow",
    "committee_uncertainty",
    "alomancy.core.committee_uncertainty_workflow",
    workflow_class="CommitteeUncertaintyWorkflow",
)
register(
    "al_workflow",
    "random_selection",
    "alomancy.core.random_selection_workflow",
    workflow_class="RandomSelectionWorkflow",
)
register(
    "al_workflow",
    "novelty_selection",
    "alomancy.core.novelty_selection_workflow",
    workflow_class="NoveltySelectionWorkflow",
)


# Quantities of interest of the external property validation
# (general.external_property_validation.test): one module each, see
# external_property_validation/qoi/__init__.py for the entry points.
# Optional: existing_points (+ min_reference_points or remaining_frames), a
# QoI that can reuse labelled frames already in the database (the EOS:
# stretch/compress; surface_energy: init_surface slabs); combine, results
# that need other structures' results (surface_energy: elemental bulks);
# plot_with_references and report_plots.
_QOI_OPTIONAL = {
    "eos": {
        "existing_points": "existing_points",
        "min_reference_points": "MIN_REFERENCE_POINTS",
    },
    "surface_energy": {
        "existing_points": "existing_points",
        "remaining_frames": "remaining_frames",
        "combine": "combine",
        "plot_with_references": "PLOT_WITH_REFERENCES",
        "report_plots": "REPORT_PLOTS",
    },
}
for _qoi in ("eos", "elastic_constants", "surface_energy"):
    register(
        "external_property_qoi",
        _qoi,
        f"alomancy.external_property_validation.qoi.{_qoi}",
        run="run",
        plot="plot",
        reference_frames="reference_frames",
        fit_reference="fit_reference",
        compared_keys="COMPARED_KEYS",
        **_QOI_OPTIONAL.get(_qoi, {}),
    )
