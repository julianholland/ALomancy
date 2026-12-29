"""ActiveLearningWorkflow: the generic parent of every AL workflow.

A concrete workflow (e.g. ``CommitteeUncertaintyWorkflow``,
``RandomSelectionWorkflow``) subclasses ``ActiveLearningWorkflow``,
declares its own settings as class attributes and writes a short ``run()``
that calls the parent's helpers in whatever order its strategy needs (see
docs/how-to/write_a_workflow.md). Everything that is the same for every AL
strategy lives here:

- config loading and validation (``general``, ``general.dataset_kwargs``,
  ``general.start_from``, the train/test filters,
  ``high_accuracy_evaluation.force_ceiling``, renamed/removed-key errors);
- cold/warm start and resume (``prepare_run``), the loop itself
  (``iterate_loops``/``finish_loop``) and per-phase restart sentinels
  (the ``phase`` decorator);
- training N models on one shared train/valid/test split in one parallel
  remote batch (``train_models``), best-model tracking, prediction with a
  list of models (``predict``);
- candidate generation (``generate_candidates``), DFT evaluation
  (``high_accuracy_evaluate``) and adding labelled structures to the
  database (``add_to_dataset``).

Anything submitted to a remote machine (the trainer's ``train``,
``mlip/predict.predict_with_model``, the generator/evaluator workers) is a
module-level function, never a method: ExPyRe pickles functions by
reference and re-imports them on the remote node.

Config schema: a top-level `general` section holds `al_workflow` (the
registry name selecting which workflow class `build_workflow()` returns:
"committee_uncertainty" or "random_selection"), `elements`, run control
(`num_of_al_loops`, `start_loop`, `train_only`, `seed`, ...),
`dataset_kwargs` (how data is split: `test_ratio`, `target_config_types`,
`valid_fraction`, `valid_config_types`, `grouped_splits`,
`grouped_validation`, `fixed_test`) and, for workflows that have one, the
workflow's own `<al_workflow>_kwargs` block (e.g.
`committee_uncertainty_kwargs.num_of_models_in_committee`), matching the
`<dispatch_value>_kwargs` convention used everywhere else in this schema
(`mace_kwargs`, `md_kwargs`, ...). `mlip_committee` was renamed `training`
(usable by a non-committee workflow too) and has a `trainer` key
(defaults to "mace").

`general.elements` (list of atomic symbols, e.g. `["C", "O"]` -- not
atomic numbers) is the single shared source of element identity across
modules -- a direct sibling of `al_workflow`, not nested inside a
workflow's own kwargs block, since it's genuinely universal (any future
AL workflow would need it too, not just this one): passed as an explicit
`elements` kwarg to the initialiser (replacing the old `initialization.
creation_kwargs.elements`) and to the trainer (used there for an
E0s-coverage safety-net check, since MACE itself auto-detects the element
set from the training data but cannot infer E0s, a physical reference
value). `general.seed` is similarly universal, defaulting to 803 --
threaded down to the initialiser's `rattle_target_structures` step, and
used for every other random-selection point in the workflow (`self.seed`)
too.

`ActiveLearningWorkflow.__init__` takes only `jobs_dict` -- every
setting that used to be a separate Python constructor kwarg
(`num_of_al_loops`, `verbose`, `log_file`, `start_loop`, `plots`,
`seed`, `db_path`, `remove_redundancy`) now
lives as a direct child of `general` (see
`_GENERAL_KWARGS_DEFAULTS`), the same non-nested level as `al_workflow`/
`elements`, since none of these are specific to one AL workflow. Every key
falls back to its old constructor default. Where the run's first
structures come from is `general.start_from` (warm start from any mix of
train/test xyz files, xyz files to split and former runs' databases, each
key a path or a list; cold start when absent -- see `_parse_start_from` and
docs/how-to/start_from_existing_data.md).
`general.train_filter`/`general.test_filter` exclude poor-quality DFT
structures from each split (utils/split_filter.py; the train filter's
`max_force` defaults to 100 eV/Angstrom, everything else is off), and
`high_accuracy_evaluation.force_ceiling` (default 100 eV/Angstrom, null =
single point) is how far AL-generated structures are relaxed before their
DFT labels are kept. The sole exception is `db`: a live `GlobalDatabase`
instance can't be a config value, so it's no longer constructor-settable
at all -- `self.db` is a lazily-constructed property (built from
`general.db_path` on first access), and a caller needing to inject an
already-built instance (mainly tests, to skip GlobalDatabase's real
construction cost) sets `wf.db = ...` after construction instead.

`structure_generation.method` is renamed `generator`, and
`high_accuracy_evaluation.calculator` is renamed `evaluator` -- matching
`training.trainer`'s existing naming pattern (each section names the
registry entry it dispatches to with a key matching what it selects).

No section takes a `name` key any more: each one's name is hardcoded to
match its own config section key (`_INITIALIZATION_NAME` etc., below) --
there is exactly one of each section per run, so a user-supplied name added
nothing but another place to typo (and `high_accuracy_evaluation`'s already
had to equal this literal anyway). Old shared functions that still read
`config["name"]` internally (`find_high_sd_structures`, `run_md`,
`check_quality_gate`, the plotting
functions) get it merged into a shallow config copy at each call site
instead of being changed themselves.

`mace_kwargs.E0s` defaults to isolated-atom reference energies already
in the `GlobalDatabase` (`db.get_isolated_atom_energies()`, computed once
locally per training call and passed to the trainer as a plain dict) when
not set explicitly -- MACE cannot infer this physical value on its own, but
it's exactly what `IsolatedAtom` structures already generated/DFT-evaluated
by the initialiser provide. This is the first of what will grow into a
general config safety-net: mechanical per-module defaults, applied after
config overrides, catching conflicting/missing settings with a clear error
rather than a cryptic failure deep inside a remote job. Kept deliberately
inline per-module (not a centralized pre-flight registry entry point):
some checks would need to actually construct a calculator or invoke
software (GPU-bound MACE, QE/VASP binaries) that isn't available on the
local driver machine, so there's no way to validate everything before
remote submission without running it somewhere first anyway.

Per-module kwargs are named `<method>_kwargs` (`mace_kwargs`, `md_kwargs`,
`ezga_kwargs`, `qe_kwargs`, `vasp_kwargs`), matching the dispatch key each
section resolves against (`training.trainer`, `structure_generation.
generator`, `high_accuracy_evaluation.evaluator`). `qe_kwargs`/
`vasp_kwargs` are translated to the legacy `qe_input_kwargs`/
`vasp_input_kwargs` names at the evaluator orchestrator boundary (see
`high_accuracy_calc_interface.py`), since the shared, unchanged `run_sp`/
`run_go` workers still read those directly. Settings genuinely
generator-agnostic (`structure_generation.num_of_structures_to_generate`,
`structure_generation.structure_selection_kwargs` for the skeleton's own
`filter_eligible_structures` pre-filter, called once before any generator
dispatch) stay at the top `structure_generation` level rather than being
duplicated per-generator; each generator's own seed choice
(`select_diverse_seeds`' `structure_selection_kwargs`: MD's
`num_of_md_starts`, EZGA's `num_of_seeds`) lives nested inside its
`md_kwargs`/`ezga_kwargs` instead. Which calculator drives MD or EZGA
is not a generator setting at all: generators get a `CalculatorSpec` for
the model `training.trainer` trained (`calculator_spec`). `training.max_num_epochs`
likewise moves inside `mace_kwargs`: it's a MACE-specific training
control (not every trainer backend would necessarily have "epochs" at
all), kept at the top level only incidentally because MACE is the only
trainer today. Omitting `mace_kwargs.max_num_epochs` entirely resolves
dynamically (not a fixed number, and not MACE's own native default of
2048) -- the same as explicitly setting it to `"dynamic"`.

Other per-module defaults introduced alongside this: `general.
num_of_structures_per_loop` (the selector's per-loop DFT budget) defaults to
50 and `structure_generation.num_of_structures_to_generate` (the generator's
candidate pool) to 10x that, resolved once in `__init__` so it's consistent
regardless of which generator runs;
`md_kwargs` defaults to `steps=20000`/`temperature=300`/`timestep_fs=0.5`
(not `run_md`'s own far-shorter built-in defaults) and `md_kwargs.
structure_selection_kwargs.num_of_md_starts` defaults to 10;
`qe_kwargs`/`vasp_kwargs` need no explicit functional setting at all --
both `get_qe_input_data` and `get_vasp_input_kwargs` (old, shared,
unchanged) already default to PBE.

`initialization` is architecturally unlike the other three sections: it
has no dispatch key (trainer/generator/evaluator) because it isn't a
choice between interchangeable backends -- it's a single method that
always runs every structure-generating sub-task it's configured for, to
differing degrees. So its settings are namespaced per *structure type*
directly under `initialization` (no `creation_kwargs` wrapper -- nothing
else in this section needed the extra nesting level, unlike
training/structure_generation/high_accuracy_evaluation, which each hold
more than one kind of setting): `isolated_atom_kwargs`, `dimer_kwargs`,
`trimer_kwargs`, `amorphous_kwargs`, `mp_kwargs`,
`stretch_compress_targets_kwargs`, `rattle_target_structures` -- each
with its own `enabled` flag (default `True`, except `rattle_target_
structures` which defaults `False` as a new capability with no prior
behavior to preserve), so a sub-task can be toggled off without zeroing
out its count field. `stretch_compress_targets_kwargs`
(`max_lattice_deformation`, `num_of_stretch_compress_per_target`) and
`rattle_target_structures` (`rattle_standard_deviation`,
`num_of_rattled_per_target`) are each a sibling of `mp_kwargs`, not nested
inside it -- both apply to every structure this call generates whose
config_type is listed in `general.dataset_kwargs.target_config_types`, not just Materials Project ones. Designed to
extend cleanly as new sub-tasks are added (surfaces, interfaces): each
gets its own sibling `*_kwargs` namespace here and a matching branch in
`create_initialization_atoms_list`, without touching the others.
"""

import functools
import hashlib
import json
import logging
import os
import shutil
import threading
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, TypeVar, cast

import numpy as np
import polars as pl
from ase import Atoms
from ase.io import read, write

from alomancy.configs.hpc_profiles import (
    check_profile_has_backend,
    format_table,
    hpc_profile_row,
)
from alomancy.configs.remote_info import get_remote_info
from alomancy.configs.schema import check_config_keys, format_misplaced
from alomancy.database.global_database import (
    _DEFAULT_DEDUP_CONFIG_TYPES,
    GlobalDatabase,
)
from alomancy.external_property_validation.config import (
    CONFIG_KEY as _EXTERNAL_PROPERTY_VALIDATION_KEY,
)
from alomancy.external_property_validation.config import (
    recalculate_pairs,
    resolve_external_property_validation_config,
    validate_external_property_validation_config,
)
from alomancy.external_property_validation.existing_data import (
    stretch_frames_by_parent,
    surface_slabs_by_parent,
)
from alomancy.external_property_validation.models import validation_models
from alomancy.external_property_validation.plots import (
    plot_errors_across_loops,
    read_comparisons_across_loops,
)
from alomancy.external_property_validation.reference_dft import (
    describe as _describe_reference_requests,
)
from alomancy.external_property_validation.reference_dft import (
    fit_requests,
    pending_requests,
)
from alomancy.external_property_validation.references import qoi_key, upsert_record
from alomancy.external_property_validation.runner import (
    COMPARISON_FILE as _EXTERNAL_PROPERTY_COMPARISON_FILE,
)
from alomancy.external_property_validation.runner import (
    models_for_job,
    run_external_property_validation_job,
)
from alomancy.external_property_validation.structures import (
    attach_mp_references,
    reference_records,
    validation_structures,
)
from alomancy.high_accuracy_evaluation.bundles import resolve_bundle_settings
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    dft_input_digest,
    evaluation_done,
    read_initial_frames,
)
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    high_accuracy_evaluation as _evaluator_orchestrate,
)
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    read_existing_result as _read_evaluated_structures,
)
from alomancy.high_accuracy_evaluation.level_of_theory import (
    LEVEL_OF_THEORY_KEY,
    differing_fields,
    stored_identity_id,
)
from alomancy.initialize.stages import (
    DERIVED_CONFIG_TYPES,
    SURFACE_STAGE,
    parent_config_types,
    stage_name,
)
from alomancy.initialize.surfaces import (
    SURFACE_CONFIG_TYPE,
    resolve_surface_kwargs,
    surface_bulks,
)
from alomancy.mlip.base import (
    ALomancyTrainer,
    CalculatorSpec,
    check_trainer_installed,
    get_trainer,
    read_predictions,
    run_training,
)
from alomancy.mlip.evaluation import (
    check_quality_gate,
    metrics_by_loop,
    rank_committee,
)
from alomancy.mlip.lammps_engine import validate_lammps_engine
from alomancy.mlip.predict import predict_with_model
from alomancy.mlip.torchsim_engine import validate_engine
from alomancy.registry import registered, resolve
from alomancy.remote_submission import progress, reconnect
from alomancy.remote_submission.executor import acquire_local_expyre_lock, submit_n
from alomancy.remote_submission.submitters import (
    ASE_OUTPUT_PREFIX,
    check_remote_path_length,
    dft_job_name,
    expyre_remote_rundir,
    projected_remote_output_dir,
)
from alomancy.structure_generation.mlip_relax import (
    relax_with_model,
    resolve_mlip_relaxation,
)
from alomancy.utils.clean_structures import (
    clean_structures,
    drop_unwritable_info,
    filter_blown_up_structures,
    filter_structures_by_atom_count,
    filter_structures_by_min_bond_distance,
    is_blown_up,
    resolve_max_vdw_volume_ratio,
    resolve_vdw_exempt_config_types,
)
from alomancy.utils.dataset_curation import (
    curate_database,
    geometry_digest,
    grouped_split,
    structure_domain,
    validate_policy,
)
from alomancy.utils.file_saving_and_parsing import read_atoms_file_if_enabled, read_xyz
from alomancy.utils.import_structures import (
    EXTERNAL_CONFIG_TYPE,
    file_sha256,
    filter_by_elements,
    normalize_metadata,
    read_structures,
)
from alomancy.utils.logging_config import (
    EVENTS_FILENAME,
    set_current_loop,
    set_current_phase,
    setup_logging,
    tag_thread,
)
from alomancy.utils.remote_ssh import (
    check_expyre_systems,
    ensure_ssh_connectivity,
    resolve_hpc_host,
    use_noninteractive_ssh,
)
from alomancy.utils.remove_redundancy import (
    REDUNDANCY_KWARGS_DEFAULTS,
    descriptors_for_atoms,
    redundancy_tolerance,
    remove_redundancy_from_partition,
    select_non_redundant,
    training_reference,
    validate_redundancy_kwargs,
)
from alomancy.utils.seed_selection import filter_eligible_structures
from alomancy.utils.split_filter import (
    apply_split_filter,
    resolve_split_filter,
    validate_split_filter,
)
from alomancy.utils.ssh_master import own_master_enabled, start_run_masters
from alomancy.utils.test_train_manager import split_atoms_list_into_test_and_train
from alomancy.version import __version__, __version_tuple__

logger = logging.getLogger(__name__)

_PHASE_LABELS: dict[str, str] = {
    "initialization": "Initialisation",
    "training": "Model Trainer",
    "structure_generation": "Structure Generation",
    "high_accuracy_evaluation": "High-Accuracy Evaluation",
}

# Each module's "name" (used for result-directory naming, MACE run names,
# etc.) is hardcoded to match its config section key rather than being a
# separate config field -- there is exactly one of each section per run, so
# a user-supplied name added nothing but another place to typo (and
# high_accuracy_evaluation's already had to equal this literal anyway, see
# CLAUDE.md).
_INITIALIZATION_NAME = "initialization"
# The surface initialisation's DFT surface energies, in results/initialization/.
SURFACE_ENERGIES_FILE = "surface_energies.json"
_TRAINING_NAME = "training"
_BEST_MODEL_DIR = "best_model"
# results/<loop>/redundancy_probe.json: that loop's redundancy tolerance probe.
_REDUNDANCY_PROBE_FILENAME = "redundancy_probe.json"
_SUMMARY_HPC_COLUMNS = (
    "hpc_name",
    "alomancy_version",
    "gpu",
    "partitions",
    "ranks_per_node",
    "max_mem_per_node",
    # Left out of `alomancy list-hpc` (long); shown here so the run's log
    # says which DFT/MLIP binary each profile uses.
    "executable",
)
# The best model keeps its trainer's own extension (.model for MACE, .pth
# for SevenNet), so a loader chosen by extension gets the right format.
_BEST_MODEL_STEM = "ALomancy_best_model"
_STRUCTURE_GENERATION_NAME = "structure_generation"
_HIGH_ACCURACY_EVALUATION_NAME = "high_accuracy_evaluation"
# Phase name and results/<al_loop_n>/ directory of the external property
# validation; results/<_QOI_REFERENCE_DIR>/ holds its reference DFT.
_EXTERNAL_PROPERTY_VALIDATION_NAME = "external_property_validation"
_QOI_REFERENCE_DIR = "qoi_reference"

# structure_generation.num_of_structures_to_generate (the candidate pool a
# generator produces) defaults to this many times general.
# num_of_structures_per_loop (how many of them the selector sends to DFT).
# 10x keeps MD's snapshot stride exactly what the old single
# desired_num_of_structures setting gave.
_TO_GENERATE_PER_LOOP_FACTOR = 10

# general.dataset_kwargs: how the data is split, the same for every AL
# workflow. test_ratio and target_config_types have no default -- a
# silently guessed test/validation split policy is worse than a clear
# error at construction.
_DATASET_KWARGS_DEFAULTS: dict[str, Any] = {
    "valid_fraction": 0.05,
    "grouped_splits": False,
    "grouped_validation": False,
    "fixed_test": False,
}
_DATASET_KWARGS_REQUIRED = ("test_ratio", "target_config_types")
_DATASET_KWARGS_KEYS = frozenset(
    {*_DATASET_KWARGS_DEFAULTS, *_DATASET_KWARGS_REQUIRED, "valid_config_types"}
)

# general's own direct-child defaults, for every setting that used to be a
# workflow constructor kwarg -- these apply regardless of which AL
# workflow is chosen (matching elements/seed's precedent), so they're not
# nested inside a workflow's own kwargs block. The constructor
# now takes only jobs_dict; everything it used to accept as a Python kwarg
# is read from here instead. Where a run's starting data comes from is
# general.start_from (see _parse_start_from and docs/how-to/start_from_existing_data.md).
_GENERAL_KWARGS_DEFAULTS: dict[str, Any] = {
    "num_of_al_loops": 5,
    "verbose": 0,
    "log_file": "results/alomancy.log",
    "start_loop": 0,
    "plots": True,
    "seed": 803,
    "db_path": "results/global_database",
    "remove_redundancy": True,
    # Stop after the first loop's training (before any structure
    # generation) -- run control, honoured by every workflow's run().
    "train_only": False,
    # Per-loop Markdown report (analysis/report) and an optional YAML whose
    # entries override the packaged suggestions.yaml one trigger at a time.
    "report": True,
    "report_suggestions": None,
    # How many structures the selector sends to DFT each loop.
    "num_of_structures_per_loop": 50,
    # The database check before initialisation raises when the database
    # holds labels from another code (energies on another scale); true
    # turns that into the level_of_theory_mismatch warning.
    "allow_mixed_level_of_theory": False,
}

# high_accuracy_evaluation.force_ceiling default (eV/Angstrom): AL-generated
# structures are relaxed until their max force is at most this; null means
# single point. Formerly general.high_force_threshold.
_DEFAULT_FORCE_CEILING = 100.0

# Count-type keys renamed to the num_of_* convention. Old names are a hard
# error (checked in __init__), not silently ignored: a count quietly
# falling back to its default is exactly the kind of mistake that only
# shows up hours into a run. (section path, old key, new key)
_RENAMED_KEYS: tuple[tuple[tuple[str, ...], str, str], ...] = (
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
        ("structure_generation", "md_kwargs", "structure_selection_kwargs"),
        "max_number_of_concurrent_jobs",
        "num_of_md_starts",
    ),
    (("high_accuracy_evaluation",), "relax_max_steps", "max_num_of_relax_steps"),
    (
        ("initialization", "dimer_kwargs"),
        "num_dimers_per_combo",
        "num_of_dimers_per_combo",
    ),
    (
        ("initialization", "trimer_kwargs"),
        "num_trimers_per_combo",
        "num_of_trimers_per_combo",
    ),
    (
        ("initialization", "amorphous_kwargs"),
        "num_amorphous",
        "num_of_amorphous_structures",
    ),
    (
        ("initialization", "amorphous_kwargs"),
        "amorphous_atom_number",
        "num_of_atoms_per_amorphous",
    ),
    (("initialization", "mp_kwargs"), "max_atom_number", "max_num_of_atoms"),
    (
        ("initialization", "stretch_compress_targets_kwargs"),
        "num_stretch_compress_per_target",
        "num_of_stretch_compress_per_target",
    ),
    (
        ("initialization", "rattle_target_structures"),
        "num_rattled_per_target",
        "num_of_rattled_per_target",
    ),
)


# Settings that moved to another section when the generic workflow
# parent was split out of the committee workflow: generic split settings
# now live in general.dataset_kwargs, run control directly under general.
# (old section path, old key, full new dotted path)
_MOVED_KEYS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    *(
        (
            ("general", "committee_uncertainty_kwargs"),
            key,
            f"general.dataset_kwargs.{key}",
        )
        for key in (
            "test_ratio",
            "target_config_types",
            "valid_fraction",
            "valid_config_types",
            "grouped_splits",
            "grouped_validation",
            "fixed_test",
        )
    ),
    (("general", "committee_uncertainty_kwargs"), "train_only", "general.train_only"),
    # The per-loop DFT budget is the selector's, not the generator's.
    *(
        (
            ("structure_generation",),
            key,
            "general.num_of_structures_per_loop (and structure_generation."
            "num_of_structures_to_generate for the candidate pool size)",
        )
        for key in ("desired_num_of_structures", "desired_number_of_structures")
    ),
)


def _section(jobs_dict: dict, path: tuple[str, ...]) -> Any:
    node: Any = jobs_dict
    for part in path:
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _resolve_structure_counts(
    per_loop: Any, sg_config: dict | None
) -> tuple[int, int | None]:
    """Validate general.num_of_structures_per_loop, default structure_
    generation.num_of_structures_to_generate in place (10x per loop) and
    validate it too: the generator must produce at least as many
    candidates as the selector adds per loop. Returns (per_loop,
    to_generate); to_generate is None without a structure_generation
    section."""
    if not _is_positive_int(per_loop):
        raise ValueError(
            "general.num_of_structures_per_loop must be a positive integer, "
            f"got {per_loop!r}."
        )
    if not isinstance(sg_config, dict):
        return per_loop, None
    to_generate = sg_config.setdefault(
        "num_of_structures_to_generate", _TO_GENERATE_PER_LOOP_FACTOR * per_loop
    )
    if not _is_positive_int(to_generate):
        raise ValueError(
            "structure_generation.num_of_structures_to_generate must be a "
            f"positive integer, got {to_generate!r}."
        )
    if to_generate < per_loop:
        raise ValueError(
            f"structure_generation.num_of_structures_to_generate ({to_generate}) "
            f"is less than general.num_of_structures_per_loop ({per_loop}): "
            "the generator must produce at least as many candidates as are "
            "added per loop."
        )
    return per_loop, to_generate


def _find_renamed_keys(jobs_dict: dict) -> list[str]:
    """One "old -> new" entry per _RENAMED_KEYS or _MOVED_KEYS old key
    present in jobs_dict."""
    found = []
    for path, old, new in _RENAMED_KEYS:
        node = _section(jobs_dict, path)
        if isinstance(node, dict) and old in node:
            prefix = ".".join(path)
            found.append(f"{prefix}.{old} -> {prefix}.{new}")
    for path, old, new_path in _MOVED_KEYS:
        node = _section(jobs_dict, path)
        if isinstance(node, dict) and old in node:
            found.append(f"{'.'.join(path)}.{old} -> {new_path}")
    return found


# Start-up entry points folded into general.start_from. Old keys are a
# hard error naming the replacement. (section path, old key, replacement)
_REMOVED_KEYS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("general",), "initial_train_file_path", "general.start_from.train_xyz"),
    (("general",), "initial_test_file_path", "general.start_from.test_xyz"),
    (
        ("general",),
        "skip_initialization",
        "general.start_from (a warm start only generates the initialization "
        "structures the imported data doesn't already cover)",
    ),
    (("initialization",), "extra_datasets", "general.start_from.xyz"),
    (
        ("general",),
        "high_force_threshold",
        "high_accuracy_evaluation.force_ceiling (relaxing AL-generated "
        "structures before DFT) and general.train_filter.max_force (excluding "
        "high-force training structures)",
    ),
    (
        ("initialization",),
        "reset_extra_splits",
        "nothing (imported files always drop the old run's splits and flags)",
    ),
    # MD used to pick its own calculator backend, defaulting to MACE, so a
    # SevenNet model was loaded with MACE and every MD job failed.
    *(
        (
            ("structure_generation", "md_kwargs"),
            key,
            "nothing: MD now always uses the model trained by training.trainer",
        )
        for key in ("trainer", "trainer_config")
    ),
)


def _find_removed_keys(jobs_dict: dict) -> list[str]:
    """One "old -> replacement" entry per _REMOVED_KEYS key present."""
    found = []
    for path, old, replacement in _REMOVED_KEYS:
        node: Any = jobs_dict
        for part in path:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict) and old in node:
            found.append(f"{'.'.join(path)}.{old} -> {replacement}")
    return found


# general.start_from: where the run's first structures come from. Each
# source key takes a path or a list of paths, and sources can be combined
# (see docs/how-to/start_from_existing_data.md).
_START_FROM_SOURCE_KEYS = ("database", "train_xyz", "test_xyz", "xyz")
_START_FROM_KEYS = frozenset({*_START_FROM_SOURCE_KEYS, "metadata_map"})
START_MODE_SPLIT_FILES = "split_files"
START_MODE_SINGLE_XYZ = "single_xyz"
START_MODE_DATABASE = "database"
START_MODE_COMBINED = "combined"
START_MODE_COLD = "cold"


def _start_from_paths(key: str, value: Any) -> list[str]:
    """general.start_from.<key> as a non-empty list of path strings."""
    paths = [value] if isinstance(value, str | os.PathLike) else value
    if (
        not isinstance(paths, list)
        or not paths
        or not all(isinstance(p, str | os.PathLike) and str(p) for p in paths)
    ):
        raise ValueError(
            f"general.start_from.{key} must be a path or a list of paths, "
            f"got {value!r}."
        )
    return [str(p) for p in paths]


def _parse_start_from(start_from: Any) -> tuple[str, dict]:
    """Validate general.start_from and return ``(mode, start_from)``.

    Every source key (database, train_xyz/test_xyz, xyz) takes a path or a
    list of paths and is returned as a list. Sources can be combined. The
    mode names what was given: split_files (train_xyz + test_xyz),
    single_xyz (xyz), database, combined (more than one of these) or cold
    (none). Half of the train/test pair raises ValueError.
    """
    if start_from is None:
        start_from = {}
    if not isinstance(start_from, dict):
        raise ValueError("general.start_from must be a mapping.")
    unknown = sorted(set(start_from) - _START_FROM_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown general.start_from key(s) {unknown}; allowed: "
            f"{sorted(_START_FROM_KEYS)}."
        )
    has_train, has_test = "train_xyz" in start_from, "test_xyz" in start_from
    if has_train != has_test:
        raise ValueError(
            "general.start_from.train_xyz and test_xyz must be given together "
            "(use start_from.xyz for files to be split)."
        )
    if "metadata_map" in start_from and not (has_train or "xyz" in start_from):
        raise ValueError(
            "general.start_from.metadata_map only applies to xyz imports "
            "(train_xyz/test_xyz or xyz)."
        )
    parsed = dict(start_from)
    for key in _START_FROM_SOURCE_KEYS:
        if key in parsed:
            parsed[key] = _start_from_paths(key, parsed[key])
    kinds = [
        mode
        for mode, present in (
            (START_MODE_DATABASE, "database" in parsed),
            (START_MODE_SPLIT_FILES, has_train),
            (START_MODE_SINGLE_XYZ, "xyz" in parsed),
        )
        if present
    ]
    if not kinds:
        return START_MODE_COLD, parsed
    if len(kinds) > 1:
        return START_MODE_COMBINED, parsed
    return kinds[0], parsed


# general keys every workflow accepts; a workflow adds its own KWARGS_KEY.
_GENERAL_KNOWN_KEYS = set(_GENERAL_KWARGS_DEFAULTS) | {
    "al_workflow",
    "elements",
    "start_from",
    "train_filter",
    "test_filter",
    "dataset_kwargs",
    "redundancy_kwargs",
    _EXTERNAL_PROPERTY_VALIDATION_KEY,
}


# Initialisation structures built only from target structures
# (stretch_compress_targets_kwargs, rattle_target_structures): they count
# for the test set whenever target_config_types is set, so one bulk
# structure and its deformations give a test set.
TARGET_DERIVED_CONFIG_TYPES = DERIVED_CONFIG_TYPES


def test_eligible_config_types(target_config_types: list[str] | None) -> set[str]:
    """The config_types whose structures may go to the test set: the
    targets, plus the structures derived from them."""
    targets = set(target_config_types or [])
    return targets | set(TARGET_DERIVED_CONFIG_TYPES) if targets else targets


def _describe_needs(needs: dict) -> str:
    """The non-empty initialisation needs, e.g. ``100 amorphous, 1 dimers``."""
    parts = []
    for label, value in (
        ("isolated atoms", len(needs.get("isolated_atoms") or [])),
        ("dimers", sum((needs.get("dimer_override") or {}).values())),
        ("trimers", sum((needs.get("trimer_override") or {}).values())),
        ("amorphous", needs.get("amorphous_override") or 0),
        ("molecules", sum((needs.get("molecule_override") or {}).values())),
        ("boxes of molecules", sum((needs.get("box_override") or {}).values())),
        ("amorphous clusters", needs.get("amorphous_cluster_override") or 0),
        (
            "molecule clusters",
            sum((needs.get("molecule_cluster_override") or {}).values()),
        ),
        (
            "crystal structures",
            sum(len(v) for v in (needs.get("crystal_override") or {}).values()),
        ),
    ):
        if value:
            parts.append(f"{value} {label}")
    if needs.get("mp_structures"):
        parts.append("Materials Project structures")
    if needs.get("surface_bulks"):
        parts.append(f"{len(needs['surface_bulks'])} bulk structures for surfaces")
    if needs.get("surfaces"):
        parts.append(f"{len(needs['surfaces'])} surface slabs")
    derived = needs.get("derived") or []
    n_stretch = sum(len(d["stretch"]) for d in derived)
    n_rattle = sum(d["rattle"] for d in derived)
    if n_stretch:
        parts.append(f"{n_stretch} stretch/compress")
    if n_rattle:
        parts.append(f"{n_rattle} rattled")
    return ", ".join(parts) or "none"


def _needs_anything(needs: dict) -> bool:
    return bool(
        needs.get("isolated_atoms")
        or needs.get("dimer_override")
        or needs.get("trimer_override")
        or (needs.get("amorphous_override") or 0) > 0
        or needs.get("mp_structures")
        or needs.get("derived")
        or needs.get("surface_bulks")
        or needs.get("surfaces")
        or needs.get("molecule_override")
        or needs.get("box_override")
        or needs.get("amorphous_cluster_override")
        or needs.get("molecule_cluster_override")
        or needs.get("crystal_override")
    )


def _flatten_settings(
    d: dict, prefix: str = "", max_depth: int = 3
) -> list[tuple[str, object]]:
    items: list[tuple[str, object]] = []
    for key, value in d.items():
        if key in ("hpc", "name"):
            continue
        full_key = f"{prefix}{key}"
        if isinstance(value, dict) and max_depth > 0:
            items.extend(
                _flatten_settings(value, prefix=f"{full_key}.", max_depth=max_depth - 1)
            )
        else:
            items.append((full_key, value))
    return items


def _is_user_specified(raw_phase_dict: dict, dotted_key: str) -> bool:
    """Whether dotted_key (e.g. "mace_kwargs.max_num_epochs", as produced
    by _flatten_settings) was present verbatim in raw_phase_dict -- the
    config exactly as the user wrote it, before _resolve_effective_phase_
    dict merged in any per-module defaults for display. Nested dicts are
    walked key by key, matching get_qe_input_data's per-namelist merge:
    writing only qe_kwargs.system.input_dft leaves every other
    qe_kwargs.system.* key reported as a default. If the walk reaches a
    non-dict value before the key path ends, the user supplied that whole
    value, so every key beneath it counts as user-specified.
    """
    node: Any = raw_phase_dict
    for part in dotted_key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            # Not a dict any more -> inside a value the user supplied
            # wholesale (see docstring), so every key beneath it counts as
            # user-specified. Still a dict but missing this key ->
            # genuinely not user-specified.
            return not isinstance(node, dict)
    return True


def _resolve_effective_phase_dict(
    phase: str, phase_dict: dict, *, evaluator_supports_periodic: bool = True
) -> dict:
    """Return phase_dict with its <method>_kwargs (or, for
    "initialization", each of its structure-type namespaces -- see
    initialiser_interface.py's module docstring; or, for "general",
    dataset_kwargs plus the selected workflow's own kwargs block -- see
    this module's own docstring)
    replaced by the fully defaults-merged version the corresponding module
    actually uses at runtime -- everything else in phase_dict passes
    through unchanged.

    Display-only (used by display_workflow_summary below): never mutates
    self.jobs_dict or feeds any module's real runtime call. Each module
    already independently merges its own defaults with its own user
    overrides at the point it actually reads config (trainer.py's
    mace_kwargs, md_wfl.py's md_kwargs, initialiser_interface.py's
    isolated_atom_kwargs/dimer_kwargs/..., ...) -- this reads each module's
    defaults back out via the shared registry (resolve(category, name).
    kwargs_defaults, or .resolve_effective_kwargs(...) for the two DFT
    evaluators, whose own merge is shallow-per-section rather than a flat
    dict) purely to mirror that same merge for the summary, so the two
    can't silently diverge beyond what's noted below.

    Known gaps, not attempted here: hpc/max_time defaults (see
    config_dictionaries.py) are resolved before the workflow object even
    exists, mutating jobs_dict in place -- by the time this runs, there's
    no way to tell whether a value already in jobs_dict was user-written
    or auto-filled, so those two keys are shown plain, never marked either
    way. structure_generation.structure_selection_kwargs (the top-level,
    generator-agnostic one feeding filter_eligible_structures, not
    generator_kwargs' own nested copy) is shown as given, un-defaulted.
    """
    effective = dict(phase_dict)
    if phase == "general":
        effective = {**_GENERAL_KWARGS_DEFAULTS, **effective}
        effective["dataset_kwargs"] = {
            **_DATASET_KWARGS_DEFAULTS,
            **effective.get("dataset_kwargs", {}),
        }
        effective["redundancy_kwargs"] = {
            **REDUNDANCY_KWARGS_DEFAULTS,
            **(effective.get("redundancy_kwargs") or {}),
        }
        al_workflow = effective.get("al_workflow", _DEFAULT_AL_WORKFLOW)
        try:
            workflow_cls = resolve("al_workflow", al_workflow).workflow_class
        except ValueError:
            workflow_cls = None  # reported by build_workflow, not here
        if workflow_cls is not None and workflow_cls.KWARGS_KEY:
            kwargs_key = workflow_cls.KWARGS_KEY
            effective[kwargs_key] = {
                **workflow_cls.KWARGS_DEFAULTS,
                **effective.get(kwargs_key, {}),
            }
    elif phase == "initialization":
        # The block defaults depend on the evaluator (periodic or not).
        namespace_defaults = resolve("initialiser", "default").kwargs_defaults_for(
            evaluator_supports_periodic
        )
        for namespace, defaults in namespace_defaults.items():
            effective[namespace] = {**defaults, **effective.get(namespace, {})}
    elif phase == "training":
        trainer = get_trainer(effective.get("trainer", "mace"), effective)
        effective[trainer.KWARGS_KEY] = trainer.effective_kwargs()
    elif phase == "structure_generation":
        generator = effective.get("generator", "md")
        kwargs_key = f"{generator}_kwargs"
        defaults = resolve("structure_generator", generator).kwargs_defaults
        effective[kwargs_key] = {**defaults, **effective.get(kwargs_key, {})}
    elif phase == "high_accuracy_evaluation":
        evaluator = effective.get("evaluator", "qe")
        kwargs_key = f"{evaluator}_kwargs"
        entry = resolve("dft_evaluator", evaluator)
        effective[kwargs_key] = entry.resolve_effective_kwargs(
            effective.get(kwargs_key, {})
        )
        from alomancy.high_accuracy_evaluation.spin import (
            SPIN_POLARISATION_KEY,
            resolve_spin_polarisation,
        )

        effective[SPIN_POLARISATION_KEY] = resolve_spin_polarisation(effective)
    return effective


def _collect_hpc_profiles(jobs_dict: dict) -> dict[str, dict]:
    profiles: dict[str, dict] = {}
    for phase in _PHASE_LABELS:
        phase_dict = jobs_dict.get(phase)
        if not phase_dict:
            continue
        hpc = phase_dict.get("hpc")
        if not isinstance(hpc, dict):
            continue
        name = hpc.get("hpc_name", "<unnamed>")
        profiles.setdefault(name, hpc)
    return profiles


def _read_best_model_metadata() -> dict[str, Any] | None:
    """results/best_model/model_metadata.json (for the live panel), or None."""
    path = Path("results", _BEST_MODEL_DIR, "model_metadata.json")
    try:
        metadata: dict[str, Any] = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return metadata


def _loop_started_at(loop: int, events_path: Path | None = None) -> float | None:
    """When *loop* first started, over every attempt of the run: the time
    of its first event in results/events.jsonl (None if it has none, i.e.
    it starts now). Lets the live panel's loop time survive a restart."""
    path = Path("results", EVENTS_FILENAME) if events_path is None else events_path
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("loop") == loop and event.get("time"):
                    return datetime.fromisoformat(event["time"]).timestamp()
    except OSError:
        return None
    return None


def _describe_kwargs(kwargs: dict[str, Any], keys: dict[str, str]) -> list[str]:
    """`label value unit` for each of *keys* ({key: unit}) set in kwargs."""
    parts = []
    for key, unit in keys.items():
        value = kwargs.get(key)
        if value is None:
            continue
        if isinstance(value, list | tuple):
            value = "-".join(str(v) for v in value)
        parts.append(f"{key.replace('_', ' ')} {value}{unit}")
    return parts


def _fetch_latest_pypi_version(
    package: str = "alomancy", timeout: float = 3.0
) -> str | None:
    if (
        os.getenv("ALOMANCY_TEST_MODE") == "1"
        or os.getenv("ALOMANCY_MOCK_EXTERNAL") == "1"
    ):
        return None
    try:
        with urllib.request.urlopen(
            f"https://pypi.org/pypi/{package}/json", timeout=timeout
        ) as response:
            data = json.loads(response.read())
        return data["info"]["version"]
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
        KeyError,
    ) as exc:
        logger.debug("Could not check PyPI for latest %s version: %s", package, exc)
        return None


def _select_validation_split(
    all_training: list[Atoms],
    acceptable_configs: list[str],
    valid_fraction: float,
    rng: np.random.Generator,
) -> tuple[list[Atoms], list[Atoms]]:
    """Carve the shared validation set from all_training. Only structures
    with config_type in acceptable_configs are eligible; the rest always
    stay in training. Returns (new_train_set, valid_set). Built ONCE per
    training call -- not re-derived per model -- and the same (train,
    valid) lists are then written to disk once and passed as file paths to
    every trainer.train() call.
    """
    eligible = [
        a for a in all_training if a.info.get("config_type") in acceptable_configs
    ]
    if not eligible:
        logger.warning(
            "No structures with config_type in %s found; skipping validation split.",
            acceptable_configs,
        )
        return all_training, []

    n_valid = int(np.floor(valid_fraction * len(eligible)))
    if n_valid == 0:
        logger.warning(
            "%.0f%% of %d eligible structure(s) rounds to 0; skipping validation split.",
            valid_fraction * 100,
            len(eligible),
        )
        return all_training, []

    chosen = rng.choice(len(eligible), size=n_valid, replace=False)
    valid_set = [eligible[i] for i in chosen]
    valid_ids = {id(a) for a in valid_set}
    new_train_set = [a for a in all_training if id(a) not in valid_ids]

    logger.info(
        "Validation split: %d valid, %d train (from %d total, %d eligible).",
        len(valid_set),
        len(new_train_set),
        len(all_training),
        len(eligible),
    )
    return new_train_set, valid_set


_DEFAULT_AL_WORKFLOW = "committee_uncertainty"


@dataclass
class TrainedModel:
    """One trained model: paths only (a live model never crosses the ExPyRe
    boundary). ``fit_idx`` is its index in the training call and names its
    directory (``results/<loop>/training/fit_<fit_idx>``)."""

    fit_idx: int
    seed: int
    model_path: str
    compiled_model_path: str | None
    metrics: dict
    fit_dir: Path


@dataclass
class LoopContext:
    """What one AL loop's steps need, built by ``iterate_loops``."""

    loop: int
    base_name: str
    workdir: Path
    train: list[Atoms]
    test: list[Atoms]
    train_only: bool
    plots_dir: Path
    # The extra training after the last AL loop (see iterate_loops).
    final: bool = False


_StepT = TypeVar("_StepT", bound=Callable[..., Any])


def phase(
    name: str, load: Callable[..., Any] | None = None
) -> Callable[[_StepT], _StepT]:
    """Restart sentinel for one step of an AL loop.

    Wraps a workflow method whose first argument after ``self`` is a
    ``LoopContext``. If ``results/<loop>/<name>.done`` exists, the step is
    skipped and ``load(self, ctx, *args, **kwargs)`` returns its result
    from the files the step wrote; otherwise the step runs and the
    sentinel is written after it succeeds. ``load=None`` means a finished
    phase is simply re-run.

    Each phase runs at most once per loop: a second call with the same
    name raises, because both calls would share one sentinel. A step that
    genuinely runs twice per loop passes ``phase_name="..."`` to give the
    second call its own sentinel.
    """

    def decorator(fn: _StepT) -> _StepT:
        @functools.wraps(fn)
        def wrapper(
            self: "ActiveLearningWorkflow", ctx: LoopContext, *args: Any, **kwargs: Any
        ) -> Any:
            phase_name = kwargs.pop("phase_name", name)
            used = self._phases_run.setdefault(ctx.base_name, set())
            if phase_name in used:
                raise RuntimeError(
                    f"Phase {phase_name!r} already ran in {ctx.base_name}; a second "
                    "call would share its restart sentinel. Pass "
                    "phase_name='<unique name>' to the second call."
                )
            used.add(phase_name)
            if load is not None and self._phase_done(ctx.base_name, phase_name):
                logger.info(
                    "%s already done for %s; loading its results.",
                    phase_name,
                    ctx.base_name,
                )
                return load(self, ctx, *args, **kwargs)
            # Parsed by analysis/timing_plots as phase boundaries, together
            # with _mark_phase_done's "marked complete" line.
            # The coded events let the loop report keep only this step's
            # latest attempt (analysis/report/current_events.py), even when
            # the step logs nothing else.
            set_current_phase(phase_name)
            progress.TRACKER.set_phase(phase_name)
            logger.debug(
                "Phase %s started for %s.",
                phase_name,
                ctx.base_name,
                extra={"event": "phase_started", "data": {"phase": phase_name}},
            )
            try:
                result = fn(self, ctx, *args, **kwargs)
                self._mark_phase_done(ctx.base_name, phase_name)
                logger.debug(
                    "Phase %s finished for %s.",
                    phase_name,
                    ctx.base_name,
                    extra={"event": "phase_completed", "data": {"phase": phase_name}},
                )
            finally:
                set_current_phase(None)
                progress.TRACKER.set_phase(None)
            return result

        return cast(_StepT, wrapper)

    return decorator


_MLIP_RELAXED_FILENAME = "mlip_relaxed_structures.xyz"


def _mlip_relaxed_path(ctx: LoopContext) -> Path:
    return Path(
        "results", ctx.base_name, _STRUCTURE_GENERATION_NAME, _MLIP_RELAXED_FILENAME
    )


def _load_mlip_relaxed(
    self: "ActiveLearningWorkflow",  # noqa: ARG001 -- loader signature
    ctx: LoopContext,
    *_args: Any,
    **_kwargs: Any,
) -> list[Atoms]:
    """mlip_relax.done loader: the structures the step sent on to DFT."""
    structures: list[Atoms] = read_xyz(_mlip_relaxed_path(ctx))
    return structures


def _load_high_accuracy_results(
    self: "ActiveLearningWorkflow",
    ctx: LoopContext,
    *_args: Any,
    **_kwargs: Any,
) -> list[Atoms]:
    """high_accuracy_eval.done loader: the DFT-labelled structures the
    evaluator saved (high_accuracy_eval_results.xyz), relabelled exactly as
    the step does."""
    labelled = _read_evaluated_structures(
        self.jobs_dict["high_accuracy_evaluation"],
        base_name=ctx.base_name,
        name=_HIGH_ACCURACY_EVALUATION_NAME,
    )
    logger.info("High-accuracy evaluation completed for %d structures.", len(labelled))
    return self._label_new_structures(ctx, labelled)


def _fit_dir(base_name: str, fit_idx: int) -> Path:
    """results/<loop>/training/fit_<i>: where fit *fit_idx* of a loop lives."""
    return Path("results", base_name, _TRAINING_NAME, f"fit_{fit_idx}")


def _load_trained_models(
    self: "ActiveLearningWorkflow",
    ctx: LoopContext,
    seeds: list[int],
    **_kwargs: Any,
) -> list[TrainedModel]:
    """train_mlip.done loader: re-read every fit that has a valid cached
    result (a fit lost after the sentinel was written is skipped)."""
    trainer = self.trainer()
    models = []
    for fit_idx, seed in enumerate(seeds):
        try:
            result = trainer.read_existing_result(_fit_dir(ctx.base_name, fit_idx))
        except (FileNotFoundError, ValueError):
            continue
        models.append(self._trained_model(ctx, fit_idx, seed, result))
    return models


class ActiveLearningWorkflow(ABC):
    """Generic AL workflow. Subclasses declare their settings as class
    attributes and implement run() from the helpers below (see
    docs/how-to/write_a_workflow.md)."""

    #: Registry name (general.al_workflow).
    NAME: ClassVar[str] = ""
    #: general.<KWARGS_KEY> holds this workflow's own settings; None = none.
    KWARGS_KEY: ClassVar[str | None] = None
    #: Defaults for general.<KWARGS_KEY>; also its set of known keys.
    KWARGS_DEFAULTS: ClassVar[dict[str, Any]] = {}
    #: config_type given to structures this workflow adds to the dataset.
    NEW_STRUCTURE_CONFIG_TYPE: ClassVar[str] = "al_generated"

    def __init__(self, jobs_dict: dict):
        self.jobs_dict = jobs_dict
        if jobs_dict.get("dataset_curation"):
            validate_policy(jobs_dict["dataset_curation"])

        general_config = jobs_dict.get("general", {})
        general_kwargs = {**_GENERAL_KWARGS_DEFAULTS, **general_config}

        # The config, not the class a caller happened to import, picks the
        # skeleton: constructing one class with a config naming another
        # would silently run the wrong algorithm.
        configured = general_config.get("al_workflow")
        if configured is not None and self.NAME and configured != self.NAME:
            raise ValueError(
                f"Config selects general.al_workflow={configured!r} but "
                f"{type(self).__name__} is {self.NAME!r}. Build the workflow "
                "from the config instead: `from alomancy import ALomancy; "
                "ALomancy(config).run()`."
            )

        # Every outdated key is reported in one error, so fixing a config
        # takes one pass rather than one restart per key.
        renamed = _find_renamed_keys(jobs_dict)
        removed = _find_removed_keys(jobs_dict)
        if renamed or removed:
            sections = []
            if renamed:
                sections.append(
                    "Config uses renamed or moved key(s); update them:\n  "
                    + "\n  ".join(renamed)
                )
            if removed:
                sections.append(
                    "Config uses removed key(s):\n  " + "\n  ".join(removed)
                )
            raise ValueError("\n".join(sections))
        self.start_mode, self.start_from = _parse_start_from(
            general_config.get("start_from")
        )
        # Without an initialization section nothing is generated, so a cold
        # start would have no data at all.
        if _INITIALIZATION_NAME not in self.jobs_dict and (
            self.start_mode == START_MODE_COLD
        ):
            raise ValueError(
                "A cold start needs an 'initialization' section to generate "
                "the starting data; add one (it may be empty for defaults) or "
                "set general.start_from."
            )
        # Checked here, not at first use: test_ratio is otherwise only read
        # after an AL loop's DFT has finished, hours into a run.
        dataset_config = general_config.get("dataset_kwargs") or {}
        missing = [k for k in _DATASET_KWARGS_REQUIRED if k not in dataset_config]
        if missing:
            raise ValueError(
                "general.dataset_kwargs is missing required "
                f"key(s) {missing} (e.g. test_ratio: 0.1, target_config_types: "
                "['init_MP', 'init_amorphous'])."
            )
        unknown_dataset = sorted(set(dataset_config) - _DATASET_KWARGS_KEYS)
        if unknown_dataset:
            raise ValueError(
                f"Unknown general.dataset_kwargs key(s) {unknown_dataset}; "
                f"allowed: {sorted(_DATASET_KWARGS_KEYS)}."
            )
        self.dataset_kwargs = {**_DATASET_KWARGS_DEFAULTS, **dataset_config}
        workflow_config = (
            general_config.get(self.KWARGS_KEY) or {} if self.KWARGS_KEY else {}
        )
        self.workflow_kwargs = {**self.KWARGS_DEFAULTS, **workflow_config}
        self.training_config = jobs_dict.get("training", {})
        self._phases_run: dict[str, set[str]] = {}
        self.num_of_al_loops = general_kwargs["num_of_al_loops"]
        self.verbose = general_kwargs["verbose"]
        self.start_loop = general_kwargs["start_loop"]
        self.plots = general_kwargs["plots"]
        self.seed = general_kwargs["seed"]
        self._db: GlobalDatabase | None = None
        self._db_path = general_kwargs["db_path"]
        self.remove_redundancy = general_kwargs["remove_redundancy"]
        allow_mixed = general_kwargs["allow_mixed_level_of_theory"]
        if not isinstance(allow_mixed, bool):
            raise ValueError(
                "general.allow_mixed_level_of_theory must be true or false, "
                f"got {allow_mixed!r}."
            )
        self.allow_mixed_level_of_theory = allow_mixed
        # Set by each curation pass; the pre-DFT selection reuses it.
        self._redundancy_tolerance: float | None = None
        self._redundancy_curated = False
        self.redundancy_kwargs = validate_redundancy_kwargs(
            general_config.get("redundancy_kwargs")
        )
        self.train_only = bool(general_kwargs["train_only"])
        self.report = bool(general_kwargs["report"])
        self.report_suggestions = general_kwargs["report_suggestions"]
        for filter_name in ("train_filter", "test_filter"):
            validate_split_filter(general_config.get(filter_name), filter_name)
        self.train_filter = resolve_split_filter(
            general_config.get("train_filter"), "train"
        )
        self.test_filter = resolve_split_filter(
            general_config.get("test_filter"), "test"
        )
        self.force_ceiling = jobs_dict.get("high_accuracy_evaluation", {}).get(
            "force_ceiling", _DEFAULT_FORCE_CEILING
        )
        if self.force_ceiling is not None and (
            isinstance(self.force_ceiling, bool)
            or not isinstance(self.force_ceiling, int | float)
            or not np.isfinite(self.force_ceiling)
            or self.force_ceiling <= 0
        ):
            raise ValueError(
                "high_accuracy_evaluation.force_ceiling must be a positive number "
                f"(eV/Angstrom) or null, got {self.force_ceiling!r}."
            )
        self.max_vdw_volume_ratio = resolve_max_vdw_volume_ratio(
            jobs_dict.get("high_accuracy_evaluation")
        )
        self.vdw_exempt_config_types = resolve_vdw_exempt_config_types(
            jobs_dict.get("high_accuracy_evaluation")
        )
        # Checked now, not when the first bundle is submitted.
        self.dft_bundle_settings = resolve_bundle_settings(
            jobs_dict.get("high_accuracy_evaluation")
        )
        self.mlip_relaxation = resolve_mlip_relaxation(
            (jobs_dict.get("structure_generation") or {}).get("mlip_relaxation")
        )
        self.num_of_structures_per_loop, to_generate = _resolve_structure_counts(
            general_kwargs["num_of_structures_per_loop"],
            jobs_dict.get("structure_generation"),
        )
        self.log_file = general_kwargs["log_file"]
        setup_logging(verbose=self.verbose, log_file=self.log_file)
        # After setup_logging so the warning reaches the console/log file.
        if (
            to_generate is not None
            and to_generate < 2 * self.num_of_structures_per_loop
        ):
            logger.warning(
                "structure_generation.num_of_structures_to_generate (%d) is less "
                "than twice general.num_of_structures_per_loop (%d): the "
                "selector has little to choose from.",
                to_generate,
                self.num_of_structures_per_loop,
                extra={
                    "event": "few_candidates_configured",
                    "data": {
                        "to_generate": to_generate,
                        "per_loop": self.num_of_structures_per_loop,
                    },
                },
            )
        # training.engine: torchsim must be importable and supported by the
        # trainer now, not when the first prediction job runs.
        # The trainer's backend must be installed here (each backend has its
        # own install), and training.engine: torchsim importable and
        # supported by the trainer, now, not when the first job runs.
        training_config = jobs_dict.get("training")
        trainer_name = (
            training_config.get("trainer", "mace")
            if isinstance(training_config, dict)
            else "mace"
        )
        check_trainer_installed(trainer_name)
        if isinstance(training_config, dict):
            validate_engine(training_config, trainer_name)
            validate_lammps_engine(
                training_config, trainer_name, jobs_dict.get("structure_generation")
            )
        self._check_hpc_environments(jobs_dict, trainer_name)
        self._validate_generator_kwargs(jobs_dict.get("structure_generation"))
        self._validate_evaluator_kwargs(jobs_dict.get(_HIGH_ACCURACY_EVALUATION_NAME))
        self._validate_initialiser_kwargs(jobs_dict.get(_INITIALIZATION_NAME))
        self._validate_remote_dft_path_length(
            jobs_dict.get(_HIGH_ACCURACY_EVALUATION_NAME)
        )
        self.external_property_validation = resolve_external_property_validation_config(
            general_config.get(_EXTERNAL_PROPERTY_VALIDATION_KEY)
        )
        # loop -> the remote validation job running in the background
        # (_start_external_property_validation).
        self._validation_jobs: dict[int, tuple[LoopContext, Future]] = {}
        if self.external_property_validation["enabled"]:
            validate_external_property_validation_config(
                self.external_property_validation
            )
            sg_section = jobs_dict.get(_STRUCTURE_GENERATION_NAME) or {}
            if not sg_section.get("hpc") or not sg_section.get("max_time"):
                raise ValueError(
                    f"general.{_EXTERNAL_PROPERTY_VALIDATION_KEY} runs as a remote "
                    "job on structure_generation's HPC profile, with its max_time: "
                    "set structure_generation.hpc and .max_time."
                )
            if recalculate_pairs(
                self.external_property_validation
            ) and not jobs_dict.get(_HIGH_ACCURACY_EVALUATION_NAME):
                raise ValueError(
                    f"general.{_EXTERNAL_PROPERTY_VALIDATION_KEY}.recalculate "
                    "computes QoI references with the high-accuracy evaluator: "
                    "add a high_accuracy_evaluation section."
                )
        # After setup_logging so the warnings reach the console/log file.
        self._warn_about_unread_keys()
        self.validate_settings()

    @staticmethod
    def _check_hpc_environments(jobs_dict: dict, trainer_name: str) -> None:
        """The HPC profiles of the phases that load the model remotely
        (training, structure_generation) must be installed with the
        trainer's backend, and torch-sim for training.engine: torchsim."""
        from alomancy.registry import resolve

        trainer_extra = resolve(
            "mlip_trainer", trainer_name
        ).trainer_class.INSTALL_EXTRA
        training_config = jobs_dict.get("training")
        torchsim = (
            isinstance(training_config, dict)
            and training_config.get("engine", "ase") == "torchsim"
        )
        warned: set[str] = set()
        for phase in ("training", "structure_generation"):
            phase_dict = jobs_dict.get(phase)
            hpc = phase_dict.get("hpc") if isinstance(phase_dict, dict) else None
            if not isinstance(hpc, dict):
                continue
            name = str(hpc.get("hpc_name", "?"))
            if "extras" not in hpc and name not in warned:
                # A profile from before the backends were split: its venv
                # was installed with MACE, so that's what it is taken to
                # have. Said out loud, since nothing in it says so.
                warned.add(name)
                logger.warning(
                    "HPC profile %r has no 'extras', so its environment is "
                    "taken to be a MACE install ([mace], as every venv was "
                    "before ALomancy 1.5). Set extras in "
                    "~/.alomancy/hpc_config.yaml to what the venv has (e.g. "
                    "[mace], [sevennet, torchsim]) and run 'alomancy "
                    "upgrade-hpc'.",
                    name,
                    extra={
                        "event": "hpc_profile_extras_assumed",
                        "data": {"hpc_name": name, "assumed": ["mace"]},
                    },
                )
            check_profile_has_backend(hpc, phase, trainer_extra, torchsim=torchsim)

    def _validate_generator_kwargs(self, sg_config: Any) -> None:
        """Run the structure generator's own construction-time check
        (registry entry validate_kwargs, e.g. EZGA's), which may store its
        resolved settings back into *sg_config*. An unknown generator is
        reported by the config-key check, not here."""
        if not isinstance(sg_config, dict):
            return
        try:
            entry = resolve("structure_generator", sg_config.get("generator", "md"))
        except ValueError:
            return
        validate = getattr(entry, "validate_kwargs", None)
        if validate is not None:
            # As given (possibly empty): a generator that needs the species
            # (EZGA) raises itself; MD's check doesn't use them.
            validate(
                sg_config,
                elements=list(self.jobs_dict.get("general", {}).get("elements") or []),
                seed=self.seed,
            )

    def _evaluator_entry(self) -> Any:
        """The registry entry of high_accuracy_evaluation.evaluator, or
        None when there is no such section or the name is unknown (the
        config-key check reports that)."""
        hae_config = self.jobs_dict.get(_HIGH_ACCURACY_EVALUATION_NAME)
        if not isinstance(hae_config, dict):
            return None
        try:
            return resolve("dft_evaluator", hae_config.get("evaluator", "qe"))
        except ValueError:
            return None

    @property
    def evaluator_supports_periodic(self) -> bool:
        """False for an evaluator without periodic boundary conditions
        (ORCA): initialisation then defaults to non-periodic structures."""
        entry = self._evaluator_entry()
        return True if entry is None else bool(entry.supports_periodic)

    def _evaluator_max_num_of_atoms(self) -> int | None:
        entry = self._evaluator_entry()
        if entry is None:
            return None
        cap: int | None = entry.max_num_of_atoms(
            self.jobs_dict[_HIGH_ACCURACY_EVALUATION_NAME]
        )
        return cap

    def _evaluator_level_of_theory(self) -> Any:
        """The LevelOfTheory the configured evaluator labels with, or None
        without an evaluator."""
        entry = self._evaluator_entry()
        if entry is None:
            return None
        hae_config = self.jobs_dict[_HIGH_ACCURACY_EVALUATION_NAME]
        hpc = hae_config.get("hpc")
        return entry.level_of_theory(hae_config, hpc if isinstance(hpc, dict) else None)

    def _validate_evaluator_kwargs(self, hae_config: Any) -> None:
        """The evaluator's construction-time check (registry entry
        validate_kwargs, e.g. ORCA's: orca_kwargs complete, its parallel
        settings within the HPC profile's node)."""
        entry = self._evaluator_entry()
        validate = getattr(entry, "validate_kwargs", None)
        if validate is None or not isinstance(hae_config, dict):
            return
        hpc = hae_config.get("hpc")
        validate(hae_config, hpc if isinstance(hpc, dict) else None)

    def _validate_initialiser_kwargs(self, init_config: Any) -> None:
        """The initialiser's construction-time check (registry entry
        validate_kwargs): molecule blocks and density ranges, which would
        otherwise fail only once initialisation runs, and warnings for
        densities the blown-up filter would drop (so it gets this run's
        max_vdw_volume_ratio and vdw_exempt_config_types)."""
        if not isinstance(init_config, dict):
            return
        validate = getattr(resolve("initialiser", "default"), "validate_kwargs", None)
        if validate is not None:
            # Not _required_elements: a config without initialisation
            # molecules needs no elements here.
            elements = self.jobs_dict.get("general", {}).get("elements") or []
            validate(
                init_config,
                elements=list(elements),
                max_vdw_volume_ratio=self.max_vdw_volume_ratio,
                vdw_exempt_config_types=self.vdw_exempt_config_types,
                evaluator_supports_periodic=self.evaluator_supports_periodic,
                max_num_of_atoms=self._evaluator_max_num_of_atoms(),
            )

    def _validate_remote_dft_path_length(self, hae_config: Any) -> None:
        """Fail now, not after training and MD, if the longest remote DFT
        run directory this run can produce is too long for the evaluator
        (its registry entry point max_output_dir_len: VASP 240, QE none,
        which skips the check). ase_remote_submitter checks
        the exact paths again before submitting each batch.

        An early warning, not the last word: the per-batch check in
        ase_remote_submitter sees the exact paths. Projected for the
        longest base_name that runs DFT (initialization, and
        al_loop_{num_of_al_loops - 1}: al_loop_{num_of_al_loops} only
        trains), batch_9, a structure index as long as
        num_of_structures_per_loop's (at least 3 digits) and the longer of
        the evaluator's GO/SP job names. Skipped when ExPyRe has no remote
        rundir for the HPC.
        """
        if not isinstance(hae_config, dict):
            return
        hpc = hae_config.get("hpc")
        if not isinstance(hpc, dict) or not hpc.get("hpc_name"):
            return
        remote_rundir = expyre_remote_rundir(hpc["hpc_name"])
        if remote_rundir is None:
            return
        try:
            entry = resolve("dft_evaluator", hae_config.get("evaluator", "qe"))
        except ValueError:
            return  # reported by the config-key check
        if entry.max_output_dir_len is None:
            return
        base_names = []
        if self.num_of_al_loops > 0:
            base_names.append(f"al_loop_{self.num_of_al_loops - 1}")
        init_config = self.jobs_dict.get(_INITIALIZATION_NAME)
        if init_config is not None:
            # The last initialisation stage has the longest name.
            base_names.append(
                stage_name(
                    resolve("initialiser", "default").last_stage(
                        init_config,
                        self.dataset_kwargs["target_config_types"],
                        evaluator_supports_periodic=self.evaluator_supports_periodic,
                    )
                )
            )
        if not base_names:
            return
        base_name = max(base_names, key=len)
        index = int("9" * max(3, len(str(max(self.num_of_structures_per_loop - 1, 0)))))
        job_name = max(
            (dft_job_name(fn, index) for fn in (entry.sp, entry.go)), key=len
        )
        out_dir = str(
            Path(
                "results",
                base_name,
                _HIGH_ACCURACY_EVALUATION_NAME,
                "batch_9",
                f"{ASE_OUTPUT_PREFIX}_{index}",
            )
        )
        check_remote_path_length(
            projected_remote_output_dir(remote_rundir, job_name, out_dir),
            limit=entry.max_output_dir_len,
            remote_rundir=remote_rundir,
            context=(
                f"high_accuracy_evaluation on HPC {hpc['hpc_name']!r} "
                "(longest possible path)"
            ),
        )

    def _warn_about_unread_keys(self) -> None:
        """Warn about every config key the run will never read (configs/
        schema.py): one warning per misplaced key, naming where it is read;
        one for settings of modules the config doesn't select; one listing
        everything else."""
        report = check_config_keys(
            self.jobs_dict, _GENERAL_KNOWN_KEYS, set(_DATASET_KWARGS_KEYS)
        )
        for path, key, elsewhere in report.misplaced:
            logger.warning(
                format_misplaced(path, key, elsewhere),
                extra={
                    "event": "config_key_misplaced",
                    "data": {
                        "key": ".".join((*path, key)),
                        "belongs_in": ".".join(elsewhere[0]),
                    },
                },
            )
        if report.unused:
            logger.warning(
                "Ignoring settings for module(s) this run doesn't use: %s",
                "; ".join(
                    f"{'.'.join((*path, key))} ({why})"
                    for path, key, why in report.unused
                ),
                extra={
                    "event": "config_key_unused",
                    "data": {"keys": [".".join((*p, k)) for p, k, _ in report.unused]},
                },
            )
        if report.ignored:
            keys = [".".join((*path, key)) for path, key, _ in report.ignored]
            logger.warning(
                "Ignoring config key(s) no longer read: %s; remove them.",
                "; ".join(
                    f"{'.'.join((*path, key))} ({why})"
                    for path, key, why in report.ignored
                ),
                extra={"event": "config_key_ignored", "data": {"keys": keys}},
            )
        if report.unrecognised:
            keys = [".".join((*path, key)) for path, key in report.unrecognised]
            logger.warning(
                "Ignoring unrecognised config key(s) %s -- check for typos.",
                ", ".join(keys),
                extra={"event": "config_key_unrecognised", "data": {"keys": keys}},
            )

    @property
    def db(self) -> GlobalDatabase:
        """Lazily constructed from general.db_path on first access -- never
        pays GlobalDatabase's real construction cost (observed ~1-3s) when
        a caller (mainly tests) overrides this with an already-built
        instance via the setter before ever reading it."""
        if self._db is None:
            self._db = GlobalDatabase(self._db_path)
        return self._db

    @db.setter
    def db(self, value: GlobalDatabase) -> None:
        self._db = value

    # -- Phase/loop bookkeeping --

    def _phase_done(self, base_name: str, phase: str) -> bool:
        return Path("results", base_name, f"{phase}.done").exists()

    def _mark_phase_done(self, base_name: str, phase: str) -> None:
        sentinel = Path("results", base_name, f"{phase}.done")
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text(datetime.now().isoformat() + "\n")
        logger.debug("Phase %s marked complete for %s.", phase, base_name)

    def _last_complete_loop(self) -> int:
        last = -1
        for loop in range(self.num_of_al_loops):
            if (Path("results", f"al_loop_{loop}") / "loop.done").exists():
                last = loop
            else:
                break
        return last

    def display_workflow_summary(self) -> None:
        lines: list[str] = [
            "",
            "=" * 70,
            f"ALomancy Workflow Summary (v{__version__})",
            "=" * 70,
        ]
        general_dict = self.jobs_dict.get("general")
        if general_dict is not None:
            lines.append("")
            lines.append("--- General ---")
            effective_general = _resolve_effective_phase_dict("general", general_dict)
            for key, value in _flatten_settings(effective_general):
                marker = (
                    "  [user-specified]"
                    if _is_user_specified(general_dict, key)
                    else ""
                )
                lines.append(f"  {key}: {value}{marker}")

        hpc_usage: dict[str, dict] = {}
        for phase, heading in _PHASE_LABELS.items():
            phase_dict = self.jobs_dict.get(phase)
            # Not `if not phase_dict`: an empty-but-present section (e.g.
            # "initialization: {}", now valid -- every one of its settings
            # defaults to enabled) must still show its resolved defaults,
            # not be silently skipped. Only a genuinely absent section key
            # (phase_dict is None) is skipped here.
            if phase_dict is None:
                continue
            lines.append("")
            lines.append(f"--- {heading} ({phase_dict.get('name', phase)}) ---")
            # Shows the fully-resolved effective config (per-module
            # defaults merged in, not just what's in self.jobs_dict) --
            # see _resolve_effective_phase_dict's docstring for exactly
            # what is and isn't covered. Values the user actually wrote
            # are marked explicitly; unmarked lines are values filled in
            # purely from a module's own defaults.
            effective_phase_dict = _resolve_effective_phase_dict(
                phase,
                phase_dict,
                evaluator_supports_periodic=self.evaluator_supports_periodic,
            )
            if phase == _HIGH_ACCURACY_EVALUATION_NAME and (
                level := self._evaluator_level_of_theory()
            ):
                lines.append(f"  level of theory: {level.label()}")
            for key, value in _flatten_settings(effective_phase_dict):
                # max_time is never marked either way (see
                # _resolve_effective_phase_dict's docstring): it's already
                # been defaulted-or-not by config_dictionaries.py, in
                # place, before this workflow object even existed, so
                # there's no way to tell here which one happened.
                marker = (
                    "  [user-specified]"
                    if key != "max_time" and _is_user_specified(phase_dict, key)
                    else ""
                )
                lines.append(f"  {key}: {value}{marker}")
            hpc = phase_dict.get("hpc")
            if hpc:
                name = (
                    hpc.get("hpc_name", "<unnamed>")
                    if isinstance(hpc, dict)
                    else str(hpc)
                )
                entry = hpc_usage.setdefault(
                    name,
                    {"profile": hpc if isinstance(hpc, dict) else {}, "phases": []},
                )
                entry["phases"].append(heading)

        lines.append("")
        lines.append("--- HPC Profiles ---")
        if hpc_usage:
            rows = []
            for name, entry in hpc_usage.items():
                # Same row builder as `alomancy list-hpc`, narrowed to the
                # columns that matter at run start.
                full = hpc_profile_row(name, entry["profile"], check_remote=True)
                rows.append(
                    {
                        **{k: full[k] for k in _SUMMARY_HPC_COLUMNS},
                        "job_types": "\n".join(entry["phases"]),
                    }
                )
            lines.append(format_table(rows))
        else:
            lines.append("  No HPC profiles configured.")
        lines.append("=" * 70)
        logger.info("\n".join(lines))

    def selector_description(self) -> str:
        """How this workflow picks structures, for the live panel's
        Settings table (the per-loop count is added by panel_run_info)."""
        return self.NAME.replace("_", " ")

    def panel_run_info(self) -> dict[str, Any]:
        """The live panel's static run details and Settings rows (see
        remote_submission/progress.py)."""

        def hpc_of(section: str) -> str:
            hpc = (self.jobs_dict.get(section) or {}).get("hpc")
            if isinstance(hpc, dict):
                return str(hpc.get("hpc_name", "remote"))
            return str(hpc) if hpc else "local"

        generation = self.jobs_dict.get("structure_generation") or {}
        generator = generation.get("generator", "md")
        effective = _resolve_effective_phase_dict("structure_generation", generation)
        generator_info = " · ".join(
            [
                progress.display_name(generator),
                *_describe_kwargs(
                    effective.get(f"{generator}_kwargs") or {},
                    {"temperature": " K", "steps": ""},
                ),
            ]
        )
        evaluation = self.jobs_dict.get("high_accuracy_evaluation") or {}
        trainer = self.training_config.get("trainer", "mace")
        settings = [
            {
                "block": "selector",
                "information": f"{self.selector_description()} · "
                f"{self.num_of_structures_per_loop} structures/loop",
                "hpc": "",
            },
            {
                "block": "trainer",
                "information": progress.display_name(trainer),
                "hpc": hpc_of("training"),
            },
            {
                "block": "generator",
                "information": generator_info,
                "hpc": hpc_of("structure_generation"),
            },
            {
                "block": "evaluator",
                "information": progress.display_name(evaluation.get("evaluator", "qe")),
                "hpc": hpc_of("high_accuracy_evaluation"),
            },
        ]
        cwd = Path.cwd()
        try:
            directory = "~/" + str(cwd.relative_to(Path.home()))
        except ValueError:
            directory = str(cwd)
        return {
            "name": cwd.name,
            "directory": directory,
            "workflow": self.NAME,
            "num_of_al_loops": self.num_of_al_loops,
            "elements": list(
                (self.jobs_dict.get("general") or {}).get("elements") or []
            ),
            "settings": settings,
        }

    def _recheck_lammps(self) -> None:
        """With training.engine: lammps, rerun the structure_generation
        profile's LAMMPS probe over ssh (a module or venv may have changed
        since 'alomancy setup-lammps'): a run never finds out in its first
        MD job."""
        training = self.jobs_dict.get("training") or {}
        if training.get("engine") != "lammps":
            return
        hpc = (self.jobs_dict.get("structure_generation") or {}).get("hpc")
        if not isinstance(hpc, dict):
            return
        from alomancy.cli.setup_lammps import run_probe
        from alomancy.mlip.lammps_engine import lammps_pre_cmds

        name = hpc.get("hpc_name", "?")
        report, problem = run_probe(hpc, lammps_pre_cmds(hpc))
        if report is None or not report.get("ok"):
            details = problem or "; ".join(report.get("problems") or [])  # type: ignore[union-attr]
            raise RuntimeError(
                f"LAMMPS on HPC profile {name!r} no longer passes its probe: "
                f"{details}. Fix it, or rerun 'alomancy setup-lammps {name}'."
            )
        logger.info(
            "LAMMPS on %s: version %s, KOKKOS %s, ML-IAP for %s.",
            name,
            report.get("version"),
            ", ".join(report.get("kokkos") or []),
            ", ".join(report.get("backends") or []),
        )

    def pre_run_checks(self) -> None:
        acquire_local_expyre_lock()
        self.display_workflow_summary()
        hpc_profiles = _collect_hpc_profiles(self.jobs_dict)
        if not (
            os.getenv("ALOMANCY_TEST_MODE") == "1"
            or os.getenv("ALOMANCY_MOCK_EXTERNAL") == "1"
        ):
            check_expyre_systems(hpc_profiles)
        if own_master_enabled():
            # The run's own ssh master per host (utils/ssh_master.py),
            # logged in here while whoever launched the run is watching.
            hosts = {
                name: host
                for name in hpc_profiles
                if (host := resolve_hpc_host(name)) is not None
            }
            with progress.terminal_handoff():
                start_run_masters(Path.cwd(), hosts)
        else:
            ensure_ssh_connectivity(hpc_profiles)
        if not (
            os.getenv("ALOMANCY_TEST_MODE") == "1"
            or os.getenv("ALOMANCY_MOCK_EXTERNAL") == "1"
        ):
            self._recheck_lammps()
            use_noninteractive_ssh()
            # Before anything is submitted: the jobs an earlier process left
            # queued, so a batch that submits them again is named.
            try:
                reconnect.record_previous_jobs()
            except Exception as error:  # a diagnostic only; never fatal
                logger.debug("Could not read the previous run's jobs: %s", error)
        progress.TRACKER.set_run_info(self.panel_run_info())
        progress.TRACKER.set_best_model(_read_best_model_metadata())

        latest_version = _fetch_latest_pypi_version()
        if latest_version is None:
            return

        current_major, current_minor = __version_tuple__[0], __version_tuple__[1]
        try:
            latest_tuple = tuple(int(part) for part in latest_version.split(".")[:3])
        except ValueError:
            logger.debug(
                "Could not parse latest PyPI version %r; skipping version check.",
                latest_version,
            )
            return
        latest_major, latest_minor = latest_tuple[0], latest_tuple[1]

        if latest_major > current_major:
            raise RuntimeError(
                f"Installed alomancy version {__version__} is a major release "
                f"behind the latest available version {latest_version}. "
                "Breaking changes are likely — please upgrade "
                "(`pip install -U alomancy`) before running."
            )
        if latest_major == current_major and latest_minor > current_minor:
            logger.warning(
                "Installed alomancy version %s is a minor release behind the "
                "latest available version %s. Consider upgrading "
                "(`pip install -U alomancy`).",
                __version__,
                latest_version,
            )

    def _import_xyz(self, path: str, split: str | None = None) -> int:
        """Import one extxyz file into the global DB (start_from warm starts).

        Labels are normalized first (utils/import_structures.normalize_
        metadata, honouring start_from.metadata_map), which also drops the
        writing run's splits/flags; structures with elements outside
        general.elements are then dropped (filter_by_elements), before any
        redundancy or train/test filtering can see them. *split* tags every structure (train_xyz/
        test_xyz); None leaves them for the split rule. Idempotent: the
        file's sha256 is stored on each structure and a file already
        imported is skipped.
        """
        digest = file_sha256(path)
        if self.db.is_imported(digest, "source_dataset_sha256"):
            logger.info("%s already imported (sha256=%s); skipping.", path, digest)
            return 0
        atoms_list = normalize_metadata(
            read_structures(path),
            self.start_from.get("metadata_map"),
            source=str(path),
        )
        atoms_list = filter_by_elements(
            atoms_list, self._required_elements(), source=str(path)
        )
        for atoms in atoms_list:
            atoms.info["source_dataset_sha256"] = digest
            atoms.info.setdefault("domain", structure_domain(atoms))
            if split is not None:
                atoms.info["split"] = split
        added = int(self.db.add_structures(atoms_list, skip_duplicates=True))
        self.db.record_import(digest, added)
        skipped = len(atoms_list) - added
        logger.info(
            "Imported %s: %d structure(s) added%s.",
            path,
            added,
            f", {skipped} duplicate(s) skipped" if skipped else "",
        )
        return added

    def _required_elements(self) -> list[str]:
        elements = self.jobs_dict.get("general", {}).get("elements")
        if not elements:
            raise ValueError(
                "general.elements is required (list of atomic symbols, e.g. "
                '["C", "O"]).'
            )
        return list(elements)

    def _import_start_data(self) -> None:
        """Bring general.start_from's data into the global DB. Every mode
        then continues through the same DB-driven initialization.

        Databases are imported first, then train_xyz/test_xyz, then xyz,
        each list in order. Exact-duplicate types (IsolatedAtom, init_MP)
        keep the first import's copy, so a former run's isolated-atom
        energies win over an xyz file's."""
        for path in self.start_from.get("database", []):
            self.db.import_from_database(path, elements=self._required_elements())
        for path in self.start_from.get("train_xyz", []):
            self._import_xyz(path, split="train")
        for path in self.start_from.get("test_xyz", []):
            self._import_xyz(path, split="test")
        for path in self.start_from.get("xyz", []):
            self._import_xyz(path)
        logger.info(
            "Start mode: %s (global DB now holds %d structures).",
            self.start_mode,
            self.db.size,
        )

    def _check_database_against_evaluator(self) -> None:
        """One pass over the global DB before anything is generated:

        - raise when it holds labels from a different code than the
          configured evaluator's: absolute energies of different codes
          (all-electron or pseudopotential, different pseudopotentials)
          never share a scale. general.allow_mixed_level_of_theory turns
          this into the warning below;
        - warn (level_of_theory_mismatch) for labels from the same code at
          a different level of theory (functional, basis, ...);
          precision-only differences (k-points, smearing, SCF threshold)
          are logged at info;
        - structures from before the stamp count as unknown: a warning
          (level_of_theory_unknown) while nothing in the database carries
          the current level (a new run, or one that just switched
          evaluator), an info line after that;
        - raise when the evaluator has no periodic boundary conditions
          (ORCA) and the DB holds periodic structures: they would seed
          structure generation, and the first loop's evaluation would
          fail on the periodic candidates hours in.
        """
        entry = self._evaluator_entry()
        if entry is None or self.db.size == 0:
            return
        level = self._evaluator_level_of_theory()
        current = level.to_dict()
        current_id = level.identity_id()
        other_ids: dict[str, int] = {}
        other_levels: dict[str, dict] = {}
        precision_only = 0
        unknown = 0
        current_count = 0
        periodic: dict[str, int] = {}
        for atoms in self.db.get_all_as_atoms():
            if atoms.pbc.any():
                ct = str(atoms.info.get("config_type", "unknown"))
                periodic[ct] = periodic.get(ct, 0) + 1
            stored_id = stored_identity_id(atoms.info)
            if stored_id is None:
                unknown += 1
            elif stored_id != current_id:
                other_ids[stored_id] = other_ids.get(stored_id, 0) + 1
                if stored_id not in other_levels:
                    try:
                        other_levels[stored_id] = json.loads(
                            str(atoms.info.get(LEVEL_OF_THEORY_KEY, "{}"))
                        )
                    except json.JSONDecodeError:
                        other_levels[stored_id] = {}
            else:
                current_count += 1
                if atoms.info.get(LEVEL_OF_THEORY_KEY) != level.to_json():
                    precision_only += 1
        if periodic and not entry.supports_periodic:
            raise ValueError(
                "high_accuracy_evaluation's evaluator has no periodic boundary "
                f"conditions, but the global database holds "
                f"{sum(periodic.values())} periodic structures (config_type: "
                + ", ".join(f"{k} {v}" for k, v in sorted(periodic.items()))
                + "), e.g. from general.start_from. They would seed structure "
                "generation and make periodic candidates the evaluator can't "
                "label. Start from non-periodic data only (pbc False)."
            )
        other_codes = {
            i: other_levels[i].get("code")
            for i in other_ids
            if other_levels[i].get("code") != level.code
        }
        if other_codes and not self.allow_mixed_level_of_theory:
            raise ValueError(
                "The global database holds labels from another code than "
                f"the configured evaluator ({level.code}): "
                + "; ".join(
                    f"{other_ids[i]} structure(s) from "
                    f"{other_codes[i] or 'an unknown code'} (id {i})"
                    for i in sorted(other_codes)
                )
                + ". Energies from different codes are on different scales "
                "(e.g. all-electron vs pseudopotential), so training on both "
                "breaks the model. Start from a database labelled with "
                f"{level.code}, relabel those structures, or set "
                "general.allow_mixed_level_of_theory: true to train on both "
                "anyway (a warning instead)."
            )
        if other_ids:
            details = "; ".join(
                f"{n} structure(s) with id {i} (differs in "
                f"{', '.join(differing_fields(other_levels[i], current)) or '?'})"
                for i, n in sorted(other_ids.items())
            )
            logger.warning(
                "The global database holds labels from a different level of "
                "theory than the configured evaluator's (%s, id %s): %s. Their "
                "energies are on a different scale; training on both mixes "
                "them. Start from a database labelled at this level of theory, "
                "or relabel those structures.",
                level.label(),
                current_id,
                details,
                extra={
                    "event": "level_of_theory_mismatch",
                    "data": {"current": current_id, "others": other_ids},
                },
            )
        if precision_only:
            logger.info(
                "%d structure(s) in the global database were labelled at this "
                "level of theory with different precision settings (k-points, "
                "smearing, SCF threshold or numerical grids).",
                precision_only,
            )
        if unknown and not current_count:
            logger.warning(
                "%d structure(s) in the global database carry no level of "
                "theory (labelled before it was recorded, or imported), and "
                "none carries the configured evaluator's (%s). Check they "
                "were labelled with the same code and settings: energies "
                "from another code are on another scale.",
                unknown,
                level.label(),
                extra={
                    "event": "level_of_theory_unknown",
                    "data": {"n": unknown, "current": current_id},
                },
            )
        elif unknown:
            logger.info(
                "%d structure(s) in the global database carry no level of "
                "theory (labelled before it was recorded, or imported).",
                unknown,
            )

    # -- Initialiser -> evaluator orchestration (decision 10) --

    def _write_initial_surface_energies(self, surface: dict, work_dir: Path) -> None:
        """The DFT surface energies and Wulff shapes of the surface
        initialisation's slabs: surface_energies.json and, with plots, the
        figures in plots/ of *work_dir*. Recomputed from the database at
        every start (no DFT); a failure is logged and never stops the run."""
        from alomancy.external_property_validation.qoi import surface_energy

        try:
            slabs = [
                s
                for s in self.db.get_structures_by_config_type([SURFACE_CONFIG_TYPE])
                if "REF_energy" in s.info
            ]
            results = surface_energy.initial_surface_energies(
                surface_bulks(self.db, surface), slabs, surface
            )
            if not results:
                return
            path = work_dir / SURFACE_ENERGIES_FILE
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(results, indent=2))
            os.replace(tmp, path)
            if self.plots:
                for result in results.values():
                    surface_energy.plot(result, work_dir / "plots")
        except Exception as exc:
            logger.warning(
                "Could not write the initial surface energies: %s",
                exc,
                extra={
                    "event": "initial_surface_energies_failed",
                    "data": {"error": str(exc)},
                },
            )
            return
        logger.info(
            "DFT surface energies of %d bulk structure(s) written to %s.",
            len(results),
            path,
        )

    def _initialize_training_set(
        self, base_name: str
    ) -> tuple[list[Atoms], list[Atoms]]:
        work_dir = Path("results", base_name)
        work_dir.mkdir(exist_ok=True, parents=True)
        init_config = self.jobs_dict.get(_INITIALIZATION_NAME)

        self._import_start_data()
        self._check_database_against_evaluator()

        initialiser_entry = resolve("initialiser", "default")
        elements = self._required_elements()

        if self.db.size > 0:
            logger.info(
                "Global DB has %d existing structures; reading those in first.",
                self.db.size,
            )

        # No initialization section: use the imported data as is.
        if init_config is None:
            logger.info(
                "No initialization section; skipping generation and DFT "
                "(global DB holds %d structures).",
                self.db.size,
            )
        else:
            target_config_types = self.dataset_kwargs["target_config_types"]
            n_stages = initialiser_entry.last_stage(
                init_config,
                target_config_types,
                evaluator_supports_periodic=self.evaluator_supports_periodic,
            )
            ran = False
            for stage in range(1, n_stages + 1):
                ran |= self._run_initialization_stage(
                    initialiser_entry,
                    stage,
                    n_stages,
                    base_name if stage == 1 else stage_name(stage),
                    init_config,
                    elements,
                )
            if not ran:
                logger.info(
                    "All initialization targets already met in global DB "
                    "(%d structures). Skipping generation and DFT.",
                    self.db.size,
                )
            surface = resolve_surface_kwargs(init_config.get("surface_kwargs"))
            if surface["enabled"]:
                self._write_initial_surface_energies(surface, work_dir)

        all_evaluated = self.db.get_all_as_atoms()
        # Structures that already carry a split (train_xyz/test_xyz imports,
        # a former run's database) keep it; only untagged ones are split
        # here. Other tags (e.g. "diagnostic") stay out of both sets.
        pre_train = [a for a in all_evaluated if a.info.get("split") == "train"]
        pre_test = [a for a in all_evaluated if a.info.get("split") == "test"]
        untagged = [a for a in all_evaluated if not a.info.get("split")]
        if pre_train or pre_test:
            logger.info(
                "Keeping existing split tags: %d train / %d test; splitting %d "
                "untagged structure(s).",
                len(pre_train),
                len(pre_test),
                len(untagged),
            )
        new_train, new_test = self._split_untagged(untagged, self.dataset_kwargs)
        train_xyzs = pre_train + new_train
        test_xyzs = pre_test + new_test

        target_config_types = set(self.dataset_kwargs["target_config_types"])
        if (
            self.start_from.get("xyz")
            and not test_xyzs
            and EXTERNAL_CONFIG_TYPE not in target_config_types
            and any(a.info.get("config_type") == EXTERNAL_CONFIG_TYPE for a in untagged)
        ):
            raise ValueError(
                "No test set could be formed from general.start_from.xyz: its "
                f"structures have no config_type and were labelled "
                f"{EXTERNAL_CONFIG_TYPE!r}, which is not in "
                "general.dataset_kwargs.target_config_types. "
                "Either give some structures a config_type (in the file, or map "
                "an existing key with general.start_from.metadata_map."
                "config_type) and list it in target_config_types, or add "
                f"{EXTERNAL_CONFIG_TYPE!r} to target_config_types explicitly."
            )

        write(work_dir / "train_set.xyz", train_xyzs, format="extxyz")
        write(work_dir / "test_set.xyz", test_xyzs, format="extxyz")

        config_types_in_train = {
            atoms.info["config_type"]
            for atoms in train_xyzs
            if "config_type" in atoms.info
        }
        logger.info("Config types in training set: %s", config_types_in_train)
        return train_xyzs, test_xyzs

    def _run_initialization_stage(
        self,
        initialiser_entry: Any,
        stage: int,
        n_stages: int,
        base_name: str,
        init_config: dict,
        elements: list[str],
    ) -> bool:
        """Generate, evaluate and store what initialisation *stage* still
        needs (initialize/stages.py); False when it needs nothing. Stage 1
        is the blocks that need nothing else; a later stage builds on the
        relaxed structures the stages before it stored in the database."""
        target_config_types = self.dataset_kwargs["target_config_types"]
        needs = initialiser_entry.compute_needs(
            self.db,
            init_config,
            elements,
            evaluator_supports_periodic=self.evaluator_supports_periodic,
            stage=stage,
            target_config_types=target_config_types,
        )
        if not _needs_anything(needs):
            return False
        work_dir = Path("results", base_name)
        work_dir.mkdir(exist_ok=True, parents=True)
        if stage == 1:
            logger.info(
                "DB check: %d structure(s) already evaluated. Generating missing "
                "structures: %d isolated atoms, %d dimers, %d trimers, %d amorphous, "
                "%d molecules, %d boxes of molecules, %d crystal structures.",
                self.db.size,
                len(needs["isolated_atoms"]),
                sum(needs["dimer_override"].values()),
                sum(needs["trimer_override"].values()),
                needs["amorphous_override"],
                sum(needs.get("molecule_override", {}).values()),
                sum(needs.get("box_override", {}).values()),
                sum(len(v) for v in (needs.get("crystal_override") or {}).values()),
            )
        logger.info(
            "Initialisation stage %d of %d (results/%s): %s.",
            stage,
            n_stages,
            base_name,
            _describe_needs(needs),
            extra={
                "event": "initialization_stage_started",
                "data": {"stage": stage, "needs": _describe_needs(needs)},
            },
        )

        if evaluation_done(base_name):
            # The stage's DFT already ran: the orchestrator would
            # return its cached results whatever is generated now, so the
            # unmet needs (structures dropped before DFT, e.g. blown-up
            # amorphous cells, or failed DFT jobs) are never evaluated.
            # Regenerating them only made every restart reload, and
            # re-add, the same results.
            logger.warning(
                "Initialization DFT already finished, but these needs are "
                "still unmet: %s. They were dropped before DFT (e.g. "
                "blown-up cells) or their DFT failed, and are not retried. "
                "Fix the initialization settings and delete "
                "results/%s/high_accuracy_eval.done to evaluate the "
                "missing ones, or disable those blocks.",
                _describe_needs(needs),
                base_name,
                extra={
                    "event": "initialization_needs_unmet",
                    "data": {"needs": _describe_needs(needs), "stage": stage},
                },
            )
            high_accuracy_structures = _read_evaluated_structures(
                self.jobs_dict["high_accuracy_evaluation"],
                base_name=base_name,
                name=_HIGH_ACCURACY_EVALUATION_NAME,
            )
        else:
            generated_atoms_list = None
            if stage == 1 and init_config.get("read_generated_file") is not None:
                generated_atoms_list = read_atoms_file_if_enabled(
                    True, work_dir / init_config["read_generated_file"]
                )
                if generated_atoms_list:
                    logger.info(
                        "Read %d pre-generated structures from file: %s",
                        len(generated_atoms_list),
                        init_config["read_generated_file"],
                    )

            if not generated_atoms_list:
                generated_atoms_list = initialiser_entry.generate(
                    init_config,
                    base_name=base_name,
                    name=_INITIALIZATION_NAME,
                    elements=elements,
                    hpc=init_config.get("hpc"),
                    max_time=init_config.get("max_time"),
                    needs=needs,
                    target_config_types=target_config_types,
                    seed=self.seed,
                    evaluator_supports_periodic=self.evaluator_supports_periodic,
                    stage=stage,
                )

            if not generated_atoms_list:
                if stage > 1:
                    logger.info("Initialisation stage %d generated nothing.", stage)
                    return False
                raise ValueError(
                    "No structures were generated. Check initialization configuration."
                )
            self._check_projected_test_set(
                generated_atoms_list,
                projected=(
                    initialiser_entry.projected_test_counts(
                        init_config,
                        # Blown-up cells never reach DFT, so nothing is
                        # derived from them.
                        [
                            a
                            for a in generated_atoms_list
                            if not is_blown_up(
                                a,
                                self.max_vdw_volume_ratio,
                                self.vdw_exempt_config_types,
                            )
                        ],
                        target_config_types,
                        evaluator_supports_periodic=self.evaluator_supports_periodic,
                    )
                    if stage < n_stages
                    else None
                ),
            )

            high_accuracy_structures = _evaluator_orchestrate(
                generated_atoms_list,
                self.jobs_dict["high_accuracy_evaluation"],
                base_name=base_name,
                name=_HIGH_ACCURACY_EVALUATION_NAME,
                hpc=self.jobs_dict["high_accuracy_evaluation"]["hpc"],
                max_time=self.jobs_dict["high_accuracy_evaluation"]["max_time"],
                allow_relaxation=True,
            )
            if stage < n_stages:
                self._warn_failed_parents(
                    generated_atoms_list, high_accuracy_structures or [], stage
                )

        if not high_accuracy_structures:
            raise ValueError(
                "No high-accuracy structures returned. Check HPC configuration "
                "and make sure remote jobs are running correctly."
            )

        logger.info(
            "config_type of first evaluated structure: %s",
            high_accuracy_structures[0].info.get("config_type"),
        )

        # The starting frames of the initial structures' geometry
        # optimisations go in too; the train/test filters decide later.
        high_accuracy_structures = clean_structures(
            high_accuracy_structures + read_initial_frames(base_name),
            base_name,
            override_config_type=False,
            already_computed=True,
        )
        added = self.db.add_structures(
            high_accuracy_structures,
            skip_duplicates=True,
            config_types_to_dedup=_DEFAULT_DEDUP_CONFIG_TYPES,
        )
        logger.info(
            "Added %d new structure(s) to the global database.",
            added,
            extra={
                "event": "initialization_stage_done",
                "data": {"stage": stage, "added": added},
            },
        )
        return True

    def _warn_failed_parents(
        self, generated: list[Atoms], evaluated: list[Atoms], stage: int
    ) -> None:
        """Warn about the target structures of *stage* without a DFT result
        (failed, or dropped before DFT): the next stage builds nothing on
        them."""
        parent_types = set(
            parent_config_types(self.dataset_kwargs["target_config_types"], stage + 1)
        )
        init_config = self.jobs_dict.get(_INITIALIZATION_NAME) or {}
        if stage + 1 == SURFACE_STAGE and (init_config.get("surface_kwargs") or {}).get(
            "enabled"
        ):
            # The bulks surfaces are cut from (initialize/surfaces.py).
            parent_types |= {"init_MP", "init_surface_bulk"}
        done = {str(a.info.get("dft_input_digest")) for a in evaluated}
        failed = [
            a
            for a in generated
            if a.info.get("config_type") in parent_types
            and dft_input_digest(a) not in done
        ]
        if not failed:
            return
        logger.warning(
            "%d target structure(s) of initialisation stage %d have no DFT "
            "result (failed, or dropped before DFT): stage %d builds nothing "
            "on them (no stretch/compress or rattled copies, no slabs) (%s).",
            len(failed),
            stage,
            stage + 1,
            ", ".join(sorted({a.get_chemical_formula() for a in failed})),
            extra={
                "event": "initialization_parent_failed",
                "data": {"stage": stage, "n": len(failed)},
            },
        )

    def _split_untagged(
        self, structures: list[Atoms], dataset_kwargs: dict
    ) -> tuple[list[Atoms], list[Atoms]]:
        """Split structures with no split tag: test_ratio of the
        target_config_types pool goes to test, everything else to train
        (grouped by split_group instead when grouped_splits is set)."""
        if not structures:
            return [], []
        if dataset_kwargs["grouped_splits"]:
            grouped: tuple[list[Atoms], list[Atoms]] = grouped_split(
                structures, dataset_kwargs["test_ratio"], self.seed
            )
            return grouped

        target_config_types = test_eligible_config_types(
            dataset_kwargs["target_config_types"]
        )
        eligible_test_structures: list[Atoms] = []
        always_train_structures: list[Atoms] = []
        for atoms in structures:
            (
                eligible_test_structures
                if atoms.info.get("config_type") in target_config_types
                else always_train_structures
            ).append(atoms)

        if not eligible_test_structures:
            logger.warning(
                "No eligible test structures found for the specified "
                "target_config_types. All structures will be used for training."
            )
            return structures, []

        eligible_train, test_xyzs = split_atoms_list_into_test_and_train(
            eligible_test_structures,
            dataset_kwargs["test_ratio"],
            self.seed,
        )
        train_config_types = {a.info.get("config_type", "") for a in eligible_train}
        eligible_config_types = {
            a.info.get("config_type", "") for a in eligible_test_structures
        }
        missing_types = eligible_config_types - train_config_types
        if missing_types:
            for config_type in missing_types:
                idx = next(
                    i
                    for i, a in enumerate(test_xyzs)
                    if a.info.get("config_type", "") == config_type
                )
                eligible_train.append(test_xyzs.pop(idx))
            logger.warning(
                "Reserved one structure from each of %s for training to "
                "avoid entirely excluding these config_types from "
                "train_atoms_list.",
                sorted(missing_types),
            )
        if not test_xyzs:
            # Reserving left the test set empty (e.g. one init_MP and a few
            # of its stretch/compress copies): move one structure of a type
            # that still has another in training.
            counts: dict[str, int] = {}
            for a in eligible_train:
                ct = a.info.get("config_type", "")
                counts[ct] = counts.get(ct, 0) + 1
            spare = next(
                (
                    i
                    for i, a in enumerate(eligible_train)
                    if counts[a.info.get("config_type", "")] > 1
                ),
                None,
            )
            if spare is not None:
                test_xyzs.append(eligible_train.pop(spare))
            else:
                logger.warning(
                    "The test set is empty: every test-eligible config_type "
                    "(%s) has a single structure, kept for training.",
                    sorted(eligible_config_types),
                )
        return always_train_structures + eligible_train, test_xyzs

    def _check_projected_test_set(
        self, generated: list[Atoms], projected: dict[str, int] | None = None
    ) -> None:
        """Before an initialisation stage's DFT: count the structures that
        can go to the test set (target_config_types and the structures
        derived from them, test-tagged ones already in the database, newly
        generated ones the blown-up filter won't drop, and *projected*:
        {config_type: count} the later stages will derive from these).
        Raises below 2 (one stays in training, so the test set would be
        empty and training could never start); warns few_target_structures
        below 5."""
        if self.dataset_kwargs["grouped_splits"]:
            return  # the test set is chosen by split_group, not config_type
        eligible_types = test_eligible_config_types(
            self.dataset_kwargs["target_config_types"]
        )
        max_ratio = self.max_vdw_volume_ratio
        exempt = self.vdw_exempt_config_types
        counts: dict[str, int] = {}
        for atoms in self.db.get_all_as_atoms():
            ct = str(atoms.info.get("config_type", ""))
            if ct in eligible_types or atoms.info.get("split") == "test":
                counts[ct] = counts.get(ct, 0) + 1
        for atoms in generated:
            ct = str(atoms.info.get("config_type", ""))
            if ct in eligible_types and not is_blown_up(atoms, max_ratio, exempt):
                counts[ct] = counts.get(ct, 0) + 1
        for ct, n in (projected or {}).items():
            if ct in eligible_types:
                counts[ct] = counts.get(ct, 0) + n
        total = sum(counts.values())
        if total >= 5:
            return
        found = ", ".join(f"{n} {ct}" for ct, n in sorted(counts.items())) or "none"
        advice = (
            "Enable initialization.rattle_target_structures (1-atom cells are "
            "rattled as 2x2x2 supercells), raise stretch_compress_targets_kwargs"
            ".num_of_stretch_compress_per_target, add config_types to "
            "general.dataset_kwargs.target_config_types (e.g. init_amorphous at "
            "a realistic density), or add structures through general.start_from."
        )
        if total < 2:
            raise ValueError(
                f"Initialisation would leave at most {total} structure(s) that "
                f"can go to the test set ({found}; target_config_types "
                f"{sorted(self.dataset_kwargs['target_config_types'] or [])} and "
                "their stretch/compress and rattled copies, after dropping "
                "blown-up cells). One is always kept for training, so the test "
                "set would be empty and training could not start. " + advice
            )
        logger.warning(
            "Initialisation gives only %d structure(s) that can go to the test "
            "set (%s): the test errors will rest on very few structures. %s",
            total,
            found,
            advice,
            extra={
                "event": "few_target_structures",
                "data": {"total": total, "counts": counts},
            },
        )

    def _apply_split_filters(self) -> None:
        """Re-flag train/test structures against general.train_filter /
        general.test_filter. Always runs (a disabled filter clears old
        flags), before curation and redundancy removal, so those only see
        structures that pass the filters."""
        apply_split_filter(self.db, "train", self.train_filter)
        apply_split_filter(self.db, "test", self.test_filter)

    def _update_best_model(self, base_name: str, num_of_models: int) -> None:
        """Copy this loop's best model (chosen as for structure generation,
        see rank_committee) to results/best_model/ALomancy_best_model.<its own suffix>,
        replacing the previous loop's, with model_metadata.json alongside
        holding its errors per split and per config_type.

        The compiled model comes from the trainer's own read_existing_result
        (trainer-agnostic). Anything missing -- no evaluations, no compiled
        model -- logs a warning and leaves the previous best model in place;
        it never fails the AL loop.
        """
        committee_dir = Path("results", base_name, _TRAINING_NAME)
        fit_dirs = {
            i: committee_dir / f"fit_{i}"
            for i in range(num_of_models)
            if (committee_dir / f"fit_{i}" / "evaluation_metrics.json").exists()
        }
        if not fit_dirs:
            logger.warning(
                "No evaluated models in %s; best_model not updated.",
                committee_dir,
            )
            return
        try:
            best_fit, _, split_used = rank_committee(
                fit_dirs, label=f"best_model update for {base_name!r}"
            )
        except RuntimeError as exc:
            logger.warning("best_model not updated: %s", exc)
            return

        compiled_path = self.trainer().deployable_model_path(fit_dirs[best_fit])
        if compiled_path is None:
            logger.warning(
                "fit_%d of %s has no deployable (e.g. compiled) model; "
                "best_model not updated.",
                best_fit,
                base_name,
            )
            return

        best_dir = Path("results", _BEST_MODEL_DIR)
        best_dir.mkdir(parents=True, exist_ok=True)
        target = best_dir / f"{_BEST_MODEL_STEM}{Path(compiled_path).suffix}"
        tmp = best_dir / f".{target.name}.tmp"
        shutil.copy2(compiled_path, tmp)
        os.replace(tmp, target)
        # Older models, including another trainer's (another suffix).
        stale = {*best_dir.glob("*.model"), *best_dir.glob(f"{_BEST_MODEL_STEM}.*")}
        for path in stale - {target}:
            path.unlink()

        record = json.loads(
            (fit_dirs[best_fit] / "evaluation_metrics.json").read_text()
        )
        metric_keys = (
            "n_structures",
            "mae_e_per_atom",
            "rmse_e_per_atom",
            "mae_f",
            "rmse_f",
            "n_structures_with_stress",
            "mae_stress",
            "rmse_stress",
        )
        errors = {}
        for split, result in record.get("splits", {}).items():
            if not result.get("complete"):
                continue
            errors[split] = {k: result[k] for k in metric_keys if k in result}
            errors[split]["config_types"] = {
                config_type: {k: v for k, v in metrics.items() if k in metric_keys}
                for config_type, metrics in result.get("config_types", {}).items()
            }
        metadata = {
            "al_loop": int(base_name.rsplit("_", 1)[-1]),
            "fit_idx": best_fit,
            "selected_on_split": split_used,
            "model_file": target.name,
            "trainer": self.training_config.get("trainer", "mace"),
            "source_model": str(compiled_path),
            "model_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "updated": datetime.now().isoformat(timespec="seconds"),
            "units": record.get("units", {}),
            "errors": errors,
        }
        metadata_path = best_dir / "model_metadata.json"
        tmp_metadata = best_dir / ".model_metadata.json.tmp"
        tmp_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
        os.replace(tmp_metadata, metadata_path)
        progress.TRACKER.set_best_model(metadata)
        logger.info(
            "Best model for %s (fit_%d, chosen on %s) copied to %s.",
            base_name,
            best_fit,
            split_used,
            target,
        )

    def _cross_loop_metrics_dataframe(self, name: str) -> pl.DataFrame:
        """One row per AL loop (loop number in the "al_loop" column): the test-split
        mae_f/mae_e_per_atom of that loop's best committee member, chosen
        the same way as MD's base model (mlip/evaluation.py's
        metrics_by_loop). A loop whose evaluations are missing or
        inconsistent is skipped with a warning rather than failing the
        plot.
        """
        return metrics_by_loop(name, strict=False)

    def _store_predictions_and_cleanup(
        self, base_name: str, name: str, results: dict[int, tuple]
    ) -> None:
        """Store per-fit predictions in the GlobalDatabase and clean up
        local checkpoints/ directories -- local, post-sync, committee-shaped
        operations needing db/loop_idx/base_name, so skeleton-level rather
        than trainer-internal (decision 2/15)."""
        loop_idx = int(base_name.rsplit("_", 1)[-1]) if "al_loop_" in base_name else 0
        trainer = self.trainer()
        for fit_idx in results:
            fit_dir = Path("results", base_name, name, f"fit_{fit_idx}")
            preds = read_predictions(fit_dir)
            if preds:
                self.db.store_model_predictions(loop_idx, fit_idx, preds)
            # The local copy too: ExPyRe's mid-run syncs only ever add files
            # locally, so e.g. MACE's per-epoch checkpoints pile up here even
            # after the remote job deleted its own.
            trainer.cleanup(fit_dir)

    # -- Helpers a workflow's run() calls --------------------------------------

    def seeds(self, n: int) -> list[int]:
        """``general.seed + i`` for i in range(n): the per-model seed
        mapping every run has used, so cached fits stay valid."""
        return [self.seed + i for i in range(n)]

    def _write_run_config(self) -> None:
        """Save the resolved config as results/run_config.yaml, so
        `alomancy report` can rebuild this run's reports later. Best effort:
        a value YAML can't represent is logged, never fatal."""
        import yaml

        path = Path("results", "run_config.yaml")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(self.jobs_dict, sort_keys=False))
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Could not save %s: %s", path, exc)

    def prepare_run(self) -> int:
        """Everything before the first loop: curation-policy check, pre-run
        checks, then resume from the database or build the initial
        train/test set (cold/warm start, see general.start_from), followed
        by the train/test filters, curation and redundancy removal. Returns
        the first loop to run."""
        if self.jobs_dict.get("dataset_curation"):
            policy_path = Path("results/curation_policy.json")
            policy = json.dumps(
                self.jobs_dict["dataset_curation"], sort_keys=True, indent=2
            )
            if policy_path.exists() and policy_path.read_text() != policy:
                raise ValueError(
                    "Curation policy changed: use a new results directory to avoid stale checkpoints"
                )
            policy_path.parent.mkdir(parents=True, exist_ok=True)
            policy_path.write_text(policy)
        self.pre_run_checks()
        self._write_run_config()

        last_complete = self._last_complete_loop()
        if last_complete >= 0:
            # On every start, not only in initialisation: a run restarted
            # with another evaluator after some loops would otherwise mix
            # energy scales (or seed periodic candidates for ORCA) silently.
            self._check_database_against_evaluator()
            effective_start = max(self.start_loop, last_complete + 1)
            logger.info(
                "Resuming from loop %d (%d train / %d test from DB).",
                effective_start,
                len(self.db.get_train_atoms()),
                len(self.db.get_test_atoms()),
            )
        else:
            train_xyzs, test_xyzs = self._initialize_training_set(_INITIALIZATION_NAME)
            n_tagged = self.db.update_splits_post_hoc(train_xyzs, test_xyzs)
            logger.info(
                "Initialized training set with %d structures; tagged %d in DB.",
                len(train_xyzs),
                n_tagged,
            )
            effective_start = self.start_loop

        self._prepare_qoi_references()
        self._curate_dataset()
        self._resume_external_property_validation(int(effective_start))
        return int(effective_start)

    def _prepare_qoi_references(self) -> None:
        """Before the first loop to run (every start, so a reference asked
        for after a restart is computed then): store Materials Project
        references on validated structures with an mp_id, then compute the
        DFT references general.external_property_validation.recalculate
        asks for. Both skip what is already stored."""
        cfg = self.external_property_validation
        if not cfg["enabled"]:
            return
        attach_mp_references(self.db, cfg)
        if recalculate_pairs(cfg):
            self._compute_qoi_references()

    def _compute_qoi_references(self) -> None:
        """DFT references of the recalculated QoIs: the frames of every
        pending request (reference_dft.pending_requests) in one evaluator
        submission, under results/qoi_reference_<digest>/ (the digest names
        the requests, so a restart reuses the finished calculations). The
        frames go to training (config_type qoi_<name>, with the starting
        frames of their geometry optimisations), then each fit is stored as
        a ``source: dft`` record on its structure."""
        cfg = self.external_property_validation
        level = self._evaluator_level_of_theory()
        structures = validation_structures(
            self.db, sorted({ct for ct, _ in recalculate_pairs(cfg)})
        )
        level_id = level.identity_id()
        requests = pending_requests(
            structures,
            cfg,
            seed=self.seed,
            level_id=level_id,
            candidates={
                "eos": stretch_frames_by_parent(self.db, structures, level_id=level_id),
                "surface_energy": surface_slabs_by_parent(
                    self.db, structures, level_id=level_id
                ),
            },
        )
        if not requests:
            logger.info(
                "external property validation: every requested DFT reference "
                "is already stored."
            )
            return
        counts = _describe_reference_requests(requests)
        logger.info(
            "external property validation: computing DFT references (%s).",
            "; ".join(
                f"{qoi}: {c['structures']} structure(s), {c['frames']} frame(s) "
                f"to label, {c['reused_frames']} reused from the database"
                for qoi, c in counts.items()
            ),
            extra={
                "event": "external_property_validation_reference_dft",
                "data": counts,
            },
        )
        to_label = [frame for r in requests for frame in r.frames]
        labelled: list[Atoms] = []
        if to_label:
            # Named by what is sent to DFT (each frame's geometry and the
            # level of theory), so a restart, or a request id changing for
            # another reason (new stretch data), reuses finished DFT.
            digest = hashlib.sha256(
                ",".join(
                    [level_id, *sorted(dft_input_digest(f) for f in to_label)]
                ).encode()
            ).hexdigest()[:8]
            base_name = f"{_QOI_REFERENCE_DIR}_{digest}"
            hae_config = self.jobs_dict[_HIGH_ACCURACY_EVALUATION_NAME]
            labelled = _evaluator_orchestrate(
                to_label,
                {**hae_config, "fmax": cfg["reference_fmax"]},
                base_name=base_name,
                name=_HIGH_ACCURACY_EVALUATION_NAME,
                hpc=hae_config["hpc"],
                max_time=hae_config["max_time"],
                allow_relaxation=True,
            )
            # Frames first: a record is stored only once its frames are, so
            # a crash in between recomputes (from the cached DFT) rather
            # than leaving a reference whose frames never reached training.
            for frames in (labelled, read_initial_frames(base_name)):
                if frames:
                    self.db.add_structures(
                        clean_structures(frames, config_type="", already_computed=True),
                        split="train",
                    )
        updates: dict[int, dict] = {}
        by_parent = {r.parent_id: r.parent for r in requests}
        for parent_id, records in fit_requests(requests, labelled).items():
            for qoi, record in records.items():
                current = updates.get(parent_id, {}).get(qoi_key(qoi))
                if current is None:
                    current = reference_records(by_parent[parent_id], qoi)
                updates.setdefault(parent_id, {})[qoi_key(qoi)] = upsert_record(
                    current, record
                )
        if updates:
            self.db.set_metadata_bulk(updates)
        logger.info(
            "external property validation: %d DFT reference(s) stored, %d "
            "frame(s) added to training.",
            sum(len(v) for v in updates.values()),
            len(labelled),
        )

    def _curate_dataset(self, base_name: str = _INITIALIZATION_NAME) -> None:
        """Train/test quality filters, (if configured) dataset curation,
        then redundancy removal -- run before the first loop and at the end
        of every loop. Redundancy removal goes last so it only compares
        structures still in the training set. The redundancy tolerance
        probe is saved to results/<base_name>/redundancy_probe.json for the
        loop report."""
        self._apply_split_filters()
        if self.jobs_dict.get("dataset_curation"):
            curate_database(self.db, self.jobs_dict["dataset_curation"])
        if self.remove_redundancy:
            self._redundancy_tolerance = remove_redundancy_from_partition(
                self.db,
                config_list=self._redundancy_config_types(),
                probe_path=Path("results", base_name, _REDUNDANCY_PROBE_FILENAME),
                settings=self.redundancy_kwargs,
            )
            self._redundancy_curated = True

    def _redundancy_config_types(self) -> list[str]:
        """config_types redundancy removal deduplicates."""
        return self.dataset_kwargs["target_config_types"] + [
            self.NEW_STRUCTURE_CONFIG_TYPE
        ]

    def non_redundant_selector(
        self, candidates: list[Atoms]
    ) -> Callable[[list[int], int], list[int]] | None:
        """A selector for *candidates* that, given their indices best
        first and a count n, returns the first n that redundancy removal
        wouldn't flag (select_non_redundant), so no DFT is spent on them.
        Uses the tolerance the last curation pass chose (every start and
        every loop end run one before selection), probing the same pool
        only if none has run in this process. None when redundancy removal
        is off or no tolerance qualifies on the current training set."""
        if not self.remove_redundancy:
            return None
        if self._redundancy_curated:
            tolerance = self._redundancy_tolerance
        else:
            tolerance = redundancy_tolerance(
                self.db,
                self._redundancy_config_types(),
                settings=self.redundancy_kwargs,
            )
        if tolerance is None:
            logger.info(
                "No redundancy tolerance on the current training set; "
                "selection is not checked for redundancy."
            )
            return None
        reference = training_reference(self.db, self._redundancy_config_types())
        descriptors = descriptors_for_atoms(candidates)

        def select(ranked: list[int], n: int) -> list[int]:
            chosen = select_non_redundant(descriptors[ranked], reference, tolerance, n)
            # The walk stops at the n-th accepted pick, or reads every
            # candidate when there aren't n.
            examined = chosen[-1] + 1 if len(chosen) == n else len(ranked)
            replaced = examined - len(chosen)
            if replaced:
                logger.info(
                    "Replaced %d redundant pick(s) with the next candidates in "
                    "the ranking (tolerance=%.4f).",
                    replaced,
                    tolerance,
                    extra={
                        "event": "selection_redundant_replaced",
                        "data": {"n": replaced, "tolerance": float(tolerance)},
                    },
                )
            return [ranked[i] for i in chosen]

        return select

    def iterate_loops(self, start: int) -> Iterator[LoopContext]:
        """Yield one LoopContext per loop from *start* to num_of_al_loops,
        reading the current train/test splits from the database and writing
        them to results/<loop>/train_set.xyz / test_set.xyz. A loop already
        marked done (loop.done) is skipped.

        Then one more, ``al_loop_<num_of_al_loops>`` with ``final=True``
        (and ``train_only``): a run ends by training on the last loop's
        DFT structures, which would otherwise never reach a model. It has
        no sentinel of its own: train_mlip.done makes a restart reload its
        models instead of retraining, and raising num_of_al_loops later
        simply carries on with that loop.

        Warns (``no_loops_to_run``) when there is nothing left to do."""
        self._warn_if_no_loops_to_run(start)
        for loop in range(start, self.num_of_al_loops + 1):
            base_name = f"al_loop_{loop}"
            if self._phase_done(base_name, "loop"):
                continue
            final = loop == self.num_of_al_loops
            set_current_loop(loop)
            progress.TRACKER.set_loop(
                loop, final=final, started_at=_loop_started_at(loop)
            )
            train_xyzs = self.db.get_train_atoms()
            test_xyzs = self.db.get_test_atoms()

            loop_plots_dir = Path("results", "current_plots", base_name)
            if self.plots:
                loop_plots_dir.mkdir(exist_ok=True, parents=True)
                from alomancy.analysis.bond_distance_plots import (
                    plot_training_bond_distances,
                )

                plot_training_bond_distances(base_name, self.db, loop_plots_dir)

            workdir = Path("results", base_name)
            try:
                workdir.mkdir(exist_ok=True, parents=True)
            except OSError as exc:
                logger.warning("Could not create directory %s: %s", workdir, exc)

            try:
                write(workdir / "train_set.xyz", train_xyzs, format="extxyz")
                write(workdir / "test_set.xyz", test_xyzs, format="extxyz")
            except OSError as exc:
                if "test" not in str(exc).lower():
                    raise
                logger.warning("Could not write files (test environment): %s", exc)

            logger.debug("Starting AL loop %d", loop)
            logger.debug("  Training set size: %d", len(train_xyzs))
            logger.debug("  Test set size: %d", len(test_xyzs))

            yield LoopContext(
                loop=loop,
                base_name=base_name,
                workdir=workdir,
                train=train_xyzs,
                test=test_xyzs,
                train_only=self.train_only or final,
                plots_dir=loop_plots_dir,
                final=final,
            )

    def _warn_if_no_loops_to_run(self, start: int) -> None:
        """Warn when every loop up to num_of_al_loops is already done (and
        the closing training already trained), so the run ends without
        doing anything: num_of_al_loops counts every loop in the results
        directory, not the loops of this run."""
        final = f"al_loop_{self.num_of_al_loops}"
        to_run = [
            loop
            for loop in range(start, self.num_of_al_loops + 1)
            if not self._phase_done(f"al_loop_{loop}", "loop")
        ]
        if to_run and not (
            to_run == [self.num_of_al_loops] and self._phase_done(final, "train_mlip")
        ):
            return
        completed = len(list(Path("results").glob("al_loop_*/loop.done")))
        logger.warning(
            "Nothing to run: general.num_of_al_loops is %d, but the results "
            "directory already holds %d completed AL loop(s). num_of_al_loops "
            "is the total over every loop in results/, not the number of loops "
            "this run adds: set it above %d (e.g. %d for 5 more loops) to "
            "carry on.",
            self.num_of_al_loops,
            completed,
            completed,
            completed + 5,
            extra={
                "event": "no_loops_to_run",
                "data": {
                    "num_of_al_loops": self.num_of_al_loops,
                    "completed": completed,
                },
            },
        )

    def train_models(
        self, ctx: LoopContext, seeds: list[int], *, min_successful: int = 1
    ) -> list[TrainedModel]:
        """Train one model per seed on this loop's shared train/valid/test
        split, as one parallel remote batch, then update
        results/best_model/. ``fit_idx`` is each seed's position, so
        ``seeds[i]`` trains ``training/fit_<i>``. Raises if fewer than
        ``min_successful`` models succeed."""
        models = self._train_models_phase(ctx, seeds, min_successful=min_successful)
        self._update_best_model(ctx.base_name, len(seeds))
        return models

    def _trained_model(
        self, ctx: LoopContext, fit_idx: int, seed: int, result: tuple
    ) -> TrainedModel:
        model_path, compiled_model_path, metrics = result
        return TrainedModel(
            fit_idx=fit_idx,
            seed=seed,
            model_path=str(model_path),
            compiled_model_path=compiled_model_path,
            metrics=metrics,
            fit_dir=Path("results", ctx.base_name, _TRAINING_NAME, f"fit_{fit_idx}"),
        )

    @phase("train_mlip", load=_load_trained_models)
    def _train_models_phase(
        self, ctx: LoopContext, seeds: list[int], *, min_successful: int = 1
    ) -> list[TrainedModel]:
        base_name = ctx.base_name
        training_config = self.training_config
        general_config = self.jobs_dict.get("general", {})
        dataset_kwargs = self.dataset_kwargs
        name = _TRAINING_NAME
        num_of_models = len(seeds)
        hpc = training_config["hpc"]
        max_time = training_config["max_time"]
        trainer_name = training_config.get("trainer", "mace")

        workdir = Path("results", base_name)

        trainer = self.trainer()

        all_training = list(read(workdir / "train_set.xyz", ":", format="extxyz"))
        test_path = workdir / "test_set.xyz"

        valid_config_types = dataset_kwargs.get(
            "valid_config_types", dataset_kwargs.get("target_config_types", [])
        )
        acceptable_configs = [*valid_config_types, self.NEW_STRUCTURE_CONFIG_TYPE]
        valid_fraction = dataset_kwargs["valid_fraction"]
        rng = np.random.default_rng(self.seed)
        if dataset_kwargs["grouped_validation"]:
            new_train_set, valid_set = grouped_split(
                all_training, valid_fraction, self.seed
            )
        else:
            new_train_set, valid_set = _select_validation_split(
                all_training, acceptable_configs, valid_fraction, rng
            )

        train_path = workdir / "split_train.xyz"
        write(train_path, new_train_set, format="extxyz")
        valid_path_str: str | None = None
        if valid_set:
            valid_path = workdir / "split_valid.xyz"
            write(valid_path, valid_set, format="extxyz")
            valid_path_str = str(valid_path)

        results: dict[int, tuple] = {}
        for fit_idx in range(num_of_models):
            paths = trainer.output_paths(_fit_dir(base_name, fit_idx))
            if not all(p.exists() for p in paths):
                continue
            cached = self._collect_fit(trainer, ctx, fit_idx)
            if cached is None:
                logger.warning(
                    "fit_%d's cached result failed validation; retraining.", fit_idx
                )
                continue
            results[fit_idx] = cached
            self._check_recorded_seed(ctx, fit_idx, seeds[fit_idx])

        missing = [i for i in range(num_of_models) if i not in results]
        if missing and not new_train_set:
            # Caught here, not by the trainer: a remote fit on an empty file
            # only fails after its whole queue wait.
            raise ValueError(
                f"train_mlip for {base_name}: the training set is empty (the "
                f"global database at {self.db.db_path} holds {self.db.size} "
                "structure(s), none left in the train split). Check "
                "general.start_from, the initialization section and "
                "general.train_filter."
            )
        if missing and (not test_path.exists() or test_path.stat().st_size == 0):
            # Every fit would fail on the node reading an empty
            # test_set.xyz, after its queue wait, and be retried.
            raise ValueError(
                f"train_mlip for {base_name}: the test set is empty, so training "
                "can't run. Test structures come from "
                "general.dataset_kwargs.target_config_types "
                f"({dataset_kwargs['target_config_types']}) and the "
                "stretch/compress and rattled copies of those targets. Add "
                "config_types to it, enable "
                "initialization.rattle_target_structures, raise "
                "num_of_stretch_compress_per_target, or add structures through "
                "general.start_from."
            )
        if missing:
            logger.info(
                "train_mlip for %s: %d/%d fit(s) already cached; submitting %s.",
                base_name,
                num_of_models - len(missing),
                num_of_models,
                missing,
            )
            input_files = [str(train_path), str(test_path)]
            if valid_path_str:
                input_files.append(valid_path_str)
            remote_info = get_remote_info(
                {"hpc": hpc, "name": name, "max_time": max_time},
                input_files=input_files,
            )
            # Computed once, locally, and passed down as a plain dict
            # (not a live GlobalDatabase, which must never cross the ExPyRe
            # boundary) so the trainer can default its reference energies
            # (e.g. MACE's E0s) when the config doesn't set them.
            isolated_atom_energies = self.db.get_isolated_atom_energies()

            # fit index -> failure_signature of its last failed attempt.
            fit_failures: dict[int, str] = {}

            def submit(fit_indices: list[int]) -> None:
                job_configs = [
                    {
                        "function_kwargs": {
                            "trainer": trainer_name,
                            "config": training_config,
                            "train_atoms_path": str(train_path),
                            "valid_atoms_path": valid_path_str,
                            "test_atoms_path": str(test_path),
                            "seed": seeds[fit_idx],
                            "fit_dir": str(_fit_dir(base_name, fit_idx)),
                            "fit_name": name,
                            "elements": general_config.get("elements"),
                            "isolated_atom_energies": isolated_atom_energies,
                        },
                        "output_files": [str(workdir / name / f"fit_{fit_idx}")],
                        "item": f"fit_{fit_idx}",
                    }
                    for fit_idx in fit_indices
                ]
                batch_failures: dict[int, str] = {}
                submitted = submit_n(
                    run_training, job_configs, remote_info, failures=batch_failures
                )
                for position, signature in batch_failures.items():
                    fit_failures[fit_indices[position]] = signature
                for position, fit_idx in enumerate(fit_indices):
                    if submitted[position] is None:
                        continue
                    # A job that returned is only a success once its outputs
                    # (for MACE: the model and evaluation_metrics.json) are
                    # present and valid -- the same test a restart applies.
                    collected = self._collect_fit(trainer, ctx, fit_idx)
                    if collected is None:
                        logger.warning(
                            "fit_%d of %s finished but was not evaluated "
                            "(outputs missing or invalid); counting it as failed.",
                            fit_idx,
                            base_name,
                            extra={
                                "event": "fit_not_evaluated",
                                "data": {"item": f"fit_{fit_idx}"},
                            },
                        )
                        continue
                    results[fit_idx] = collected
                    self._record_seed(ctx, fit_idx, seeds[fit_idx])

            submit(missing)
            # One retry pass for every fit still missing: a single transient
            # failure (node crash, sync error) must not end the run.
            failed = [i for i in missing if i not in results]
            same_error = {fit_failures.get(i) for i in failed}
            if (
                len(failed) > 1
                and failed == missing
                and len(same_error) == 1
                and None not in same_error
            ):
                # Every fit failed the same way (no GPU, a missing ExPyRe
                # system, an empty input file): a retry would only fail
                # again after another queue wait.
                logger.warning(
                    "train_mlip for %s: all %d fits failed with the same error, "
                    "so they are not retried: %s",
                    base_name,
                    len(failed),
                    same_error.pop(),
                    extra={
                        "event": "fit_retry_skipped",
                        "data": {"n": len(failed), "total": num_of_models},
                    },
                )
            elif failed:
                logger.warning(
                    "train_mlip for %s: fit(s) %s failed; retrying them once.",
                    base_name,
                    failed,
                    extra={
                        "event": "fit_retry",
                        "data": {
                            "n": len(failed),
                            "total": num_of_models,
                            "items": [f"fit_{i}" for i in failed],
                        },
                    },
                )
                submit(failed)

        if len(results) < min_successful:
            raise RuntimeError(
                f"train_mlip for {base_name}: only {len(results)} trained model(s) "
                f"succeeded (out of {num_of_models} requested) — this workflow "
                f"needs at least {min_successful}. Check remote job logs for "
                "failures."
            )
        if len(results) < num_of_models:
            logger.warning(
                "train_mlip for %s: only %d/%d model(s) succeeded; proceeding with %d.",
                base_name,
                len(results),
                num_of_models,
                len(results),
                extra={
                    "event": "fit_missing",
                    "data": {
                        "n": num_of_models - len(results),
                        "total": num_of_models,
                        "items": [
                            f"fit_{i}" for i in range(num_of_models) if i not in results
                        ],
                    },
                },
            )

        self._store_predictions_and_cleanup(base_name, name, results)

        if training_config.get("quality_gate"):
            # check_quality_gate (mlip/evaluation.py) reads
            # committee["num_of_models_in_committee"] and committee["name"]
            # from whatever dict it's given; both are set by the caller
            # here (the number of models trained, and the hardcoded name).
            check_quality_gate(
                workdir,
                {
                    **training_config,
                    "num_of_models_in_committee": num_of_models,
                    "name": name,
                },
            )

        return [
            self._trained_model(ctx, fit_idx, seeds[fit_idx], results[fit_idx])
            for fit_idx in sorted(results)
        ]

    def _collect_fit(
        self, trainer: ALomancyTrainer, ctx: LoopContext, fit_idx: int
    ) -> tuple | None:
        """A fit's (model_path, deployable_model_path, metrics) if all its
        outputs exist and read back cleanly (the model plus a
        checksum-verified evaluation_metrics.json), else None."""
        fit_dir = _fit_dir(ctx.base_name, fit_idx)
        if not all(p.exists() for p in trainer.output_paths(fit_dir)):
            return None
        try:
            return trainer.read_existing_result(fit_dir)
        except (FileNotFoundError, ValueError):
            return None

    def trainer(self) -> ALomancyTrainer:
        """This run's MLIP trainer (training.trainer, default "mace")."""
        return get_trainer(
            self.training_config.get("trainer", "mace"),
            self.training_config,
            _TRAINING_NAME,
        )

    def _record_seed(self, ctx: LoopContext, fit_idx: int, seed: int) -> None:
        fit_dir = Path("results", ctx.base_name, _TRAINING_NAME, f"fit_{fit_idx}")
        fit_dir.mkdir(parents=True, exist_ok=True)
        (fit_dir / "fit_seed.json").write_text(json.dumps({"seed": seed}) + "\n")

    def _check_recorded_seed(self, ctx: LoopContext, fit_idx: int, seed: int) -> None:
        """A cached fit trained with a different seed (general.seed changed
        between restarts mid-training) is reused, but said so. Fits trained
        before seeds were recorded are trusted."""
        seed_file = Path(
            "results", ctx.base_name, _TRAINING_NAME, f"fit_{fit_idx}", "fit_seed.json"
        )
        if not seed_file.exists():
            return
        try:
            recorded = json.loads(seed_file.read_text()).get("seed")
        except (json.JSONDecodeError, OSError):
            return
        if recorded != seed:
            logger.warning(
                "Reusing cached fit_%d of %s trained with seed %s, but this "
                "run asks for seed %s (general.seed changed mid-training?). "
                "The models in this loop were trained with mixed seeds.",
                fit_idx,
                ctx.base_name,
                recorded,
                seed,
            )

    def best_model(self, models: list[TrainedModel]) -> TrainedModel:
        """The model with the lowest force MAE on the common validation
        split (test when no model has one) -- see rank_committee."""
        fit_dirs = {m.fit_idx: m.fit_dir for m in models}
        best_idx, _, split_used = rank_committee(fit_dirs, label="best_model")
        logger.info(
            "Best model: fit_%d (%s mae_f, of %d).", best_idx, split_used, len(models)
        )
        return next(m for m in models if m.fit_idx == best_idx)

    def calculator_spec(self, model: TrainedModel) -> CalculatorSpec:
        """How to build *model*'s calculator: through the trainer that
        trained it (training.trainer), never a generator's own choice."""
        return CalculatorSpec(
            trainer=self.training_config.get("trainer", "mace"),
            trainer_config=self.training_config,
            model_path=str(model.model_path),
        )

    def generate_candidates(self, ctx: LoopContext, model: TrainedModel) -> list[Atoms]:
        """Run the configured structure generator (MD, EZGA, ...) with
        *model*, seeded from this loop's eligible training structures, and
        drop candidates with unphysically short bonds. The generator caches
        its own candidates file for restarts."""
        sg_config = self.jobs_dict["structure_generation"]
        selection_kwargs = sg_config.get("structure_selection_kwargs", {})
        eligible = filter_eligible_structures(
            ctx.train,
            chem_formula_list=selection_kwargs.get("chem_formula_list"),
            selectable_configs=selection_kwargs.get("selectable_configs"),
            atom_number_range=tuple(selection_kwargs.get("atom_number_range", (0, 0))),
        )
        generator_entry = resolve(
            "structure_generator", sg_config.get("generator", "md")
        )
        candidates = generator_entry.generate(
            eligible,
            self.calculator_spec(model),
            sg_config,
            base_name=ctx.base_name,
            name=_STRUCTURE_GENERATION_NAME,
            hpc=sg_config["hpc"],
            max_time=sg_config["max_time"],
            elements=list(self.jobs_dict.get("general", {}).get("elements") or []),
            seed=self.seed,
        )
        kept: list[Atoms] = filter_structures_by_min_bond_distance(candidates)
        # Blown-up cells never reach selection, so no DFT slot goes to one.
        kept = filter_blown_up_structures(
            kept, self.max_vdw_volume_ratio, self.vdw_exempt_config_types
        )
        # Nor do structures above the evaluator's size cap (ORCA with a
        # correlated method): dropped only at the DFT step, the whole
        # loop's selection could go to structures that are then discarded.
        kept = filter_structures_by_atom_count(
            kept,
            self._evaluator_max_num_of_atoms(),
            str(self.jobs_dict["high_accuracy_evaluation"].get("evaluator", "qe")),
        )
        if self.mlip_relaxation is not None and kept:
            # Selection scores what DFT will start from: the relaxed
            # candidates (see structure_generation.md).
            kept = self._mlip_relax(ctx, model, kept)
        per_loop = self.num_of_structures_per_loop
        if len(kept) < 2 * per_loop:
            logger.warning(
                "Structure generation produced %d usable candidate(s), fewer "
                "than twice general.num_of_structures_per_loop (%d): the "
                "selector has little to choose from.",
                len(kept),
                per_loop,
                extra={
                    "event": "few_candidates_generated",
                    "data": {"n": len(kept), "per_loop": per_loop},
                },
            )
        return kept

    def predict(
        self,
        ctx: LoopContext,
        models: list[TrainedModel],
        structures: list[Atoms],
        *,
        min_successful: int = 1,
        required: TrainedModel | None = None,
    ) -> list[tuple[TrainedModel, dict]]:
        """Energies/forces of *structures* from every model, as one parallel
        remote batch on the structure-generation HPC.

        A model whose prediction job fails is submitted once more, as a
        failed fit is (unless every model failed with the same error, which a
        retry would only repeat). Returns ``(model, {"forces": [...],
        "energies": [...]})`` for each model that succeeded, in the order of
        *models*, each index-aligned with *structures*. Raises RuntimeError if
        fewer than *min_successful* succeeded, or *required* (e.g. the model
        that generated the candidates) did not."""
        sg_config = self.jobs_dict["structure_generation"]
        trainer_name = self.training_config.get("trainer", "mace")
        remote_info = get_remote_info(
            {
                "hpc": sg_config["hpc"],
                "name": f"score_{_TRAINING_NAME}",
                "max_time": sg_config["max_time"],
            },
            input_files=[m.model_path for m in models],
        )
        results: dict[int, dict] = {}
        errors: dict[int, str | None] = {}

        def submit(batch: list[TrainedModel]) -> None:
            job_configs = [
                {
                    "function_kwargs": {
                        "structure_list": structures,
                        "model_path": m.model_path,
                        "trainer": trainer_name,
                        "trainer_config": self.training_config,
                    },
                    "item": f"fit_{m.fit_idx}",
                }
                for m in batch
            ]
            failures: dict[int, str] = {}
            outputs = submit_n(
                predict_with_model, job_configs, remote_info, failures=failures
            )
            for position, (m, output) in enumerate(zip(batch, outputs, strict=True)):
                if output is None:
                    errors[m.fit_idx] = failures.get(position)
                else:
                    results[m.fit_idx] = output
                    errors.pop(m.fit_idx, None)

        submit(models)
        failed = [m for m in models if m.fit_idx not in results]
        same_error = {errors.get(m.fit_idx) for m in failed}
        if (
            len(failed) > 1
            and len(failed) == len(models)
            and len(same_error) == 1
            and None not in same_error
        ):
            # Every model failed the same way (no GPU, a missing ExPyRe
            # system): a retry would only fail again.
            logger.warning(
                "Prediction for %s: all %d models failed with the same "
                "error, so they are not retried: %s",
                ctx.base_name,
                len(failed),
                next(iter(same_error)),
                extra={
                    "event": "prediction_retry_skipped",
                    "data": {"n": len(failed), "total": len(models)},
                },
            )
            failed = []
        if failed:
            logger.warning(
                "Prediction for %s: %s failed; retrying them once.",
                ctx.base_name,
                ", ".join(f"fit_{m.fit_idx}" for m in failed),
                extra={
                    "event": "prediction_retry",
                    "data": {
                        "n": len(failed),
                        "total": len(models),
                        "items": [f"fit_{m.fit_idx}" for m in failed],
                    },
                },
            )
            submit(failed)

        missing = [m for m in models if m.fit_idx not in results]
        first_error = next(
            (errors[m.fit_idx] for m in missing if errors.get(m.fit_idx)), None
        )
        detail = f" First error: {first_error}" if first_error else ""
        if required is not None and required.fit_idx not in results:
            raise RuntimeError(
                f"Prediction failed for fit_{required.fit_idx} on "
                f"{ctx.base_name}, which this loop needs (it generated the "
                f"candidates).{detail}"
            )
        if len(results) < min_successful:
            raise RuntimeError(
                f"Prediction for {ctx.base_name}: only {len(results)} of "
                f"{len(models)} models succeeded ("
                + ", ".join(f"fit_{m.fit_idx}" for m in missing)
                + f" failed); this workflow needs at least {min_successful}."
                + detail
            )
        if missing:
            logger.warning(
                "Prediction for %s: %s failed after a retry; proceeding with "
                "the other %d models.",
                ctx.base_name,
                ", ".join(f"fit_{m.fit_idx}" for m in missing),
                len(results),
                extra={
                    "event": "prediction_missing",
                    "data": {
                        "n": len(missing),
                        "total": len(models),
                        "items": [f"fit_{m.fit_idx}" for m in missing],
                    },
                },
            )
        return [(m, results[m.fit_idx]) for m in models if m.fit_idx in results]

    @phase("mlip_relax", load=_load_mlip_relaxed)
    def _mlip_relax(
        self, ctx: LoopContext, model: TrainedModel, structures: list[Atoms]
    ) -> list[Atoms]:
        """Relax the candidates with *model* (the loop's best) before any
        selection scores them: one remote job on the structure-generation
        HPC. A candidate whose relaxation fails, or ends with a bond under
        0.5 Å, is dropped; if the whole job fails, the unrelaxed candidates
        go on (with a warning) so the loop isn't lost."""
        settings = self.mlip_relaxation
        if settings is None:  # generate_candidates checks; keeps mypy narrowed
            return structures
        sg_config = self.jobs_dict["structure_generation"]
        remote_info = get_remote_info(
            {
                "hpc": sg_config["hpc"],
                "name": "mlip_relax",
                "max_time": sg_config["max_time"],
            },
            input_files=[model.model_path],
        )
        (result,) = submit_n(
            relax_with_model,
            [
                {
                    "function_kwargs": {
                        "structure_list": structures,
                        "model_path": model.model_path,
                        "trainer": self.training_config.get("trainer", "mace"),
                        "trainer_config": self.training_config,
                        "fmax": settings["fmax"],
                        "steps": settings["steps"],
                        "optimizer": settings["optimizer"],
                    }
                }
            ],
            remote_info,
        )
        if result is None:
            logger.warning(
                "MLIP relaxation job for %s failed; continuing with the %d "
                "unrelaxed candidate(s).",
                ctx.base_name,
                len(structures),
                extra={
                    "event": "mlip_relax_fallback",
                    "data": {"n": len(structures), "total": len(structures)},
                },
            )
            out = list(structures)
        else:
            relaxed_ok = [a for a in result if a is not None]
            out = filter_structures_by_min_bond_distance(relaxed_ok)
            dropped = len(structures) - len(out)
            converged = sum(bool(a.info.get("mlip_relax_converged")) for a in out)
            logger.info(
                "MLIP relaxation: %d of %d candidate(s) relaxed (%d converged to "
                "fmax %.3g eV/Å).",
                len(out),
                len(structures),
                converged,
                settings["fmax"],
            )
            if dropped:
                logger.warning(
                    "MLIP relaxation failed or ended with a bond under 0.5 Å for "
                    "%d of %d candidate(s); they are dropped.",
                    dropped,
                    len(structures),
                    extra={
                        "event": "mlip_relax_dropped",
                        "data": {"n": dropped, "total": len(structures)},
                    },
                )
        path = _mlip_relaxed_path(ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        write(
            str(path),
            [drop_unwritable_info(a.copy()) for a in out],
            format="extxyz",
        )
        return out

    # Same sentinel name as the evaluator module's own (_PHASE =
    # "high_accuracy_eval"), so runs written before this step used @phase
    # resume unchanged. The evaluator still checks and writes that file
    # itself too, because initialization calls it outside any loop.
    @phase("high_accuracy_eval", load=_load_high_accuracy_results)
    def high_accuracy_evaluate(
        self, ctx: LoopContext, structures: list[Atoms]
    ) -> list[Atoms]:
        """DFT-label AL-generated *structures*: each is relaxed until its
        max force is at most high_accuracy_evaluation.force_ceiling (null =
        single point), then labelled with this workflow's
        NEW_STRUCTURE_CONFIG_TYPE and the loop number. The loop's external
        property validation (when due) is submitted first and runs in the
        background meanwhile: the GPU is free once generation and scoring
        are done, and DFT runs on CPU nodes."""
        self._start_external_property_validation(ctx)
        for i, structure in enumerate(structures):
            structure.info["job_id"] = i
            # Set explicitly: a candidate can inherit needs_relaxation=True
            # from its MD seed (see CLAUDE.md).
            structure.info["needs_relaxation"] = self.force_ceiling is not None

        config = self.jobs_dict["high_accuracy_evaluation"]
        if self.force_ceiling is not None:
            config = {**config, "fmax": self.force_ceiling}
        labelled = _evaluator_orchestrate(
            structures,
            config,
            base_name=ctx.base_name,
            name=_HIGH_ACCURACY_EVALUATION_NAME,
            hpc=config["hpc"],
            max_time=config["max_time"],
            allow_relaxation=True,
        )
        # Message text is parsed by analysis/timing_plots; keep it unchanged.
        logger.info(
            "High-accuracy evaluation completed for %d structures.",
            len(labelled),
            extra={
                "event": "dft_summary",
                "data": {"submitted": len(structures), "returned": len(labelled)},
            },
        )
        return self._label_new_structures(ctx, labelled)

    def _label_new_structures(
        self, ctx: LoopContext, labelled: list[Atoms]
    ) -> list[Atoms]:
        """Tag freshly DFT-labelled structures with this workflow's
        NEW_STRUCTURE_CONFIG_TYPE and the loop number."""
        cleaned: list[Atoms] = clean_structures(
            labelled,
            config_type=self.NEW_STRUCTURE_CONFIG_TYPE,
            override_config_type=True,
            already_computed=True,
            extra_metadata={"al_loop": ctx.loop},
        )
        return cleaned

    def add_to_dataset(
        self,
        ctx: LoopContext,
        structures: list[Atoms],
    ) -> None:
        """Add newly labelled structures to the database: split by
        dataset_kwargs.test_ratio, or with fixed_test all go to training
        except known held-out geometries (kept as "diagnostic"). The
        starting frames of this loop's DFT geometry optimisations follow
        their relaxed structure's split; the train/test filters at the end
        of the loop decide whether they are used."""
        splits = self._add_new_structures(structures)
        initial = self._label_new_structures(ctx, read_initial_frames(ctx.base_name))
        by_split: dict[str, list[Atoms]] = {}
        for atoms in initial:
            split = splits.get(atoms.info.get("job_id"), "train")
            by_split.setdefault(split, []).append(atoms)
        for split, frames in by_split.items():
            self.db.add_structures(frames, split=split, skip_duplicates=False)
        if initial:
            logger.info(
                "Added %d geometry-optimisation starting frame(s) (%s).",
                len(initial),
                ", ".join(f"{len(v)} {k}" for k, v in sorted(by_split.items())),
            )

    def _add_new_structures(self, structures: list[Atoms]) -> dict[Any, str]:
        """add_to_dataset's split and add; returns each structure's split
        keyed by its job_id."""
        if self.dataset_kwargs["fixed_test"]:
            archive = self.db.get_all_as_atoms()
            known = {geometry_digest(a) for a in archive}
            held_groups = {
                a.info.get("split_group")
                for a in archive
                if a.info.get("split") == "test" and a.info.get("split_group")
            }
            new_train_data = []
            diagnostic = []
            for atoms in structures:
                key = geometry_digest(atoms)
                if key in known or atoms.info.get("split_group") in held_groups:
                    diagnostic.append(atoms)
                else:
                    new_train_data.append(atoms)
                    known.add(key)
            self.db.add_structures(
                diagnostic, split="diagnostic", skip_duplicates=False
            )
            new_test_data: list[Atoms] = []
        else:
            diagnostic = []
            new_train_data, new_test_data = split_atoms_list_into_test_and_train(
                structures,
                test_fraction=self.dataset_kwargs["test_ratio"],
                seed=self.seed,
            )

        self.db.add_structures(new_train_data, split="train", skip_duplicates=False)
        self.db.add_structures(new_test_data, split="test", skip_duplicates=False)
        return {
            atoms.info.get("job_id"): split
            for split, group in (
                ("train", new_train_data),
                ("test", new_test_data),
                ("diagnostic", diagnostic),
            )
            for atoms in group
            if atoms.info.get("job_id") is not None
        }

    def finish_final_training(self, ctx: LoopContext) -> None:
        """End of the run's closing training (``ctx.final``): write its
        report. results/best_model/ was already updated by train_models;
        nothing is marked done (see iterate_loops)."""
        logger.info(
            "Final training on the structures from all %d AL loop(s) complete; "
            "the best model is in results/best_model/.",
            ctx.loop,
        )
        self._start_external_property_validation(ctx)
        # Nothing comes after the final training: wait for its validation
        # (and any earlier one still running) so the final report has it.
        self._collect_external_property_validations(wait=True)
        self._write_loop_report(ctx)

    def finish_loop(self, ctx: LoopContext) -> None:
        """End of a loop: train/test filters, curation and redundancy
        removal on the grown database, the external property validation
        (with running_for: every_loop), then mark the loop done."""
        self._curate_dataset(ctx.base_name)
        # Never waits: a validation still running is collected by a later
        # loop, and the report shows the latest finished one.
        self._collect_external_property_validations(wait=False)
        self._mark_phase_done(ctx.base_name, "loop")
        self._write_loop_report(ctx)
        logger.debug(
            "Completed AL loop %d, retraining with %d structures.",
            ctx.loop,
            len(ctx.train),
        )
        if self.plots and self.log_file is not None:
            from alomancy.analysis.timing_plots import timing_plots

            timing_plots(self.log_file, Path("results", "current_plots"))

    def _validation_due(self, ctx: LoopContext) -> bool:
        cfg = self.external_property_validation
        return bool(cfg["enabled"]) and (
            ctx.final or cfg["running_for"] == "every_loop"
        )

    def _start_external_property_validation(self, ctx: LoopContext) -> None:
        """Submit this loop's external property validation as a remote job
        (structure_generation's profile and max_time, as committee
        prediction) in a background thread, when it is due, not done and
        not already running. Never raises: it is for viewing only, so a
        problem is logged (``external_property_validation_failed``).

        The DB and the model files are read here, on the main thread
        (sage_lib isn't thread-safe); the thread only submits and waits. It
        doesn't run the ``@phase`` bookkeeping either (set_current_phase is
        process-wide and labels the main thread's log events):
        ``_collect_external_property_validations`` does, on the main
        thread."""
        if not self._validation_due(ctx) or ctx.loop in self._validation_jobs:
            return
        if self._phase_done(ctx.base_name, _EXTERNAL_PROPERTY_VALIDATION_NAME):
            return
        cfg = self.external_property_validation
        try:
            trainer = self.training_config.get("trainer", "mace")
            models = validation_models(
                Path("results"),
                trainer,
                self.training_config,
                committee=cfg["committee_uncertainty"],
            )
            structures = validation_structures(self.db, list(cfg["config_types"]))
            sg_config = self.jobs_dict[_STRUCTURE_GENERATION_NAME]
            model_paths = [m.spec.model_path for m in models]
            remote_info = get_remote_info(
                {
                    "hpc": sg_config["hpc"],
                    "name": _EXTERNAL_PROPERTY_VALIDATION_NAME,
                    "max_time": sg_config["max_time"],
                },
                input_files=list(dict.fromkeys(model_paths)),
            )
            out_dir = ctx.workdir / _EXTERNAL_PROPERTY_VALIDATION_NAME
            job = {
                "function_kwargs": {
                    "cfg": cfg,
                    "structures": structures,
                    "models": models_for_job(models),
                    "trainer": trainer,
                    "training_config": self.training_config,
                    "out_dir": str(out_dir),
                    "seed": self.seed,
                    "al_loop": ctx.loop,
                    "plots": self.plots,
                },
                "output_files": [str(out_dir)],
                "item": f"{_EXTERNAL_PROPERTY_VALIDATION_NAME}_{ctx.loop}",
            }
        except Exception as exc:
            self._log_validation_failure(ctx, exc)
            return

        future: Future = Future()

        def _run() -> None:
            # Its events are the validation's, not the main thread's step.
            tag_thread(ctx.loop, _EXTERNAL_PROPERTY_VALIDATION_NAME)
            failures: dict[int, str] = {}
            try:
                (result,) = submit_n(
                    run_external_property_validation_job,
                    [job],
                    remote_info,
                    failures=failures,
                )
                if result is None:
                    raise RuntimeError(
                        failures.get(0, "the remote validation job failed")
                    )
                future.set_result(result)
            except BaseException as exc:  # reported on the main thread
                future.set_exception(exc)

        # A daemon thread, not a ThreadPoolExecutor: those are joined at
        # interpreter exit, so a crashed or interrupted run would hang until
        # the remote job ended. The job stays in ExPyRe's DB for the
        # restart to reconnect to.
        threading.Thread(
            target=_run, name=f"external_property_validation_{ctx.loop}", daemon=True
        ).start()
        self._validation_jobs[ctx.loop] = (ctx, future)
        logger.info(
            "External property validation of %s submitted as a remote job; "
            "the loop carries on, and the report shows it once it has finished.",
            ctx.base_name,
            extra={
                "event": "external_property_validation_submitted",
                "data": {"al_loop": ctx.loop, "models": [m.label for m in models]},
            },
        )

    def _collect_external_property_validations(self, *, wait: bool) -> None:
        """Bookkeeping for the background validations that have finished
        (all of them with *wait*): mark the phase done and redraw the
        across-loop plots for a success, log a failure (the phase stays
        undone, so a restart tries again). On the main thread."""
        finished_any = False
        for loop in sorted(self._validation_jobs):
            ctx, future = self._validation_jobs[loop]
            if not wait and not future.done():
                continue
            del self._validation_jobs[loop]
            try:
                future.result()
            except Exception as exc:
                self._log_validation_failure(ctx, exc)
                continue
            self._mark_phase_done(ctx.base_name, _EXTERNAL_PROPERTY_VALIDATION_NAME)
            finished_any = True
            logger.info(
                "External property validation of %s finished.",
                ctx.base_name,
                extra={
                    "event": "external_property_validation_collected",
                    "data": {"al_loop": ctx.loop},
                },
            )
        if finished_any and self.plots:
            self._plot_qoi_errors_across_loops()

    def wait_for_background_jobs(self) -> None:
        """Wait for every external property validation still running (the
        end of a run that returned normally)."""
        self._collect_external_property_validations(wait=True)

    def _resume_external_property_validation(self, start: int) -> None:
        """On a restart: start again the validation of the latest finished
        loop before *start* if it is due but not done (the run stopped while
        it was queued or running). ExPyRe reconnects to the queued job when
        it is the same job. Older unfinished ones are left (logged)."""
        if not self.external_property_validation["enabled"] or start <= 0:
            return
        undone = [
            loop
            for loop in range(start)
            if self._validation_due(self._loop_context_for(loop))
            and self._phase_done(f"al_loop_{loop}", "loop")
            and not self._phase_done(
                f"al_loop_{loop}", _EXTERNAL_PROPERTY_VALIDATION_NAME
            )
        ]
        if not undone:
            return
        if len(undone) > 1:
            logger.info(
                "External property validation: loop(s) %s never finished theirs; "
                "only loop %d's, the latest, is started again.",
                undone[:-1],
                undone[-1],
            )
        self._start_external_property_validation(self._loop_context_for(undone[-1]))

    @staticmethod
    def _loop_context_for(loop: int) -> LoopContext:
        """A finished loop's context, for its background validation."""
        base_name = f"al_loop_{loop}"
        return LoopContext(
            loop=loop,
            base_name=base_name,
            workdir=Path("results", base_name),
            train=[],
            test=[],
            train_only=False,
            plots_dir=Path("results", "current_plots", base_name),
        )

    @staticmethod
    def _log_validation_failure(ctx: LoopContext, exc: BaseException) -> None:
        logger.warning(
            "External property validation of %s failed: %s",
            ctx.base_name,
            exc,
            exc_info=exc,
            extra={
                "event": "external_property_validation_failed",
                "data": {"al_loop": ctx.loop},
            },
        )

    def _plot_qoi_errors_across_loops(self) -> None:
        """Every loop's QoI errors against the loop number, in
        results/current_plots/external_property_validation/ (drawn once two
        loops have results). A failing plot is logged, never raised."""
        try:
            table = read_comparisons_across_loops(
                Path("results"), _EXTERNAL_PROPERTY_COMPARISON_FILE
            )
            plot_errors_across_loops(
                table,
                Path("results", "current_plots", _EXTERNAL_PROPERTY_VALIDATION_NAME),
            )
        except Exception as exc:
            logger.warning(
                "external property validation: error plot across loops failed: %s",
                exc,
                extra={
                    "event": "external_property_validation_plot_failed",
                    "data": {"plot": "errors_across_loops"},
                },
            )

    def _write_loop_report(self, ctx: LoopContext) -> None:
        if self.report:
            try:
                from alomancy.analysis.report import write_loop_report

                write_loop_report(self, ctx.loop)
            except Exception as exc:  # a report must never fail the loop
                logger.warning(
                    "Could not write the report for %s: %s",
                    ctx.base_name,
                    exc,
                    exc_info=True,
                )

    def report_sections(
        self,
        stats: dict,  # noqa: ARG002 -- hook signature
        plots_dir: Path | None,  # noqa: ARG002
    ) -> list:
        """Workflow-specific sections for the loop report (a list of
        analysis.report.Section); *plots_dir* is None when plots are off.
        Default: none."""
        return []

    def validate_settings(self) -> None:  # noqa: B027 -- optional hook
        """Hook for workflow-specific config checks, called at the end of
        __init__ (after logging is set up). Raise ValueError on bad
        settings."""

    @abstractmethod
    def run(self) -> None:
        """Run the workflow: call the helpers above in this workflow's order."""


def build_workflow(jobs_dict: dict) -> ActiveLearningWorkflow:
    """Construct the workflow named by general.al_workflow (default
    "committee_uncertainty"), resolved through the registry's
    "al_workflow" category.

    Takes only jobs_dict -- every setting a workflow needs lives under
    jobs_dict["general"] (see ActiveLearningWorkflow.__init__ and
    _GENERAL_KWARGS_DEFAULTS). The one exception is db: a live
    GlobalDatabase instance can't be a config value, so a caller that needs
    to inject a pre-built one (mainly tests) sets `wf.db = ...` after
    construction instead -- the db property is lazy, so this never pays for
    the default GlobalDatabase(general.db_path) construction it replaces.
    """
    al_workflow = jobs_dict.get("general", {}).get("al_workflow", _DEFAULT_AL_WORKFLOW)
    if al_workflow not in registered("al_workflow"):
        raise ValueError(
            f"Unknown general.al_workflow {al_workflow!r}. "
            f"Available: {sorted(registered('al_workflow'))}"
        )
    workflow_cls: type[ActiveLearningWorkflow] = resolve(
        "al_workflow", al_workflow
    ).workflow_class
    return workflow_cls(jobs_dict=jobs_dict)
