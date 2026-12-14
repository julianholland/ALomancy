"""Sequential bundles of small single-point DFT structures
(``high_accuracy_evaluation.bundle_small_structures``).

Isolated atoms, dimers and trimers each took a whole-node job of their own,
and with a concurrency cap of 20 an initialisation with 4 elements (204 of
them) queued about ten times over. With bundling on, single points of at
most ``max_atoms`` atoms are grouped, up to ``max_per_job`` per job, and run
one after another in one job, each still on the whole node: fewer queue
waits, no change to how a DFT code is launched.

Each structure keeps its own ``ase_output_<i>`` directory, registered as
the job's output, so digest restart and the salvage of a killed job's
finished structures work per structure as before. A structure that fails
inside a bundle leaves no result (its traceback goes to
``ase_output_<i>/bundle_error.txt``) and is submitted again on restart; the
job fails only when every structure in it failed.

Walltime: the section's ``max_time``, as for one single point (not scaled
with the bundle's size: set ``max_time`` to cover a whole bundle). Bundles
never take ``max_go_time``: only geometry optimisations need it. A bundle
cut off by its walltime keeps the structures it finished (salvage), and the
rest are submitted again.
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ase import Atoms

logger = logging.getLogger(__name__)

#: The config block.
BUNDLE_KEY = "bundle_small_structures"
_DEFAULTS = {"max_atoms": 3, "max_per_job": 20}
BUNDLE_ERROR_FILE = "bundle_error.txt"


@dataclass(frozen=True)
class BundleSettings:
    max_atoms: int
    max_per_job: int


def resolve_bundle_settings(hae_config: dict | None) -> BundleSettings | None:
    """``high_accuracy_evaluation.bundle_small_structures``, validated; None
    when absent or null (bundling off, the default)."""
    config = hae_config or {}
    block = config.get(BUNDLE_KEY)
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(
            f"high_accuracy_evaluation.{BUNDLE_KEY} must be a mapping "
            f"(max_atoms, max_per_job) or null; got {block!r}."
        )
    unknown = sorted(set(block) - set(_DEFAULTS))
    if unknown:
        raise ValueError(
            f"high_accuracy_evaluation.{BUNDLE_KEY} has unknown key(s) "
            f"{unknown}; allowed: {sorted(_DEFAULTS)}."
        )
    merged = {**_DEFAULTS, **block}
    for key, minimum in (("max_atoms", 1), ("max_per_job", 2)):
        value = merged[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(
                f"high_accuracy_evaluation.{BUNDLE_KEY}.{key} must be an "
                f"integer >= {minimum}; got {value!r}."
            )
    return BundleSettings(
        max_atoms=merged["max_atoms"],
        max_per_job=merged["max_per_job"],
    )


def plan_bundles(
    structures: list[Atoms], settings: BundleSettings, *, allow_relaxation: bool
) -> list[list[int]]:
    """Indices into *structures* to bundle, in order, at most
    ``max_per_job`` each: single points (no relaxation asked, or relaxation
    not allowed) of at most ``max_atoms`` atoms. A lone leftover structure
    is not bundled (a bundle of one is just a job)."""
    eligible = [
        i
        for i, atoms in enumerate(structures)
        if len(atoms) <= settings.max_atoms
        and not (allow_relaxation and atoms.info.get("needs_relaxation") is True)
    ]
    size = settings.max_per_job
    bundles = [eligible[k : k + size] for k in range(0, len(eligible), size)]
    return [b for b in bundles if len(b) > 1]


def bundle_job_name(sp_function: Callable, first_index: int, size: int) -> str:
    """e.g. "sp_qe_x20_0": the single-point job name (dft_job_name) of the
    bundle's first structure, with its size."""
    return f"{sp_function.__name__.removeprefix('run_')}_x{size}_{first_index}"


def run_sp_bundle(
    input_structures: list[Atoms],
    out_dirs: list[str],
    sp_function: Callable,
    high_accuracy_eval_job_dict: dict,
) -> list[bool]:
    """Remote worker: run *sp_function* (an evaluator's module-level
    ``run_sp_*``) on each structure in turn, each in its own *out_dirs*
    entry. A structure that raises is logged, its traceback written to
    ``<out_dir>/bundle_error.txt``, and the next one runs. Raises only when
    every structure failed, so the job counts as failed. Returns which
    succeeded (the driver reads the results from the output directories)."""
    if len(input_structures) != len(out_dirs):
        raise ValueError(
            f"run_sp_bundle got {len(input_structures)} structures and "
            f"{len(out_dirs)} output directories."
        )
    succeeded: list[bool] = []
    errors: list[str] = []
    for atoms, out_dir in zip(input_structures, out_dirs, strict=True):
        try:
            sp_function(
                input_structure=atoms,
                out_dir=out_dir,
                high_accuracy_eval_job_dict=high_accuracy_eval_job_dict,
            )
            succeeded.append(True)
        except Exception as exc:
            logger.exception("Bundled single point in %s failed.", out_dir)
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            Path(out_dir, BUNDLE_ERROR_FILE).write_text(traceback.format_exc())
            errors.append(f"{out_dir}: {type(exc).__name__}: {exc}")
            succeeded.append(False)
    if not any(succeeded):
        raise RuntimeError(
            f"All {len(out_dirs)} single points in this bundle failed; first: "
            f"{errors[0]}"
        )
    return succeeded
