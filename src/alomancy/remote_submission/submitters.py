import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ase import Atoms

from alomancy.configs.remote_info import RemoteInfo
from alomancy.remote_submission.executor import RemoteJobExecutor

logger = logging.getLogger(__name__)

ASE_OUTPUT_PREFIX = "ase_output"

# ExPyRe names each job's stage directory (local and remote)
# f"run_{name}_{arghash}_{suffix}": arghash is the urlsafe base64 of a
# sha256 digest (always 44 characters) and suffix is tempfile.mkdtemp's
# random part (always 8). Only their lengths matter here.
_EXPYRE_ARGHASH_LEN = 44
_EXPYRE_MKDTEMP_SUFFIX_LEN = 8


def dft_job_name(function: Callable, index: int) -> str:
    """Short ExPyRe job name for one DFT structure, e.g. "sp_vasp_0".

    ExPyRe adds its own ``run_`` prefix, so the function's is dropped, and the
    section name ("high_accuracy_evaluation") is left out: every character
    here ends up in the remote run directory (the evaluator's
    max_output_dir_len, check_remote_path_length).
    """
    return f"{function.__name__.removeprefix('run_')}_{index}"


def projected_remote_output_dir(remote_rundir: str, job_name: str, out_dir: str) -> str:
    """The remote directory a job's *out_dir* (relative to the job's stage
    directory) will have, with placeholder characters standing in for
    ExPyRe's hash and random suffix. Exact in length, which is what
    check_remote_path_length needs."""
    stage_dir_name = (
        f"run_{job_name}_{'#' * _EXPYRE_ARGHASH_LEN}_{'#' * _EXPYRE_MKDTEMP_SUFFIX_LEN}"
    )
    return f"{remote_rundir.rstrip('/')}/{stage_dir_name}/{out_dir.strip('/')}/"


def check_remote_path_length(
    path: str, *, limit: int | None, remote_rundir: str, context: str
) -> None:
    """Raise ValueError if *path* (from projected_remote_output_dir) is
    longer than *limit*, the evaluator's own max_output_dir_len (registry
    entry point; e.g. run_vasp.MAX_OUTPUT_DIR_LEN). None: no limit."""
    if limit is None or len(path) <= limit:
        return
    import alomancy

    note = (
        ""
        if remote_rundir.startswith("/")
        else " The remote rundir is relative to the remote $HOME, which is "
        "not counted, so the real path is longer still."
    )
    pinned = alomancy._LONG_RUNDIR_JOB_IDS
    pinned_hint = (
        f"\nThis run kept ExPyRe's long remote layout (<hostname>-<full local "
        f"path>) because {len(pinned)} job(s) in .expyre/jobs.db are still "
        f"submitted/started under it ({', '.join(pinned[:5])}"
        f"{', ...' if len(pinned) > 5 else ''}). If they are no longer running "
        "(e.g. left from before an upgrade), run `alomancy cancel` (or "
        "`alomancy nuke`) and restart: the run then uses the short layout."
        if pinned
        else ""
    )
    raise ValueError(
        f"{context}: the remote DFT run directory would be {len(path)} "
        f"characters, over the {limit} this DFT code can handle (VASP fails "
        f"with 'open failure ... Is a directory').{note}\n"
        f"  {path}\n"
        f"The first part, {remote_rundir!r}, is the HPC rundir (in "
        "~/.alomancy/expyre_config.json, set by `alomancy add-hpc`) plus this "
        "run's own directory name. Shorten the rundir, or run from a "
        f"directory with a shorter path.{pinned_hint}"
    )


def expyre_remote_rundir(sys_name: str) -> str | None:
    """The remote directory ExPyRe puts *sys_name*'s jobs in, or None if
    ExPyRe has no such system (it then fails on its own at submission) or
    runs it locally."""
    from expyre import config as expyre_config

    system = (expyre_config.systems or {}).get(sys_name)
    if system is None or system.remote_rundir is None:
        return None
    return str(system.remote_rundir)


def _noop(**_kwargs: Any) -> None:
    logger.warning("No function provided for remote execution. This is a no-op.")
    return None


def ase_remote_submitter(
    remote_info: RemoteInfo,
    base_name: str,
    input_atoms_list: list[Atoms],
    function: Callable | None = None,
    per_structure_function: list[Callable] | None = None,
    batch: int = 0,
    function_kwargs: dict[str, Any] | None = None,
    *,
    max_output_dir_len: int | None,
    bundles: list[list[int]] | None = None,
    bundle_function: Callable | None = None,
    bundle_resources: Any = None,
    slots: list[tuple[int, int]] | None = None,
) -> dict[str, str]:
    """Submit one job per structure in input_atoms_list to a shared
    RemoteJobExecutor pool (bounded by remote_info.max_num_of_concurrent_jobs).

    per_structure_function, when given, must be the same length as
    input_atoms_list and picks which function each structure's job runs
    (e.g. a mix of geometry-optimisation and single-point evaluation jobs
    sharing one submission queue instead of running as separate batches).
    When omitted, every structure uses the single shared `function`.
    Every job is named by dft_job_name ("go_vasp_3", "sp_qe_0"), and its
    remote run directory is checked against max_output_dir_len (the
    evaluator's registry entry point; None checks nothing) before anything
    is submitted.

    bundles (high_accuracy_evaluation/bundles.py): groups of indices into
    input_atoms_list run one after another in one job each, by
    *bundle_function* (run_sp_bundle) with that structure's own
    per_structure_function / function as its single-point worker, and
    with *bundle_resources* (expyre Resources) as the job's resources. Every
    structure, bundled or not, keeps the output directory
    ``ase_output_<its index>``, registered as its job's output.

    slots: the ``(batch, slot)`` of each structure (its output directory
    ``batch_<batch>/ase_output_<slot>`` and its job-name index), default
    ``(batch, its position)``. A restart passes the places the structures
    had when they were first submitted (high_accuracy_calc_interface's batch
    manifests), so every job is the same as before and ExPyRe reconnects to
    the one still queued instead of submitting it again; one submission can
    mix such structures with ones placed in a new batch.

    Returns the output directory of every structure whose job failed, with
    the executor's failure signature (``failure_signature``: the exception's
    type and message, paths replaced); empty if every job succeeded.
    """
    if per_structure_function is not None and len(per_structure_function) != len(
        input_atoms_list
    ):
        raise ValueError(
            "per_structure_function must be the same length as input_atoms_list "
            f"({len(per_structure_function)} != {len(input_atoms_list)})"
        )
    bundles = [list(b) for b in bundles or [] if b]
    if bundles and (bundle_function is None or bundle_resources is None):
        raise ValueError("bundles need bundle_function and bundle_resources.")
    if slots is not None and (
        len(slots) != len(input_atoms_list) or len(set(slots)) != len(slots)
    ):
        raise ValueError(
            "slots must give each structure in input_atoms_list its own "
            "(batch, slot) "
            f"({len(slots)} slot(s), {len(set(slots))} distinct, for "
            f"{len(input_atoms_list)} structure(s))"
        )
    bundled = {i for b in bundles for i in b}
    if len(bundled) != sum(len(b) for b in bundles) or not bundled <= set(
        range(len(input_atoms_list))
    ):
        raise ValueError(f"bundles must be disjoint structure indices: {bundles}")

    eval_dir = Path("results", base_name, "high_accuracy_evaluation")
    ase_dir = eval_dir / f"batch_{batch}"
    remote_rundir = expyre_remote_rundir(remote_info.sys_name)

    def place(i: int) -> tuple[int, int]:
        return slots[i] if slots is not None else (batch, i)

    def slot(i: int) -> int:
        return place(i)[1]

    def default_item(i: int) -> str:
        return "{}_{}".format(*place(i))

    def out_dir_of(i: int) -> str:
        b, s = place(i)
        return str(eval_dir / f"batch_{b}" / f"{ASE_OUTPUT_PREFIX}_{s}")

    def function_of(i: int) -> Callable | None:
        return (
            per_structure_function[i] if per_structure_function is not None else None
        ) or function

    def check_path(job_name: str, out_dir: str) -> None:
        # Checked for every job before any is submitted, so a run whose
        # paths are too long fails here rather than in the queue.
        if remote_rundir is not None:
            check_remote_path_length(
                projected_remote_output_dir(remote_rundir, job_name, out_dir),
                limit=max_output_dir_len,
                remote_rundir=remote_rundir,
                context=f"DFT job {job_name}",
            )

    job_configs = []
    for i, atoms in enumerate(input_atoms_list):
        if i in bundled:
            continue
        job_function = function_of(i)
        out_dir = out_dir_of(i)
        job_config: dict[str, Any] = {
            "function_kwargs": {
                "input_structure": atoms,
                "out_dir": out_dir,
                **(function_kwargs or {}),
            },
            # The structure this job labels, for the loop report's retry
            # bookkeeping (analysis/report/current_events.py).
            "item": f"structure_{atoms.info.get('job_id', default_item(i))}",
        }
        if per_structure_function is not None:
            job_config["function"] = job_function
        if job_function is not None:
            job_config["job_name"] = dft_job_name(job_function, slot(i))
            check_path(job_config["job_name"], out_dir)
        if bundles or slots is not None:
            # Job positions no longer match output slots, so each job names
            # its own output instead of common_output_pattern.
            job_config["output_files"] = [out_dir]
        job_configs.append(job_config)

    from alomancy.high_accuracy_evaluation.bundles import bundle_job_name

    for bundle in bundles:
        sp_function = function_of(bundle[0])
        if sp_function is None or any(
            function_of(i) is not sp_function for i in bundle
        ):
            raise ValueError(
                f"Every structure in a bundle must use one single-point function; "
                f"bundle {bundle} doesn't."
            )
        job_name = bundle_job_name(sp_function, slot(bundle[0]), len(bundle))
        out_dirs = [out_dir_of(i) for i in bundle]
        for out_dir in out_dirs:
            check_path(job_name, out_dir)
        job_configs.append(
            {
                "function": bundle_function,
                "function_kwargs": {
                    "input_structures": [input_atoms_list[i] for i in bundle],
                    "out_dirs": out_dirs,
                    "sp_function": sp_function,
                    **(function_kwargs or {}),
                },
                "item": f"structure_bundle_{default_item(bundle[0])}",
                # Each structure's own item, as its single job would name it.
                "items": [
                    f"structure_{input_atoms_list[i].info.get('job_id', default_item(i))}"
                    for i in bundle
                ],
                "job_name": job_name,
                "output_files": out_dirs,
                "resources": bundle_resources,
            }
        )
    if bundles:
        logger.info(
            "Batch %d: %d structure(s) in %d bundle job(s), %d single job(s).",
            batch,
            len(bundled),
            len(bundles),
            len(input_atoms_list) - len(bundled),
        )

    for b in {place(i)[0] for i in range(len(input_atoms_list))} | {batch}:
        (eval_dir / f"batch_{b}").mkdir(exist_ok=True, parents=True)
    executor = RemoteJobExecutor(remote_info)

    executor.run_and_wait(
        function=(function or _noop),
        job_configs=job_configs,
        common_output_pattern=(
            None
            if bundles or slots is not None
            else str(Path(ase_dir, ASE_OUTPUT_PREFIX + "_{job_id}"))
        ),
    )
    # Each failed job's output directories (a bundle has several), with the
    # executor's record of why, for the caller's triage
    # (high_accuracy_evaluation/failures.py). A structure that failed inside
    # a bundle whose job succeeded isn't here: its bundle_error.txt says why.
    failed: dict[str, str] = {}
    for position, failure in executor.failures.items():
        job_config = job_configs[position]
        out_dirs = job_config.get("output_files") or [
            job_config["function_kwargs"]["out_dir"]
        ]
        for out_dir in out_dirs:
            failed[str(out_dir)] = failure
    return failed
