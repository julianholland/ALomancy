"""Tabular summaries of HPC profiles from ``~/.alomancy/hpc_config.yaml``.

Shared by ``alomancy list-hpc`` and the workflow's pre-run summary
(``CommitteeUncertaintyWorkflow.display_workflow_summary``), so the two
tables can't drift apart.
"""

from typing import Any

import polars as pl

from alomancy.utils.remote_ssh import get_alomancy_version_for_profile, resolve_hpc_host

# Profile keys that point at a DFT/MLIP executable, in lookup order.
_EXECUTABLE_KEYS = (
    "pwx_path",
    "vasp_path",
    "orca_path",
    "aims_path",
    "high_accuracy_executable_path",
)


# The alomancy extras a profile's environment is installed with (its
# ``extras`` key): one MLIP backend (they conflict, so each has its own
# environment), optionally torchsim. ``upgrade-hpc`` installs
# ``alomancy[<extras>]``.
BACKEND_EXTRAS = ("mace", "sevennet")
OPTIONAL_EXTRAS = ("torchsim",)
# Profiles written before the backends were split (1.5.0) have no
# ``extras``: their environments were installed with MACE.
_EXTRAS_BEFORE_THE_SPLIT = ("mace",)


def profile_extras(profile: dict) -> list[str]:
    """The profile's ``extras``, validated (profiles without the key, from
    before the backends were split, are MACE environments)."""
    extras = profile.get("extras", list(_EXTRAS_BEFORE_THE_SPLIT))
    name = profile.get("hpc_name", "?")
    if isinstance(extras, str):
        extras = [extras]
    if not isinstance(extras, list) or not all(isinstance(e, str) for e in extras):
        raise ValueError(
            f"HPC profile {name!r}: extras must be a list such as [mace]; "
            f"got {extras!r}."
        )
    unknown = sorted(set(extras) - set(BACKEND_EXTRAS) - set(OPTIONAL_EXTRAS))
    if unknown:
        raise ValueError(
            f"HPC profile {name!r}: unknown extras {unknown}; allowed: "
            f"{[*BACKEND_EXTRAS, *OPTIONAL_EXTRAS]}."
        )
    extras = list(dict.fromkeys(extras))
    backends = [e for e in extras if e in BACKEND_EXTRAS]
    if len(backends) > 1:
        raise ValueError(
            f"HPC profile {name!r}: extras {backends} can't share one "
            "environment (mace-torch pins e3nn 0.4.4, sevenn needs e3nn >= 0.5); "
            "make one profile, with its own venv, per backend."
        )
    return extras


def check_profile_has_backend(
    profile: dict, phase: str, trainer_extra: str | None, *, torchsim: bool
) -> None:
    """Raise ValueError unless the profile's environment (its extras) has
    what *phase* runs there: the trainer's backend, and torch-sim when
    training.engine is torchsim. Checked at construction, so a run never
    finds out from a remote ImportError."""
    extras = profile_extras(profile)
    needed = [e for e in (trainer_extra, "torchsim" if torchsim else None) if e]
    missing = [e for e in needed if e not in extras]
    if missing:
        name = profile.get("hpc_name", "?")
        # The extras this phase needs, the profile's optional ones kept.
        suggested = [*needed, *(e for e in extras if e in OPTIONAL_EXTRAS)]
        suggested = list(dict.fromkeys(suggested))
        raise ValueError(
            f"{phase} runs on HPC profile {name!r}, whose environment is "
            f"installed with alomancy extras {extras} (its 'extras' in "
            f"~/.alomancy/hpc_config.yaml; profiles without the key are "
            f"MACE environments), but this run needs {missing} there. Use a "
            f"profile whose venv has them, or set its extras to "
            f"{suggested} "
            "and run 'alomancy upgrade-hpc' (a different backend needs its own "
            "venv: mace and sevennet conflict)."
        )


def install_spec(extras: list[str]) -> str:
    """The pip requirement for an environment with *extras*, shell-quoted
    (the brackets are a glob to the remote shell): ``'alomancy[mace]'``."""
    return f"'alomancy[{','.join(extras)}]'" if extras else "alomancy"


def _concurrency_cap(profile: dict) -> str:
    if profile.get("max_num_of_concurrent_jobs") is not None:
        return str(profile["max_num_of_concurrent_jobs"])
    if profile.get("max_concurrent_jobs") is not None:
        return f"{profile['max_concurrent_jobs']} (old key max_concurrent_jobs)"
    return "20 (default)"


def _extras_cell(profile: dict) -> str:
    try:
        return ", ".join(profile_extras(profile))
    except ValueError as error:
        return f"invalid: {error}"


def hpc_profile_row(
    name: str, profile: dict, *, check_remote: bool = False
) -> dict[str, Any]:
    """One summary row for an HPC profile. ``check_remote`` adds the
    alomancy version installed on the host, looked up over ssh (slow, and
    may prompt for a password)."""
    node_info = profile.get("node_info", {}) or {}
    executable = next((profile[k] for k in _EXECUTABLE_KEYS if profile.get(k)), "?")
    row: dict[str, Any] = {
        "hpc_name": name,
        "ssh_host": resolve_hpc_host(profile.get("hpc_name", name)) or "?",
        "gpu": str(profile.get("gpu", "?")),
        "partitions": ", ".join(profile.get("partitions", []) or []) or "?",
        "ranks_per_node": str(node_info.get("ranks_per_node", "?")),
        "ranks_per_system": str(node_info.get("ranks_per_system", "?")),
        "threads_per_rank": str(node_info.get("threads_per_rank", "?")),
        "max_mem_per_node": str(node_info.get("max_mem_per_node", "?")),
        "max_num_of_concurrent_jobs": _concurrency_cap(profile),
        "extras": _extras_cell(profile),
        "default_max_time": str(profile.get("default_max_time", "?")),
        "executable": str(executable),
    }
    if check_remote:
        row["alomancy_version"] = get_alomancy_version_for_profile(profile) or "?"
    return row


def format_table(rows: list[dict[str, Any]]) -> str:
    # tbl_cols=-1: never elide columns with "…" -- every column is the point.
    with pl.Config(
        fmt_str_lengths=200,
        tbl_width_chars=250,
        tbl_cols=-1,
        tbl_hide_dataframe_shape=True,
    ):
        return str(pl.DataFrame(rows))
