"""``alomancy setup-lammps <profile>``: make an HPC profile ready for
``training.engine: lammps``.

1. Ask whether the cluster has a LAMMPS build with KOKKOS (CUDA), PYTHON and
   ML-IAP with Python, and the commands that make it importable from the
   profile's venv (module loads, ``PYTHONPATH``/``LD_LIBRARY_PATH``).
2. Probe it over ssh on the login node (``python -m
   alomancy.mlip.lammps_engine``; no job, no GPU) after the profile's own
   pre_cmds and those commands.
3. If the probe passes, save the profile's ``lammps`` block (the commands and
   the probe's report). If there is no build or the probe fails, write
   ``~/.alomancy/build_lammps_<profile>.sh`` and say how to run it: ALomancy
   never builds or submits anything itself.

The pure parts (probe command, build script, saved block) are plain
functions, tested without ssh.
"""

from __future__ import annotations

import datetime
import shlex
from pathlib import Path
from typing import Any

from alomancy.configs.global_config import (
    ALOMANCY_DIR,
    ALOMANCY_HPC_CONFIG,
    _load_global_hpc_config,
)
from alomancy.mlip.lammps_engine import parse_probe_output
from alomancy.utils.remote_ssh import (
    derive_python_from_venv,
    resolve_hpc_host,
    run_ssh_command,
)

PROBE_TIMEOUT_SECONDS = 300.0

# Kokkos_ARCH_* names for common GPUs (the wizard's default list).
GPU_ARCHS = {
    "V100": "VOLTA70",
    "A100": "AMPERE80",
    "H100": "HOPPER90",
    "GH200": "HOPPER90",
    "L40": "ADA89",
}


def probe_command(profile: dict, lammps_pre_cmds: list[str]) -> str:
    """The shell command that runs the probe in the profile's environment."""
    steps = [*(profile.get("pre_cmds") or []), *lammps_pre_cmds]
    steps.append("python -m alomancy.mlip.lammps_engine")
    return " && ".join(steps)


def run_probe(
    profile: dict, lammps_pre_cmds: list[str], timeout: float = PROBE_TIMEOUT_SECONDS
) -> tuple[dict[str, Any] | None, str]:
    """(report, problem): the probe's report from the profile's host, or None
    and why there is none (no host, ssh failed, no report in the output)."""
    host = resolve_hpc_host(profile.get("hpc_name", ""))
    if not host:
        return None, "could not resolve the profile's ssh host"
    _ok, stdout, stderr = run_ssh_command(
        host, probe_command(profile, lammps_pre_cmds), timeout=timeout
    )
    report = parse_probe_output(stdout)
    if report is None:
        detail = (stderr.strip() or stdout.strip() or "no output")[-2000:]
        return None, (
            "the probe printed no report (is this alomancy version installed "
            f"there? run 'alomancy upgrade-hpc'): {detail}"
        )
    return report, ""


def lammps_block(lammps_pre_cmds: list[str], report: dict[str, Any]) -> dict[str, Any]:
    """The profile's ``lammps`` block, saved once the probe passed."""
    return {
        "pre_cmds": list(lammps_pre_cmds),
        "probe": {**report, "date": datetime.date.today().isoformat()},
    }


# Bash: the Kokkos_ARCH of this node's GPU, from its compute capability
# (run the script on a GPU node of the partition the MD will use).
_DETECT_ARCH = """CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
case "$CC" in
  70) ARCH=VOLTA70 ;; 75) ARCH=TURING75 ;; 80) ARCH=AMPERE80 ;; 86) ARCH=AMPERE86 ;;
  89) ARCH=ADA89 ;; 90) ARCH=HOPPER90 ;; 100) ARCH=BLACKWELL100 ;; 120) ARCH=BLACKWELL120 ;;
  *) echo "Unknown GPU compute capability '$CC' (no GPU here?); set ARCH by hand" >&2; exit 1 ;;
esac"""


def build_script(profile_name: str, profile: dict, gpu_arch: str) -> str:
    """A bash script that builds LAMMPS (KOKKOS CUDA for *gpu_arch*, PYTHON,
    ML-IAP with Python) and installs its Python module into the profile's
    venv. Meant to be read, adjusted (modules) and run by the user, in an
    interactive job or on the login node."""
    venv = (profile.get("pre_cmds") or [""])[0]
    if gpu_arch.upper() == "AUTO":
        arch_lines = _DETECT_ARCH
        where = (
            "in an interactive job on a GPU node of the partition the MD will "
            "use: the GPU architecture is read from its GPU"
        )
    else:
        arch_lines = f"ARCH={shlex.quote(gpu_arch.upper())}"
        where = "an interactive job is safest; the build itself needs no GPU"
    python = derive_python_from_venv(venv) or "python"
    return f"""#!/bin/bash
# LAMMPS for ALomancy's training.engine: lammps on HPC profile {profile_name!r}.
# Written by 'alomancy setup-lammps {profile_name}'. Read it first: load the
# compiler, CUDA and cmake modules your cluster uses below, then run it
# {where}.
# Afterwards run 'alomancy setup-lammps {profile_name}' again and answer
# that a build exists, with the commands printed at the end.
set -euo pipefail

# --- adjust: modules for a C++17 compiler, CUDA >= 12 and cmake >= 3.20
# module load gcc cuda cmake

{venv}
PYTHON={shlex.quote(python)}
{arch_lines}
echo "Kokkos GPU architecture: $ARCH"
PREFIX=${{PREFIX:-$HOME/lammps-alomancy}}
mkdir -p "$PREFIX" && cd "$PREFIX"
# nvcc writes large temporary files: keep them off a login node's small /tmp.
export TMPDIR="$PREFIX/tmp" && mkdir -p "$TMPDIR"

# ML-IAP's Python coupling is generated with Cython, which needs setuptools.
# A venv made by uv has no pip; install-python below needs it too.
"$PYTHON" -m pip --version >/dev/null 2>&1 || "$PYTHON" -m ensurepip --upgrade
"$PYTHON" -m pip install --upgrade cython setuptools wheel build

[ -d lammps ] || git clone --depth 1 --branch stable https://github.com/lammps/lammps.git
cmake -S lammps/cmake -B build \\
  -D CMAKE_BUILD_TYPE=Release \\
  -D BUILD_SHARED_LIBS=on -D LAMMPS_EXCEPTIONS=on -D BUILD_MPI=off \\
  -D PKG_KOKKOS=on -D Kokkos_ENABLE_CUDA=on -D "Kokkos_ARCH_$ARCH=on" \\
  -D Kokkos_ENABLE_SERIAL=on \\
  -D CMAKE_CXX_COMPILER="$PREFIX/lammps/lib/kokkos/bin/nvcc_wrapper" \\
  -D PKG_PYTHON=on -D PKG_ML-SNAP=on -D PKG_ML-IAP=on -D MLIAP_ENABLE_PYTHON=on \\
  -D Python_EXECUTABLE="$PYTHON"
cmake --build build -j 8
# Installs the lammps module (with liblammps.so) into the venv of $PYTHON.
cmake --build build --target install-python
# A CUDA build hands GPU arrays to Python as CuPy arrays: the CuPy wheel for
# this CUDA major version (torch's must match it).
CUDA_MAJOR=$(nvcc --version | sed -n 's/.*release \\([0-9]*\\)\\..*/\\1/p')
"$PYTHON" -m pip install "cupy-cuda${{CUDA_MAJOR}}x"

echo
echo "Done. Commands for 'alomancy setup-lammps {profile_name}' (none may be"
echo "needed: the module is in the venv): the modules you loaded above."
"""


def write_build_script(
    profile_name: str, profile: dict, gpu_arch: str, directory: Path = ALOMANCY_DIR
) -> Path:
    path = directory / f"build_lammps_{profile_name}.sh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_script(profile_name, profile, gpu_arch))
    path.chmod(0o755)
    return path


def describe(report: dict[str, Any]) -> list[str]:
    """Human-readable lines for a probe report."""
    lines = [
        f"  python:   {report.get('python')}",
        f"  LAMMPS:   {report.get('version') or 'not found'}",
        f"  KOKKOS:   {', '.join(report.get('kokkos') or []) or 'none'}",
        f"  backends: {', '.join(report.get('backends') or []) or 'none'}",
        f"  cueq:     {'yes' if report.get('cueq') else 'no'}",
    ]
    lines += [f"  problem:  {p}" for p in report.get("problems") or []]
    if report.get("ok") and "cuda" not in [
        k.lower() for k in report.get("kokkos") or []
    ]:
        lines.append(
            "  note:     KOKKOS has no CUDA here: MD will run on the CPU of the GPU node."
        )
    return lines


# ---------------------------------------------------------------------------
# Interactive wizard
# ---------------------------------------------------------------------------


def _prompt(msg: str, default: str = "") -> str:
    if default:
        answer = input(f"{msg} [{default}]: ").strip()
        return answer or default
    return input(f"{msg}: ").strip()


def _yes_no(msg: str, default: bool = False) -> bool:
    answer = input(f"{msg} {'[Y/n]' if default else '[y/N]'}: ").strip().lower()
    return default if not answer else answer.startswith("y")


def setup_lammps_wizard(profile_name: str) -> bool:
    """Interactive setup of one profile's LAMMPS. True when the profile now
    has a passing ``lammps`` block."""
    from alomancy.cli.add_hpc import write_alomancy_hpc_config

    config = _load_global_hpc_config()
    if profile_name not in config:
        print(
            f"No HPC profile {profile_name!r} in {ALOMANCY_HPC_CONFIG}; run "
            "'alomancy add-hpc' first."
        )
        return False
    profile = config[profile_name]
    print(f"\n=== LAMMPS for HPC profile {profile_name!r} ===\n")
    print(
        "training.engine: lammps runs MD in LAMMPS through ML-IAP. It needs a\n"
        "LAMMPS built with KOKKOS (CUDA), PYTHON and ML-IAP (MLIAP_ENABLE_PYTHON),\n"
        "whose Python module imports in this profile's venv."
    )
    lammps_pre_cmds: list[str] = []
    if _yes_no("Is there such a build on this cluster?", default=False):
        print(
            "Commands that make it importable after the venv is activated\n"
            "(module loads, exports); empty line to finish:"
        )
        while command := input("  > ").strip():
            lammps_pre_cmds.append(command)
        print("\nProbing on the login node (no job, no GPU)...")
        report, problem = run_probe(profile, lammps_pre_cmds)
        if report is None:
            print(f"  Probe failed: {problem}")
        else:
            for line in describe(report):
                print(line)
            if report.get("ok"):
                profile["lammps"] = lammps_block(lammps_pre_cmds, report)
                write_alomancy_hpc_config(profile_name, profile)
                print(
                    f"\nSaved the lammps block of {profile_name!r} in "
                    f"{ALOMANCY_HPC_CONFIG}. Set training.engine: lammps to use it."
                )
                return True
    print("\nNo usable LAMMPS yet. A build script for this cluster:")
    known = ", ".join(f"{gpu}={arch}" for gpu, arch in GPU_ARCHS.items())
    arch = _prompt(
        f"  Kokkos GPU architecture ({known}), or AUTO to detect it on the GPU "
        "node the script runs on",
        default="AUTO",
    )
    path = write_build_script(profile_name, profile, arch.upper())
    print(
        f"\nWrote {path}. Copy it to the cluster, adjust its module lines, run\n"
        "it there (ALomancy never submits it), then run\n"
        f"  alomancy setup-lammps {profile_name}\n"
        "again. With one MACE venv and one SevenNet venv on the same Python,\n"
        "one build serves both: install its Python module into each venv."
    )
    return False
