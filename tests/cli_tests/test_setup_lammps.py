"""alomancy setup-lammps: the probe command, the saved block and the build
script (the ssh and prompts around them are thin)."""

import json
from unittest import mock

import pytest

from alomancy.cli.setup_lammps import (
    build_script,
    describe,
    lammps_block,
    probe_command,
    run_probe,
    write_build_script,
)
from alomancy.mlip.lammps_engine import PROBE_MARKER

_PROFILE = {
    "hpc_name": "raven_gpu",
    "pre_cmds": ["source /u/me/.venvs/al/bin/activate"],
}


@pytest.mark.unit
def test_probe_runs_after_the_venv_and_the_lammps_commands():
    assert probe_command(_PROFILE, ["module load lammps/2026"]) == (
        "source /u/me/.venvs/al/bin/activate && module load lammps/2026 && "
        "python -m alomancy.mlip.lammps_engine"
    )


@pytest.mark.unit
def test_run_probe_reads_the_report_among_other_output():
    report = {"ok": True, "problems": [], "backends": ["mace"], "kokkos": ["cuda"]}
    stdout = "module banner\n" + PROBE_MARKER + json.dumps(report) + "\n"
    with (
        mock.patch("alomancy.cli.setup_lammps.resolve_hpc_host", return_value="raven"),
        mock.patch(
            "alomancy.cli.setup_lammps.run_ssh_command", return_value=(True, stdout, "")
        ) as ssh,
    ):
        got, problem = run_probe(_PROFILE, [])
    assert got == report and problem == ""
    assert ssh.call_args.args[0] == "raven"


@pytest.mark.unit
def test_run_probe_without_a_report_says_why():
    with (
        mock.patch("alomancy.cli.setup_lammps.resolve_hpc_host", return_value="raven"),
        mock.patch(
            "alomancy.cli.setup_lammps.run_ssh_command",
            return_value=(False, "", "No module named alomancy.mlip.lammps_engine"),
        ),
    ):
        got, problem = run_probe(_PROFILE, [])
    assert got is None
    assert "upgrade-hpc" in problem and "No module named" in problem


@pytest.mark.unit
def test_the_saved_block_holds_the_commands_and_the_probe():
    block = lammps_block(["module load lammps"], {"ok": True, "backends": ["mace"]})
    assert block["pre_cmds"] == ["module load lammps"]
    assert block["probe"]["ok"] is True and "date" in block["probe"]


@pytest.mark.unit
def test_build_script_targets_the_profiles_venv_and_gpu(tmp_path):
    script = build_script("raven_gpu", _PROFILE, "AMPERE80")
    assert "PYTHON=/u/me/.venvs/al/bin/python" in script
    assert "ARCH=AMPERE80" in script and '"Kokkos_ARCH_$ARCH=on"' in script
    for flag in (
        "PKG_KOKKOS=on",
        "Kokkos_ENABLE_CUDA=on",
        "PKG_PYTHON=on",
        "PKG_ML-IAP=on",
        "MLIAP_ENABLE_PYTHON=on",
        "BUILD_SHARED_LIBS=on",
    ):
        assert flag in script
    assert "cython setuptools" in script  # ML-IAP's Cython step needs both
    assert "install-python" in script
    assert "ensurepip" in script  # uv venvs have no pip
    assert '"cupy-cuda${CUDA_MAJOR}x"' in script
    assert 'export TMPDIR="$PREFIX/tmp"' in script
    path = write_build_script("raven_gpu", _PROFILE, "AMPERE80", directory=tmp_path)
    assert path.name == "build_lammps_raven_gpu.sh" and path.stat().st_mode & 0o100


@pytest.mark.unit
def test_describe_notes_a_cpu_only_kokkos():
    lines = describe({"ok": True, "kokkos": ["openmp"], "backends": ["mace"]})
    assert any("no CUDA" in line for line in lines)


@pytest.mark.unit
def test_build_script_can_detect_the_gpu():
    script = build_script("raccoon", _PROFILE, "auto")
    assert "nvidia-smi --query-gpu=compute_cap" in script
    assert "80) ARCH=AMPERE80" in script and "90) ARCH=HOPPER90" in script
