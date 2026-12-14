"""training.engine: lammps (mlip/lammps_engine.py): settings, the
construction-time check of the trainer and the HPC profile, and the probe
that alomancy setup-lammps runs on a cluster's login node."""

import json

import pytest

from alomancy.mlip.base import installed_trainers
from alomancy.mlip.lammps_engine import (
    PROBE_MARKER,
    lammps_pre_cmds,
    parse_probe_output,
    probe,
    resolve_lammps_kwargs,
    validate_lammps_engine,
)
from alomancy.mlip.torchsim_engine import resolve_engine
from alomancy.registry import _REGISTRY, register

_TRAINER = installed_trainers()[0]
_PASSING_PROBE = {"ok": True, "backends": [_TRAINER], "kokkos": ["cuda"]}


def _sg(lammps: dict | None = None) -> dict:
    hpc = {"hpc_name": "raven_gpu", "pre_cmds": ["source /v/bin/activate"]}
    if lammps is not None:
        hpc["lammps"] = lammps
    return {"hpc": hpc}


@pytest.mark.unit
def test_lammps_is_an_engine():
    assert resolve_engine({"engine": "lammps"}) == "lammps"


@pytest.mark.unit
def test_lammps_kwargs_defaults_and_validation():
    assert resolve_lammps_kwargs({}) == {"cueq": False}
    assert resolve_lammps_kwargs({"lammps_kwargs": {"cueq": True}}) == {"cueq": True}
    with pytest.raises(ValueError, match="unknown key"):
        resolve_lammps_kwargs({"lammps_kwargs": {"kokkos": "on"}})
    with pytest.raises(ValueError, match="true or false"):
        resolve_lammps_kwargs({"lammps_kwargs": {"cueq": "yes"}})


@pytest.mark.unit
def test_a_profile_with_a_passing_probe_is_accepted():
    validate_lammps_engine(
        {"engine": "lammps"},
        _TRAINER,
        _sg({"pre_cmds": ["module load lammps"], "probe": _PASSING_PROBE}),
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "lammps", [None, {"pre_cmds": []}, {"probe": {"ok": False, "backends": []}}]
)
def test_a_profile_without_a_passing_probe_names_setup_lammps(lammps):
    with pytest.raises(ValueError, match="alomancy setup-lammps raven_gpu"):
        validate_lammps_engine({"engine": "lammps"}, _TRAINER, _sg(lammps))


@pytest.mark.unit
def test_a_probe_without_the_trainers_backend_raises():
    other = next(b for b in ("mace", "sevennet") if b != _TRAINER)
    lammps = {"probe": {"ok": True, "backends": [other]}}
    with pytest.raises(ValueError, match=f"not for the {_TRAINER!r} trainer"):
        validate_lammps_engine({"engine": "lammps"}, _TRAINER, _sg(lammps))


@pytest.mark.unit
def test_other_engines_need_no_lammps_but_still_check_its_settings():
    validate_lammps_engine({"engine": "ase"}, _TRAINER, _sg())
    with pytest.raises(ValueError, match="unknown key"):
        validate_lammps_engine(
            {"engine": "ase", "lammps_kwargs": {"bad": 1}}, _TRAINER, _sg()
        )


@pytest.mark.unit
def test_a_trainer_without_an_mliap_model_is_rejected():
    # test_base's backend-free EMT trainer has no ML-IAP model.
    register(
        "mlip_trainer",
        "emt_lammps",
        "tests.mlip_train_tests.test_base",
        trainer_class="EMTTrainer",
    )
    try:
        with pytest.raises(ValueError, match="no LAMMPS ML-IAP model"):
            validate_lammps_engine({"engine": "lammps"}, "emt_lammps", _sg())
    finally:
        del _REGISTRY["mlip_trainer"]["emt_lammps"]


@pytest.mark.unit
def test_lammps_pre_cmds():
    assert lammps_pre_cmds({"lammps": {"pre_cmds": ["module load x"]}}) == [
        "module load x"
    ]
    assert lammps_pre_cmds({}) == []
    with pytest.raises(ValueError, match="list of shell commands"):
        lammps_pre_cmds({"lammps": {"pre_cmds": "module load x"}})


@pytest.mark.unit
def test_probe_output_is_found_among_other_output():
    report = {"ok": True, "problems": [], "backends": ["mace"]}
    output = "Loading modules\nsome banner\n" + PROBE_MARKER + json.dumps(report) + "\n"
    assert parse_probe_output(output) == report
    assert parse_probe_output("no report here") is None


@pytest.mark.unit
def test_probe_reports_what_is_missing():
    """Whatever this environment has, the report is complete and ``ok``
    exactly when nothing is missing."""
    report = probe()
    assert set(report) >= {"ok", "problems", "python", "version", "kokkos", "backends"}
    assert report["ok"] == (not report["problems"])
    assert _TRAINER in report["backends"] or report["problems"]


@pytest.mark.unit
def test_cueq_needs_cuequivariance_on_the_cluster():
    lammps = {"probe": {**_PASSING_PROBE, "cueq": False}}
    with pytest.raises(ValueError, match="cuEquivariance doesn't import"):
        validate_lammps_engine(
            {"engine": "lammps", "lammps_kwargs": {"cueq": True}}, _TRAINER, _sg(lammps)
        )
    lammps = {"probe": {**_PASSING_PROBE, "cueq": True}}
    validate_lammps_engine(
        {"engine": "lammps", "lammps_kwargs": {"cueq": True}}, _TRAINER, _sg(lammps)
    )


@pytest.mark.unit
def test_cupy_package_follows_torchs_cuda():
    import torch

    from alomancy.mlip.lammps_engine import cupy_package

    major = (torch.version.cuda or "").split(".")[0]
    expected = f"cupy-cuda{major}x" if major else "cupy-cuda<CUDA major>x"
    assert cupy_package() == expected
