"""classify_dft_failure: why a DFT structure failed, from the executor's
failure record and the calculator outputs salvaged into its output dir."""

import pytest

from alomancy.high_accuracy_evaluation.failures import (
    DIED,
    MISSING_FORCES,
    OTHER,
    RETRYABLE,
    SCF_NOT_CONVERGED,
    SRUN,
    WALLTIME,
    classify_dft_failure,
)

_CALLED_PROCESS = (
    "CalledProcessError: Command '['srun', 'pw.x', '-in', 'espresso.pwi']' "
    "returned non-zero exit status 1."
)


def _output(tmp_path, files: dict[str, str]):
    out = tmp_path / "ase_output_0"
    out.mkdir()
    for name, text in files.items():
        (out / name).write_text(text)
    return out


@pytest.mark.unit
def test_qe_srun_failure_is_told_from_the_same_exception_by_its_stderr(tmp_path):
    out = _output(
        tmp_path,
        {
            "espresso.err": "srun: error: Unable to create step for job 123: "
            "Memory required by task is not available\n"
        },
    )
    assert classify_dft_failure(_CALLED_PROCESS, out) == SRUN


@pytest.mark.unit
def test_qe_scf_abort_is_told_from_the_same_exception_by_its_output(tmp_path):
    out = _output(
        tmp_path,
        {
            "espresso.pwo": "     convergence NOT achieved after 100 iterations: "
            "stopping\n",
            "espresso.err": "",
        },
    )
    assert classify_dft_failure(_CALLED_PROCESS, out) == SCF_NOT_CONVERGED


@pytest.mark.unit
def test_vasp_unconverged_scf_from_refresh_dft_labels(tmp_path):
    failure = "ValueError: DFT electronic calculation did not converge (<path>)"
    assert classify_dft_failure(failure, tmp_path / "missing") == SCF_NOT_CONVERGED


@pytest.mark.unit
def test_orca_and_aims_scf_wording(tmp_path):
    orca = _output(tmp_path, {"orca.out": "  SCF NOT CONVERGED AFTER 125 CYCLES\n"})
    assert classify_dft_failure(_CALLED_PROCESS, orca) == SCF_NOT_CONVERGED
    aims = tmp_path / "aims"
    aims.mkdir()
    (aims / "aims.out").write_text("  * SCF cycle not converged.\n")
    assert classify_dft_failure("ParseError: did not finish", aims) == (
        SCF_NOT_CONVERGED
    )


@pytest.mark.unit
def test_slurm_walltime_kill_from_the_died_job_message(tmp_path):
    failure = (
        "ExPyReJobDiedError: Job died. job stderr: slurmstepd: error: *** JOB "
        "4242 ON node17 CANCELLED AT 2026-12-01T03:00:00 DUE TO TIME LIMIT ***"
    )
    assert classify_dft_failure(failure, tmp_path / "missing") == WALLTIME


@pytest.mark.unit
def test_missing_forces(tmp_path):
    failure = (
        "ValueError: Structure is marked as already_computed but is missing "
        "REF_energy or REF_forces. Original error: forces not present in this "
        "calculation"
    )
    assert classify_dft_failure(failure, tmp_path / "missing") == MISSING_FORCES


@pytest.mark.unit
def test_died_without_a_recognised_cause(tmp_path):
    failure = "ExPyReJobDiedError: Job died. job stderr: Bus error (core dumped)"
    assert classify_dft_failure(failure, tmp_path / "missing") == DIED


@pytest.mark.unit
def test_bundled_structure_classified_from_its_bundle_error(tmp_path):
    """A structure that failed inside a bundle whose job succeeded has no
    failure record of its own, only bundle_error.txt."""
    out = _output(
        tmp_path,
        {"bundle_error.txt": "Traceback ...\nsrun: error: Unable to create step\n"},
    )
    assert classify_dft_failure(None, out) == SRUN


@pytest.mark.unit
def test_unknown_failure_is_other(tmp_path):
    assert classify_dft_failure("KeyError: 'pseudo_dict'", tmp_path) == OTHER
    assert classify_dft_failure(None, tmp_path / "missing") == OTHER


@pytest.mark.unit
def test_only_transient_classes_are_retried():
    assert {SRUN, DIED} == RETRYABLE
