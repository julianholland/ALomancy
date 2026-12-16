"""Why a DFT job failed, for the retry and the loop report.

A failed job leaves two kinds of evidence locally: the failure the executor
recorded (``RemoteJobExecutor.failures``: the exception's type and message,
which for a job Slurm killed includes the job's stderr), and the calculator
output files salvaged into the job's ``ase_output_<slot>`` directory. The
exception alone isn't enough: QE, FHI-aims and ORCA report both an srun
failure and an SCF abort as ``CalledProcessError``, and only the output tells
them apart.

``classify_dft_failure`` reads both and returns one class. The patterns are
code-agnostic (every file in the output directory is scanned); a new
evaluator adds its own wording to ``_PATTERNS``. Only ``RETRYABLE`` classes
are submitted again in the same loop: the others would fail the same way
with the same input.
"""

import re
from pathlib import Path

#: Classes, in the order they are tested: the first whose pattern matches
#: wins (a job killed at the walltime may also show an unfinished SCF).
WALLTIME = "walltime"
SRUN = "srun"
SCF_NOT_CONVERGED = "scf_not_converged"
MISSING_FORCES = "missing_forces"
DIED = "died"
OTHER = "other"

#: Transient failures: the same input can succeed on another attempt.
RETRYABLE = frozenset({SRUN, DIED})

#: How the loop report names each class.
LABELS = {
    WALLTIME: "walltime",
    SRUN: "srun",
    SCF_NOT_CONVERGED: "SCF not converged",
    MISSING_FORCES: "missing forces",
    DIED: "job died",
    OTHER: "other",
}

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Slurm's message for a job killed at its time limit; QE's own limit
    # (max_seconds).
    (
        WALLTIME,
        re.compile(r"DUE TO TIME LIMIT|Maximum CPU time exceeded", re.IGNORECASE),
    ),
    (
        SRUN,
        re.compile(
            r"srun: error|Unable to create step|step creation temporarily "
            r"disabled|srun: Job step aborted",
            re.IGNORECASE,
        ),
    ),
    (
        SCF_NOT_CONVERGED,
        re.compile(
            # refresh_dft_labels (utils/dft_utils.py), e.g. VASP
            r"DFT electronic calculation did not converge"
            # Quantum ESPRESSO
            r"|convergence NOT achieved"
            # ORCA
            r"|SCF NOT CONVERGED|Wavefunction not fully converged"
            # FHI-aims
            r"|SCF cycle not converged|scf cycle did not converge",
            re.IGNORECASE,
        ),
    ),
    (
        MISSING_FORCES,
        re.compile(
            # clean_structures (utils/clean_structures.py)
            r"missing REF_energy or REF_forces"
            r"|DFT forces must be finite"
            # ASE's PropertyNotImplementedError
            r"|forces not present",
            re.IGNORECASE,
        ),
    ),
)

#: Text outputs worth reading, and how much of each (the end holds the error).
_TAIL_BYTES = 20_000
_TEXT_SUFFIXES = frozenset({".err", ".out", ".pwo", ".log", ".txt"})
_TEXT_NAMES = frozenset({"OUTCAR", "stdout", "stderr"})


def _output_texts(output_dir: Path) -> list[str]:
    """The tails of the text outputs in *output_dir* (missing: none)."""
    if not output_dir.is_dir():
        return []
    texts = []
    for path in sorted(output_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix not in _TEXT_SUFFIXES and path.name not in _TEXT_NAMES:
            continue
        with open(path, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - _TAIL_BYTES))
            texts.append(f.read().decode(errors="replace"))
    return texts


def classify_dft_failure(failure: str | None, output_dir: str | Path) -> str:
    """The class of one failed DFT structure, from the executor's *failure*
    text (None if the job itself succeeded, e.g. a bundle whose other
    structures did) and the outputs in *output_dir*."""
    texts = [failure or "", *_output_texts(Path(output_dir))]
    for name, pattern in _PATTERNS:
        if any(pattern.search(text) for text in texts):
            return name
    if failure and failure.startswith("ExPyReJobDiedError"):
        return DIED
    return OTHER
