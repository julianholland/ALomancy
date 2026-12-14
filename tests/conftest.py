"""Test Configuration and Fixtures for ALomancy test suite."""

import copy
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

# ---------------------------------------------------------------------------
# Temporary directories on tmpfs (performance)
# ---------------------------------------------------------------------------
# GlobalDatabase construction is 13 SQLite statements, each waiting on an
# fsync: measured 3-6 s per database on a btrfs /tmp and 5 ms on tmpfs.
# With dozens of tests building databases, this alone took the full suite
# from 18 s to 278 s (8 xdist workers). So the session's basetemp goes on
# /dev/shm when it is usable; set ALOMANCY_TEST_DISK_TMP=1 (or pass
# --basetemp) to keep pytest's normal disk location instead.
# The MLIP backend this environment has: each backend is its own install
# (alomancy[mace] or alomancy[sevennet]), and a workflow checks at
# construction that its trainer is installed. Tests that build a workflow
# without testing a backend use this one; tests of one backend skip without
# it.
from alomancy.mlip.base import installed_trainers

INSTALLED_TRAINER = installed_trainers()[0]
# A stand-in HPC profile whose environment has that backend (its extras).
_TEST_HPC = {
    "hpc_name": "test-hpc",
    "pre_cmds": [],
    "partitions": ["test"],
    "extras": [INSTALLED_TRAINER],
}

_TMPFS = Path("/dev/shm")
_TMPFS_MIN_FREE = 1 << 30  # 1 GB


def _tmpfs_usable() -> bool:
    try:
        return (
            _TMPFS.is_dir()
            and os.access(_TMPFS, os.W_OK)
            and shutil.disk_usage(_TMPFS).free >= _TMPFS_MIN_FREE
        )
    except OSError:
        return False


def pytest_configure(config):
    # xdist workers get their own subdirectory of the controller's basetemp.
    if hasattr(config, "workerinput") or config.option.basetemp:
        return
    if os.environ.get("ALOMANCY_TEST_DISK_TMP") or not _tmpfs_usable():
        return
    config.option.basetemp = tempfile.mkdtemp(prefix="alomancy-pytest-", dir=_TMPFS)
    config._alomancy_tmpfs_basetemp = config.option.basetemp


def pytest_collection_modifyitems(config, items):
    """Every test must say which tier it is in: `pytest -m unit` (and the
    local/pre-commit `-m "unit and not slow"`) silently skips a test with
    no marker, which hid 19 tests from it before this check existed."""
    unmarked = [
        item.nodeid
        for item in items
        if item.get_closest_marker("unit") is None
        and item.get_closest_marker("integration") is None
    ]
    if unmarked:
        raise pytest.UsageError(
            "Test(s) without @pytest.mark.unit or @pytest.mark.integration "
            "(mark each test function):\n  " + "\n  ".join(unmarked)
        )


def pytest_unconfigure(config):
    created = getattr(config, "_alomancy_tmpfs_basetemp", None)
    if created:
        shutil.rmtree(created, ignore_errors=True)


# ---------------------------------------------------------------------------
# Utility: build test Atoms objects
# ---------------------------------------------------------------------------


def make_atoms(
    symbols: list,
    config_type=None,
    ref_energy=None,
    ref_forces=None,
    needs_relaxation=False,
    cell=10.0,
):
    n = len(symbols)
    positions = np.eye(n, 3) * 2.0
    atoms = Atoms(symbols=symbols, positions=positions, cell=[cell] * 3, pbc=True)
    if config_type is not None:
        atoms.info["config_type"] = config_type
    if ref_energy is not None:
        atoms.info["REF_energy"] = ref_energy
    if ref_forces is not None:
        atoms.arrays["REF_forces"] = np.array(ref_forces)
    if needs_relaxation:
        atoms.info["needs_relaxation"] = True
    return atoms


# ---------------------------------------------------------------------------
# Common Atoms fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def h_atom():
    return make_atoms(
        ["H"],
        config_type="IsolatedAtom",
        ref_energy=-13.6,
        ref_forces=[[0.0, 0.0, 0.0]],
    )


@pytest.fixture
def o_atom():
    return make_atoms(
        ["O"],
        config_type="IsolatedAtom",
        ref_energy=-432.0,
        ref_forces=[[0.0, 0.0, 0.0]],
    )


@pytest.fixture
def h2_dimer():
    return make_atoms(
        ["H", "H"],
        config_type="init_dimer",
        ref_energy=-31.0,
        ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
    )


@pytest.fixture
def h2o_mol():
    atoms = Atoms(
        symbols=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    atoms.info["config_type"] = "al_loop_0"
    atoms.info["REF_energy"] = -76.0
    atoms.arrays["REF_forces"] = np.zeros((3, 3))
    return atoms


@pytest.fixture
def sample_atoms(h2o_mol):
    return h2o_mol


@pytest.fixture
def sample_atoms_list(h2o_mol):
    result = []
    for i in range(5):
        a = h2o_mol.copy()
        a.positions += np.random.default_rng(i).random((3, 3)) * 0.1
        result.append(a)
    return result


# ---------------------------------------------------------------------------
# File fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_dir(tmp_path):
    return tmp_path


@pytest.fixture
def sample_xyz_file(tmp_path, h2o_mol, h_atom):
    p = tmp_path / "test_structures.xyz"
    write(str(p), [h_atom, h2o_mol], format="extxyz")
    return p


# ---------------------------------------------------------------------------
# Minimal jobs_dict
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_jobs_dict():
    return {
        "training": {"trainer": INSTALLED_TRAINER},
        "initialization": {
            "name": "initialization",
            "max_time": "1H",
            "hpc": copy.deepcopy(_TEST_HPC),
        },
        "mlip_committee": {
            "name": "mlip_committee",
            # Tests move this block to "training" when they need one.
            "trainer": INSTALLED_TRAINER,
            "num_of_models_in_committee": 3,
            "max_time": "1H",
            "hpc": copy.deepcopy(_TEST_HPC),
        },
        "structure_generation": {
            "name": "structure_generation",
            "max_time": "30m",
            "hpc": copy.deepcopy(_TEST_HPC),
        },
        "high_accuracy_evaluation": {
            "name": "high_accuracy_evaluation",
            "max_time": "10m",
            # Test atoms sit in roomy boxes; the blown-up-cell check has its
            # own tests (tests/utils_tests/test_blown_up_filter.py).
            "max_vdw_volume_ratio": None,
            "hpc": copy.deepcopy(_TEST_HPC),
        },
    }


@pytest.fixture
def write_pred_file_like_before_fix():
    """Write a {split}_pred.xyz the way ALomancy < 1.0.2 did: a
    quality_filter_reasons=[] that had already been through one read and
    write sat right before model_energy, so the header holds a bare
    "quality_filter_reasons=" that swallows model_energy on read."""
    from ase.io import read

    def write_file(path, frames):
        staged = []
        for atoms in frames:
            a = atoms.copy()
            a.info = {k: v for k, v in a.info.items() if k != "model_energy"}
            a.info["quality_filter_reasons"] = []
            staged.append(a)
        first = path.with_suffix(".stage.xyz")
        write(first, staged, format="extxyz")
        reread = list(read(first, ":", format="extxyz"))
        for a, original in zip(reread, frames, strict=True):
            a.info["model_energy"] = original.info["model_energy"]
        write(path, reread, format="extxyz")
        first.unlink()

    return write_file


@pytest.fixture
def mock_job_dict(minimal_jobs_dict):
    return minimal_jobs_dict


# ---------------------------------------------------------------------------
# Environment setup (autouse)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ALOMANCY_TEST_MODE", "1")
    monkeypatch.setenv("ALOMANCY_MOCK_EXTERNAL", "1")
    monkeypatch.setenv("ALOMANCY_TEST_DATA_DIR", str(tmp_path))


# ---------------------------------------------------------------------------
# Skip helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def skip_if_no_external():
    if os.getenv("ALOMANCY_MOCK_EXTERNAL", "1") == "1":
        pytest.skip("External dependencies not available in test environment")


@pytest.fixture
def skip_if_no_gpu():
    try:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
    except ImportError:
        pytest.skip("PyTorch not available")


# ---------------------------------------------------------------------------
# Shared GlobalDatabase instance (performance)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def _session_global_database(tmp_path_factory):
    """One real GlobalDatabase, constructed once for the whole test session.

    Constructing a GlobalDatabase bootstraps real HDF5+SQLite files on disk
    (sage_lib's Partition(storage="hybrid")) and costs ~1-3s even for a
    brand-new, empty DB -- confirmed by direct benchmarking. Dozens of tests
    across tests/core_tests/ each used to pay this cost individually via
    their own db_path=str(tmp_path / "db"), and were the single biggest
    contributor to this repo's `pytest -m unit` runtime. `shared_db` (below)
    clears this same instance before every test instead, which costs
    ~0.002s -- see GlobalDatabase.clear()'s docstring for the full
    benchmark comparison and why it's safe (global_db_id numbering is
    derived fresh from partition.N at add-time, so it isn't affected by
    reusing an instance across tests).
    """
    from alomancy.database.global_database import GlobalDatabase

    db_path = tmp_path_factory.mktemp("shared_global_db")
    return GlobalDatabase(str(db_path))


@pytest.fixture
def shared_db(_session_global_database):
    """A GlobalDatabase reused across the whole test session but cleared to
    empty before every individual test -- functionally identical to a fresh
    GlobalDatabase(db_path) for any test that doesn't care about the exact
    filesystem path, without paying that construction's ~1-3s cost per test.

    Safe under both plain `pytest` (sequential within a process) and
    pytest-xdist: xdist does spread one file's tests across workers, but
    each worker process builds its own session instance, and tests within
    a worker run one at a time, so no two tests ever share it at once. Not
    suitable for a test that specifically asserts on the
    DB's on-disk path/location, or that needs to inspect the raw contents
    of a `db_path` directory it controls -- those tests should keep
    constructing their own GlobalDatabase(str(tmp_path / "db")) directly.
    """
    _session_global_database.clear()
    return _session_global_database


# ---------------------------------------------------------------------------
# Live job status file
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_remote_status_file(monkeypatch):
    """Tests run executors from the repository root, which has a results/
    directory: keep remote_status.json out of it. Tests of the status file
    pass their own path."""
    from alomancy.remote_submission import progress

    monkeypatch.setattr(progress, "STATUS_FILE", None)
