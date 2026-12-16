"""ExPyRe internals ALomancy patches or relies on still have the shape it uses.

pyproject.toml pins expyre-wfl to a tested range; these tests are what makes
raising that pin safe. Each failure names the ALomancy code that depends on
the internal, so a new ExPyRe version shows exactly what to adapt.
"""

import inspect
import re
import sqlite3
from importlib.metadata import version

import pytest
from expyre import func as expyre_func
from expyre import jobsdb as expyre_jobsdb
from expyre import system as expyre_system
from expyre.func import ExPyRe, ExPyReJobDiedError, ExPyReTimeoutError


def _params(function) -> set[str]:
    return set(inspect.signature(function).parameters)


@pytest.mark.unit
def test_installed_version_is_in_the_tested_range():
    major, minor, patch = (int(p) for p in version("expyre-wfl").split(".")[:3])
    assert (0, 1, 6) <= (major, minor, patch) < (0, 2, 0), (
        "expyre-wfl outside the tested range in pyproject.toml; run these tests "
        "against it before widening the pin"
    )


@pytest.mark.unit
def test_sync_remote_results_status_is_a_method_to_wrap():
    """remote_submission/executor.py (_ensure_expyre_sync_serialized) replaces it with a
    per-host locked wrapper that calls the original with the same args."""
    # Read from expyre's source: once the executor has run (another test in
    # this process), the class attribute is ALomancy's own wrapper.
    assert re.search(
        r"def sync_remote_results_status\(self, sync_all=True, force_sync=False",
        inspect.getsource(expyre_func),
    )


@pytest.mark.unit
def test_copy_is_a_static_helper():
    """executor.py (_salvage_partial_output) calls ExPyRe._copy(in, out, glob)."""
    assert isinstance(inspect.getattr_static(ExPyRe, "_copy"), staticmethod)
    assert list(inspect.signature(ExPyRe._copy).parameters) == [
        "in_dir",
        "out_dir",
        "file_glob",
    ]


@pytest.mark.unit
def test_job_methods_take_the_keywords_alomancy_passes():
    """executor.py (_run_single_job, _get_results_with_resume, cleanup_jobs)."""
    assert {"resources", "system_name", "force_rerun"} <= _params(ExPyRe.start)
    assert {"timeout", "check_interval", "quiet"} <= _params(ExPyRe.get_results)
    assert {"wipe", "dry_run"} <= _params(ExPyRe.clean)
    for name in ("mark_processed", "cancel", "from_jobsdb"):
        assert callable(getattr(ExPyRe, name)), name


@pytest.mark.unit
def test_job_state_attributes_are_set_in_init():
    """executor.py reads job.recreated (reattached jobs) and job.stage_dir."""
    source = inspect.getsource(ExPyRe.__init__)
    assert "self.recreated" in source
    assert "self.stage_dir" in source


@pytest.mark.unit
def test_stage_dir_marker_files_keep_their_names():
    """executor.py (_run_single_job, _salvage_partial_output) checks
    _expyre_job_started and reads _expyre_output_files in a job's stage dir."""
    source = inspect.getsource(expyre_func)
    assert "_expyre_job_started" in source
    assert "_expyre_output_files" in source


@pytest.mark.unit
def test_failure_exceptions_exist():
    """executor.py tells died jobs (resubmitted once) from timeouts (resumed)."""
    assert issubclass(ExPyReJobDiedError, Exception)
    assert issubclass(ExPyReTimeoutError, TimeoutError)


@pytest.mark.unit
def test_jobsdb_execute_and_connection_can_be_replaced(tmp_path):
    """executor.py (_ensure_expyre_db_thread_safe) reconnects JobsDB.db with
    check_same_thread=False from db_filename and wraps JobsDB._execute,
    whose callers consume its cursor as an iterable."""
    db = expyre_jobsdb.JobsDB(tmp_path / "jobs.db")
    assert isinstance(db.db, sqlite3.Connection)
    assert db.db_filename == tmp_path / "jobs.db"
    assert {"cmd"} <= _params(db._execute)
    assert list(db.jobs()) == []


@pytest.mark.unit
def test_system_appends_rundir_extra_as_the_last_segment():
    """alomancy/__init__.py (_shorten_rundir_extra) rewrites remote_rundir's
    last segment, which ExPyRe builds as <rundir>/<rundir_extra>."""
    system = expyre_system.System(
        host="example",
        partitions={},
        scheduler="slurm",
        rundir="/remote/run_expyre",
        rundir_extra="host-_some_path",
    )
    assert system.remote_rundir == "/remote/run_expyre/host-_some_path"
    assert "remsh_cmd" in _params(expyre_system.System)


@pytest.mark.unit
def test_config_builds_rundir_extra_from_hostname_and_stage_dir():
    """alomancy/__init__.py rebuilds ExPyRe's rundir_extra as
    $HOSTNAME + '-' + the local stage dir with '/' replaced by '_'."""
    from expyre import config as expyre_config

    source = inspect.getsource(expyre_config)
    assert "os.environ.get('HOSTNAME', 'unkownhost') + '-' +" in source
    assert "replace('/', '_')" in source


@pytest.mark.unit
def test_failed_subprocess_warning_exists():
    """alomancy/__init__.py filters expyre's rsync retry warnings by category."""
    from expyre.subprocess import FailedSubprocessWarning

    assert issubclass(FailedSubprocessWarning, Warning)
