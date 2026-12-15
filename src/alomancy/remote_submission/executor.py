import fcntl
import logging
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Union, cast

from expyre.func import ExPyRe, ExPyReJobDiedError, ExPyReTimeoutError

from alomancy.configs.remote_info import RemoteInfo
from alomancy.remote_submission import progress, reconnect
from alomancy.remote_submission.canonical import canonical_args
from alomancy.utils import logging_config, ssh_master
from alomancy.utils.rsh import is_ssh_auth_failure

logger = logging.getLogger(__name__)

_expyre_db_lock = threading.Lock()
_expyre_db_patched = False

# Matches expyre's own JobsDB.status_group["ongoing"] (jobsdb.py) -- a job in
# one of these statuses has neither reached a terminal status nor produced
# usable results yet, but it also hasn't been declared dead. Used by
# cleanup_jobs (to avoid mark_processed()-ing a job that might still be
# genuinely running remotely) and folded into _RESUMABLE_JOB_STATUSES below.
_ONGOING_JOB_STATUSES = frozenset({"created", "submitted", "started"})

# Statuses for which a get_results() exception is safe to resume rather than
# treat as terminal. Deliberately wider than _ONGOING_JOB_STATUSES: reading
# expyre/func.py shows self.status is set to 'succeeded' (in memory and in
# the DB) *before* it attempts to copy output files back to cwd
# (ExPyRe._copy, inside the `if self.status == 'succeeded':` block) -- so a
# local failure during that copy-out (e.g. "No space left on device", the
# same class of transient issue this module already resumes) raises with
# status already 'succeeded'. That's the remote computation having
# genuinely finished, with only the local copy left to retry -- re-entering
# get_results() is safe and effective here too: remote status is already
# 'done', so the loop skips straight back to re-attempting the copy. Only
# 'failed'/'died' (expyre's other two terminal statuses, both also set
# before raising) are excluded -- those are the only two cases where
# retrying is actually pointless.
_RESUMABLE_JOB_STATUSES = _ONGOING_JOB_STATUSES | {"succeeded"}

# Kept open for the lifetime of this process once acquired -- see
# acquire_local_expyre_lock. A plain reference (rather than closing it) is
# what keeps the OS-level flock held.
_expyre_root_lock_handle = None
_expyre_root_lock_guard = threading.Lock()


def acquire_local_expyre_lock() -> None:
    """Exclusively lock this process's resolved ExPyRe local_stage_dir,
    raising immediately if another alomancy process already holds it.

    _ensure_expyre_db_thread_safe/_get_ssh_call_lock above only serialize
    *threads within this one process* -- a plain threading.Lock gives zero
    protection between two separate alomancy processes (e.g. concurrent AL
    runs on different machines) that resolve to the same local_stage_dir,
    which happens whenever they share a jobs.db over a shared home
    directory (see alomancy/__init__.py's _ensure_local_expyre_root, which
    gives each run its own local_stage_dir by default and makes this a
    last-resort guard rather than the primary defense). A second process
    mutating that same sqlite file/job-stage-dir tree outside this
    process's control can make a job's row vanish out from under this
    process's poll loop, surfacing as a bare IndexError deep in expyre
    (func.py's "list(config.db.jobs(id=...))[0]" pattern) with no
    indication of why -- exactly the failure mode this guard exists to
    turn into an immediate, actionable error instead.

    fcntl.flock (not a hand-rolled PID file) is used because the OS
    releases it automatically the moment this process's file descriptor
    closes -- including on a crash or kill -9 -- so a dead process can
    never leave a stale lock blocking a legitimate restart. POSIX-only,
    which matches this codebase's Linux/HPC-only environment.

    Call once, early (pre_run_checks, before any remote submission); the
    lock is held for the rest of this process's lifetime by keeping the
    open file handle referenced in _expyre_root_lock_handle. A no-op if
    this process already holds it, or if expyre has no local_stage_dir
    resolved yet (e.g. no HPC configured) -- nothing to guard in that case.

    The check-and-set of _expyre_root_lock_handle is itself guarded by
    _expyre_root_lock_guard (double-checked locking, matching
    _get_ssh_call_lock's pattern above): fcntl.flock is scoped per *open
    file description*, not per-process, so if this function ever ran from
    two threads in the same process at once, both could see the handle as
    unset and each open() a fresh file description to the same lock_path --
    the second would then fail to flock() against the first and raise
    "another alomancy process already holds the lock" against its own
    process. In current usage pre_run_checks() only ever calls this once
    from the main thread before any worker threads start, so this can't
    actually happen today, but the guard costs nothing and keeps this
    function safe under any future call pattern.
    """
    global _expyre_root_lock_handle
    if _expyre_root_lock_handle is not None:
        return

    with _expyre_root_lock_guard:
        if _expyre_root_lock_handle is not None:
            return

        from expyre import config as expyre_config

        local_stage_dir = expyre_config.local_stage_dir
        if local_stage_dir is None:
            return

        lock_path = Path(local_stage_dir) / "alomancy.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+")  # noqa: SIM115 -- must outlive this function to hold the lock
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.seek(0)
            holder = (
                fh.read().strip() or "<unknown, lock held before this field existed>"
            )
            fh.close()
            raise RuntimeError(
                f"Another alomancy process already holds the lock on "
                f"{local_stage_dir} (recorded holder: {holder}). Running two "
                "alomancy processes against the same ExPyRe local_stage_dir/"
                "jobs.db at once can corrupt job-tracking state. If that "
                f"process has genuinely exited without cleaning up, delete "
                f"{lock_path} and retry."
            ) from None

        fh.seek(0)
        fh.truncate()
        fh.write(
            f"pid={os.getpid()} host={socket.gethostname()} "
            f"started={datetime.now().isoformat()}\n"
        )
        fh.flush()
        _expyre_root_lock_handle = fh


# One lock per HPC system_name (not one global lock): guards every
# ssh-invoking call ExPyRe makes on a job's behalf for that host --
# job.start() (mkdir/stage-input/sbatch submit) and
# sync_remote_results_status() (squeue status + rsync results, called from
# inside get_results()'s polling loop). Both shell out over that host's own
# shared multiplexed control connection; letting max_num_of_concurrent_jobs threads
# hit either one simultaneously can exceed whatever session/connection cap
# the remote sshd enforces, at which point the excess sessions silently fall
# back to a fresh, separately-authenticated connection that hangs forever if
# that auth needs interactive input nobody is present to provide. Scoping per
# system_name (rather than one lock shared process-wide) means two
# RemoteJobExecutors targeting different, unrelated HPC hosts never serialize
# against each other's ssh traffic -- only calls that actually share one
# host's connection contend for the same lock. Each lock only wraps the brief
# moment of the actual subprocess call, not get_results()'s check_interval
# sleeps, so each job's own polling cadence -- and hence real completion
# order -- stays independent.
_ssh_call_locks: dict[str, threading.Lock] = {}
_ssh_call_locks_guard = threading.Lock()
_expyre_sync_patched = False

# Per-host counters used to coalesce redundant sync_remote_results_status()
# calls -- see _ensure_expyre_sync_serialized.
_sync_generations: dict[str, int] = {}


def _get_ssh_call_lock(sys_name: str) -> threading.Lock:
    """Return the shared ssh-call lock for one HPC system, creating it on
    first use (double-checked under _ssh_call_locks_guard, which is only
    ever held for the instant of a dict lookup/insert -- never for the ssh
    call itself)."""
    lock = _ssh_call_locks.get(sys_name)
    if lock is not None:
        return lock
    with _ssh_call_locks_guard:
        lock = _ssh_call_locks.get(sys_name)
        if lock is None:
            lock = threading.Lock()
            _ssh_call_locks[sys_name] = lock
        return lock


def _acquire_ssh_call_lock_or_raise(
    sys_name: str, timeout: float | None, description: str
) -> threading.Lock:
    """Acquire the per-host ssh-call lock, raising TimeoutError rather than
    blocking forever if it isn't free within `timeout` seconds (None blocks
    indefinitely -- Lock.acquire's own default). Caller must release() the
    returned lock, typically via try/finally.

    A wait this long means the thread currently holding the lock isn't just
    busy -- it's been longer than this job's own expected total runtime
    (get_remote_info sets `timeout` from the job's max_time/max_go_time) just
    to get a turn to touch ssh at all. That points at the lock holder being
    genuinely stuck: most likely the shared multiplexed control connection
    to this host died (network blip, remote sshd restart, ServerAliveCountMax
    teardown) and the next ssh call fell back to a fresh connection needing
    interactive auth (password/OTP) that nobody is present to provide -- see
    executor.py's module docstring comment above _ssh_call_locks. Giving up
    here can't un-stick that original hung ssh subprocess (this lock timeout
    doesn't touch it), but it stops every *other* job on the host from
    silently hanging alongside it: they fail loudly and promptly instead,
    matching how a mid-run hang would have surfaced before ssh calls were
    serialized at all -- one stuck job, not the whole host.
    """
    lock = _get_ssh_call_lock(sys_name)
    effective_timeout = -1 if timeout is None else timeout
    if not lock.acquire(timeout=effective_timeout):
        raise TimeoutError(
            f"Timed out after {effective_timeout:.0f}s waiting for the "
            f"ssh-call lock for host '{sys_name}' ({description}). Another "
            "job's ssh call on this host appears stuck -- most likely the "
            "shared control connection died and a fresh connection needs "
            "interactive auth (password/OTP) nobody is present to provide. "
            "Treating this job as failed rather than waiting indefinitely."
        )
    return lock


@contextmanager
def _ssh_call_lock(
    sys_name: str, timeout: float | None, description: str
) -> Iterator[None]:
    """Acquire the per-host ssh-call lock for the duration of the with-block,
    always releasing it on exit. Thin wrapper around
    _acquire_ssh_call_lock_or_raise so every call site doesn't repeat the
    same acquire/try/finally-release triplet."""
    lock = _acquire_ssh_call_lock_or_raise(sys_name, timeout, description)
    try:
        yield
    finally:
        lock.release()


def _ensure_expyre_sync_serialized() -> None:
    """Serialize ExPyRe's remote status/file sync calls behind a per-host
    lock from _get_ssh_call_lock, and coalesce redundant calls.

    sync_remote_results_status() is where get_results()'s polling loop
    actually shells out: system.scheduler.status(...) (ssh squeue-equivalent)
    and system.get_remotes(...) (ssh/rsync). Every job being monitored runs
    its own independent get_results() loop in its own thread, so without
    this, up to max_num_of_concurrent_jobs threads can trigger these simultaneously
    -- this was observed in production as a stuck ``squeue`` subprocess
    exactly like the stuck job.start() calls this module already guards
    against.

    The calls this codebase makes always use sync_all=True (ExPyRe's
    default, never overridden here), meaning one call already syncs every
    job on that host, not just the caller's own. So once a thread has waited
    for the lock, another thread may have already done a full sync for that
    host in the meantime, making its own call redundant -- purely wasted
    ssh/rsync round-trips, and enough of them queued up can push a polling
    round past check_interval. _sync_generations makes each thread check,
    right after acquiring the lock, whether a sync has completed since it
    decided it needed one; if so, it skips its own call rather than
    repeating an already-fresh result.

    Lock acquisition is bounded by the job's own _alomancy_lock_timeout
    (stashed on the ExPyRe instance by _run_single_job right after start(),
    from remote_info.lock_timeout) -- see _acquire_ssh_call_lock_or_raise.

    Idempotent; patches the class once regardless of how many ExPyRe
    instances/threads call it.
    """
    global _expyre_sync_patched
    if _expyre_sync_patched:
        return

    orig_sync = ExPyRe.sync_remote_results_status

    def _locked_sync(self, *args, **kwargs):
        sys_name = self.system_name
        seen_generation = _sync_generations.get(sys_name, 0)
        with _ssh_call_lock(
            sys_name,
            getattr(self, "_alomancy_lock_timeout", None),
            f"sync_remote_results_status() for job {getattr(self, 'id', '?')}",
        ):
            if _sync_generations.get(sys_name, 0) != seen_generation:
                # Another thread already ran a full sync for this host
                # while we waited for the lock -- nothing left to do.
                return None
            try:
                result = orig_sync(self, *args, **kwargs)
            except Exception as exc:
                progress.TRACKER.sync_failed(sys_name, exc)
                if is_ssh_auth_failure(exc):
                    _note_ssh_auth_lost(sys_name)
                raise
            _sync_generations[sys_name] = _sync_generations.get(sys_name, 0) + 1
            if progress.TRACKER.synced(sys_name, _remote_statuses(sys_name)):
                logger.info(
                    "ssh to %s works again; polling continues.",
                    sys_name,
                    extra={"event": "ssh_auth_restored", "data": {"system": sys_name}},
                )
            return result

    ExPyRe.sync_remote_results_status = _locked_sync
    _expyre_sync_patched = True


def _ssh_host(sys_name: str) -> str:
    """The ssh host ExPyRe uses for *sys_name* (the system name if unknown)."""
    from expyre import config as expyre_config

    system = (expyre_config.systems or {}).get(sys_name)
    return str(getattr(system, "host", None) or sys_name)


def _note_ssh_auth_lost(sys_name: str) -> None:
    """Record that ssh to *sys_name* can't log in, warning once per outage.

    With alomancy-rsh (utils/rsh.py) a call made after the run's ssh master
    died fails at once instead of waiting on a hidden password prompt;
    _get_results_with_resume and job.start() then wait for a login rather
    than spending the job's retry budget. The live panel shows the same
    instruction and logs in again on the L key (relogin)."""
    host = _ssh_host(sys_name)
    if progress.TRACKER.mark_auth_lost(sys_name, host):
        logger.warning(
            "ssh to %s can't log in (its ssh connection is gone): press L in "
            "the run's terminal, or run `alomancy login` in the run directory, "
            "to log in again. Jobs keep waiting and polling resumes on its own "
            "once ssh works.",
            sys_name,
            extra={"event": "ssh_auth_lost", "data": {"system": sys_name}},
        )


def _note_ssh_auth_restored(sys_name: str) -> None:
    if progress.TRACKER.auth_restored(sys_name):
        logger.info(
            "ssh to %s works again; polling continues.",
            sys_name,
            extra={"event": "ssh_auth_restored", "data": {"system": sys_name}},
        )


def relogin(sys_name: str) -> bool:
    """Log in to *sys_name*'s host again, interactively, by reopening the
    run's ssh master (utils/ssh_master.py). Called from the live panel's L
    key with the terminal handed over (progress.terminal_handoff). Every
    system on the same host is restored with it. Returns whether ssh works
    again."""
    host = ssh_master.MASTERS.hosts.get(sys_name) or _ssh_host(sys_name)
    if not ssh_master.MASTERS.active:
        logger.warning(
            "This run doesn't own its ssh connections (ALOMANCY_OWN_SSH_MASTER=0): "
            "run `ssh %s` in another terminal to log in again.",
            host,
        )
        return False
    sys.stdout.write(
        f"Logging in to {sys_name} ({host}), the run's ssh connection. "
        "Ctrl-C to cancel.\n"
    )
    sys.stdout.flush()
    try:
        ok = ssh_master.MASTERS.login(host)
    except KeyboardInterrupt:
        ok = False
    if not ok:
        logger.warning("Login to %s (%s) failed; jobs keep waiting.", sys_name, host)
        return False
    for system in ssh_master.MASTERS.systems_for(host) or [sys_name]:
        _note_ssh_auth_restored(system)
    return True


# Failed non-interactive reopens of a host whose login needs a password or
# OTP: host -> (monotonic time of the next allowed attempt, current delay).
# Each attempt is a failed sshd login, so they back off instead of
# repeating every SSH_WATCH_INTERVAL (fail2ban and account lockouts count
# them).
_REOPEN_BACKOFF: dict[str, tuple[float, float]] = {}
REOPEN_BACKOFF_MAX = 1800.0  # s, 30 min between attempts at most


def check_ssh_masters(now: float | None = None) -> None:
    """The master watch (run by the live monitor every
    progress.SSH_WATCH_INTERVAL s): a dead master is reopened silently
    where a key login works, otherwise its systems show "login needed"
    right away instead of after the next failed poll. After a failed
    reopen the next one waits twice as long (SSH_WATCH_INTERVAL up to
    REOPEN_BACKOFF_MAX); the liveness check itself (local, no login)
    still runs every time, so a login from the panel is seen at once."""
    masters = ssh_master.MASTERS
    template = masters.template
    if template is None or ssh_master.external_calls_disabled():
        return
    now = time.monotonic() if now is None else now
    for host in sorted(set(masters.hosts.values())):
        systems = masters.systems_for(host)
        alive = ssh_master.master_alive(host, template)
        if not alive:
            next_try, delay = _REOPEN_BACKOFF.get(host, (0.0, 0.0))
            if now >= next_try:
                alive = ssh_master.open_master(host, template, interactive=False)
                if not alive:
                    delay = min(
                        max(2 * delay, progress.SSH_WATCH_INTERVAL),
                        REOPEN_BACKOFF_MAX,
                    )
                    _REOPEN_BACKOFF[host] = (now + delay, delay)
        if alive:
            _REOPEN_BACKOFF.pop(host, None)
            for system in systems:
                if system in progress.TRACKER.auth_lost:
                    _note_ssh_auth_restored(system)
                else:
                    progress.TRACKER.set_ssh_ok(system)
            continue
        for system in systems:
            _note_ssh_auth_lost(system)


def _remote_statuses(sys_name: str) -> dict[str, str]:
    """{expyre job id: remote_status} for the system's ongoing jobs, as the
    sync just recorded them in expyre's DB (for the live status panel)."""
    from expyre import config as expyre_config

    if expyre_config.db is None:
        return {}
    try:
        return {
            job["id"]: job["remote_status"]
            for job in expyre_config.db.jobs(
                system=re.escape(sys_name), status="ongoing"
            )
        }
    except Exception as exc:  # status display must never break polling
        logger.debug("Could not read remote statuses for %s: %s", sys_name, exc)
        return {}


def _ensure_expyre_db_thread_safe() -> None:
    """Make expyre's module-level JobsDB connection safe for concurrent threads.

    ExPyRe routes job.start()/job.get_results() through a single module-level
    sqlite3 connection (expyre.config.db) opened with the default
    check_same_thread=True. Every read/write funnels through JobsDB._execute,
    a single choke point (a self-contained ``with self.db: ...`` transaction
    per call). Reopening the connection with check_same_thread=False and
    serializing just that call behind one lock makes concurrent access safe
    without giving up real wall-clock concurrency of the blocking waits
    between checks. Idempotent; a no-op if expyre hasn't been configured yet.

    `_execute` returns a live sqlite3.Cursor, not fetched rows -- and every
    caller in jobsdb.py only ever consumes it as an iterable afterward
    (`list(self._execute(...))` in add/remove/update, `for row in
    self._execute(...)` in jobs()), never touching cursor-specific methods.
    The first version of this lock released `_expyre_db_lock` the instant
    `self.db.execute(cmd)` returned the cursor -- *before* the caller
    actually iterated it. Because check_same_thread=False only disables
    sqlite3's same-thread assertion, not genuine thread-safety of
    concurrent cursor use on one shared connection, a second thread's own
    `execute()` call on that same connection could land in the gap between
    "cursor returned" and "cursor iterated", corrupting the first thread's
    still-pending read and making it silently yield zero rows. That is
    exactly what surfaced in production, from a single process with many
    concurrent job-monitoring threads, as a bare
    `list(config.db.jobs(id=...))[0]` -> IndexError deep in expyre's
    get_results() (func.py) -- with no relation to cross-process
    contention. `_locked_execute` below fully materializes the cursor into
    a list *before* releasing the lock, so by the time any other thread can
    touch the shared connection again, this thread's rows are already
    safely in a plain Python list with no further dependency on shared
    connection state.
    """
    global _expyre_db_patched
    if _expyre_db_patched:
        return
    from expyre import config as expyre_config

    db = expyre_config.db
    if db is None:
        return

    import sqlite3

    db.db = sqlite3.connect(db.db_filename, check_same_thread=False)
    orig_execute = db._execute

    def _locked_execute(cmd, *args, **kwargs):
        with _expyre_db_lock:
            return list(orig_execute(cmd, *args, **kwargs))

    db._execute = _locked_execute
    _expyre_db_patched = True


_TRANSPORT_RETRY_LIMIT = 5
_TIMEOUT_RETRY_LIMIT = 1
_TRANSPORT_RETRY_BACKOFF_SECONDS = 5.0
# Between polls while ssh can't log in (no attempts used; see
# _note_ssh_auth_lost).
_SSH_AUTH_WAIT_SECONDS = 60.0


def _get_results_with_resume(
    job: ExPyRe, timeout: float, check_interval: float, job_display_index: int
) -> tuple[Any, str, str]:
    """Call job.get_results(), resuming on the SAME job (never resubmitting)
    when the failure is transport-only rather than a genuine remote failure.

    expyre's get_results() is a poll loop that is safe to re-enter: reading
    its source (expyre/func.py) shows that a transport-level exception --
    e.g. the RuntimeError subprocess_run raises after exhausting its own
    internal retries when rsync hits "No space left on device", observed in
    production -- is raised from inside sync_remote_results_status() *before*
    job.status is ever updated for that poll iteration, leaving it at
    whatever it was already (created/submitted/started). By contrast, both
    of expyre's own terminal-failure paths (ExPyReJobDiedError, and a
    re-raised pickled remote exception) set job.status to 'died'/'failed'
    *before* raising. That status -- not the exception type -- is what
    reliably distinguishes "the remote Slurm job is still alive and this was
    just a local/network hiccup" from "expyre has already concluded this job
    is genuinely done for" (see _ONGOING_JOB_STATUSES).

    Previously, ANY exception from get_results() -- including this class of
    transient, self-resolving failure -- permanently abandoned the job after
    a single attempt (see git history / CHANGELOG for the incident this
    caused: a committee member's training job was abandoned 6 epochs into a
    200-epoch run over one rsync hiccup, with nothing to salvage yet, never
    retried, and its committee slot silently missing for the rest of that AL
    loop). Resuming on the same job costs nothing but the wait -- unlike a
    resubmit, no compute is duplicated and no in-progress remote work is
    lost.

    A distinct, tighter bound applies to ExPyReTimeoutError (the local wait
    timed out; the remote job's own status is simply unknown, could still be
    queued/running) vs. any other transport exception (bounded, exponential
    backoff) -- both only while job.status stays in _RESUMABLE_JOB_STATUSES.
    Once status leaves that set (job.status == 'failed' or 'died'), the
    exception is re-raised immediately on the first occurrence, matching
    the pre-retry behavior exactly for genuinely terminal failures.

    Timeout and non-timeout exceptions are tracked with separate attempt
    counters, not one shared counter: an interleaved sequence (e.g. a
    transport RuntimeError, then later an ExPyReTimeoutError) must not let
    an already-elevated shared count cause the *other* exception type to
    exhaust its own, independent budget prematurely.

    Time in the queue doesn't count: a timeout while the job has never
    started (status still 'submitted') resumes without using an attempt,
    so a long queue (a per-user running-job cap with many jobs submitted)
    can't fail jobs that never ran. A job held forever then waits forever;
    `alomancy status` shows it queued and `alomancy cancel` stops it.
    """
    transport_attempts = 0
    timeout_attempts = 0
    queued_since = time.time()
    while True:
        try:
            # job.get_results() is untyped third-party code (returns Any);
            # cast() documents the actual contract without runtime cost.
            return cast(
                "tuple[Any, str, str]",
                # quiet: expyre otherwise writes a status letter per poll
                # per thread to stderr; progress.py shows the status instead.
                job.get_results(
                    timeout=timeout, check_interval=check_interval, quiet=True
                ),
            )
        except Exception as exc:
            status = getattr(job, "status", None)
            if status not in _RESUMABLE_JOB_STATUSES:
                raise
            if is_ssh_auth_failure(exc):
                # Not the job's fault and not transient on its own: waits,
                # without using an attempt, until someone logs in again.
                _note_ssh_auth_lost(getattr(job, "system_name", "?"))
                time.sleep(_SSH_AUTH_WAIT_SECONDS)
                continue
            if isinstance(exc, ExPyReTimeoutError) and status == "submitted":
                logger.info(
                    "Job %d still queued after %.1f h; waiting on (queue time "
                    "doesn't count toward the job's time limit).",
                    job_display_index + 1,
                    (time.time() - queued_since) / 3600,
                    extra={"event": "job_still_queued", "data": _item_data(job)},
                )
                continue
            if isinstance(exc, ExPyReTimeoutError):
                timeout_attempts += 1
                attempt, retry_limit = timeout_attempts, _TIMEOUT_RETRY_LIMIT
            else:
                transport_attempts += 1
                attempt, retry_limit = transport_attempts, _TRANSPORT_RETRY_LIMIT
            if attempt > retry_limit:
                raise
            backoff = _TRANSPORT_RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                "Job %d: %s while polling for results (attempt %d/%d); job "
                "status is '%s' (not failed/died), resuming polling on the "
                "same job in %.0fs rather than abandoning it.",
                job_display_index + 1,
                exc,
                attempt,
                retry_limit,
                status,
                backoff,
                extra={"event": "job_resumed", "data": _item_data(job)},
            )
            time.sleep(backoff)


def _item_data(job: Any) -> dict[str, Any]:
    """Event data naming the job's item (the fit, MD run or structure it
    computes), so the loop report can tell when a failed job's retry of the
    same item succeeded (analysis/report/current_events.py). A job that
    computes several items at once (a DFT bundle, batched torch-sim MD) also
    names each of them under "items"."""
    data: dict[str, Any] = {"item": getattr(job, "_alomancy_item", None)}
    items = getattr(job, "_alomancy_items", None)
    if items:
        data["items"] = list(items)
    return data


class RemoteJobExecutor:
    """
    General-purpose remote job submission utility.

    Handles submitting arbitrary functions to remote compute resources
    using the ExPyRe framework.
    """

    def __init__(self, remote_info: RemoteInfo):
        self.remote_info = remote_info
        self.jobs = []
        # index -> failure_signature of the job's exception, for callers
        # deciding whether a retry can help (submit_n's *failures*).
        self.failures: dict[int, str] = {}
        # The live-status batch (progress.TRACKER) of the jobs being run;
        # -1 (no batch) until run_all_jobs_bounded registers one.
        self._batch_id = -1

    def submit_job(
        self,
        function: Callable,
        function_kwargs: dict[str, Any],
        input_files: list[Union[str, Path]] | None = None,
        output_files: list[Union[str, Path]] | None = None,
        job_name: str | None | None = None,
        item: str | None = None,
        resources: Any = None,
        items: list[str] | None = None,
        **expyre_kwargs,
    ) -> ExPyRe:
        """*resources*: this job's own expyre Resources; None uses the
        executor's remote_info.resources. *items*: the per-structure or
        per-run items a job computing several at once stands for (see
        _item_data)."""
        if input_files is None:
            input_files = []
        if output_files is None:
            output_files = []
        if job_name is None:
            job_name = self.remote_info.job_name
        input_files = [str(f) for f in (input_files or [])]
        output_files = [str(f) for f in (output_files or [])]

        final_input_files = input_files or self.remote_info.input_files
        final_output_files = output_files or getattr(
            self.remote_info, "output_files", []
        )

        job = ExPyRe(
            name=job_name or self.remote_info.job_name,
            pre_run_commands=self.remote_info.pre_cmds,
            post_run_commands=getattr(self.remote_info, "post_cmds", []),
            env_vars=getattr(self.remote_info, "env_vars", {}),
            input_files=final_input_files,
            output_files=final_output_files,
            function=function,
            # The same bytes on a first run and on a restart, so ExPyRe's
            # id hash matches and it reconnects to jobs still queued
            # (remote_submission/canonical.py).
            kwargs=canonical_args(function_kwargs),
            **expyre_kwargs,
        )

        # What the job computes ("fit_0", "md_run_3", ...); a retry of the
        # same thing carries the same item. See _item_data.
        job._alomancy_item = item
        job._alomancy_items = list(items) if items else None
        job._alomancy_resources = resources
        job._alomancy_loop = progress.loop_from_paths(final_output_files)
        # ExPyRe keeps the name only in its DB and inside job.id.
        job._alomancy_name = job_name or self.remote_info.job_name
        reconnect.note_job(job)
        self.jobs.append(job)
        return job

    def submit_multiple_jobs(
        self,
        function: Callable,
        job_configs: list[dict[str, Any]],
        common_input_files: list[Union[str, Path]] | None = None,
        common_output_pattern: str | None | None = None,
        job_name_pattern: str | None | None = None,
    ) -> list[ExPyRe]:
        if common_input_files is None:
            common_input_files = []
        if job_name_pattern is None:
            job_name_pattern = self.remote_info.job_name

        jobs = []
        common_input_files = common_input_files or []

        for i, config in enumerate(job_configs):
            job_input_files = list(common_input_files)
            if "input_files" in config:
                job_input_files.extend(config["input_files"])

            job_output_files = config.get("output_files", [])
            if common_output_pattern:
                job_output_files.append(common_output_pattern.format(job_id=i))
            logger.debug("Job %d output files: %s", i, job_output_files)

            job_name = config.get("job_name")
            if not job_name and job_name_pattern:
                job_name = job_name_pattern.format(job_id=i)

            job_function = config.get("function", function)

            job = self.submit_job(
                function=job_function,
                function_kwargs=config["function_kwargs"],
                input_files=job_input_files,
                output_files=job_output_files,
                job_name=job_name,
                item=config.get("item"),
                resources=config.get("resources"),
                items=config.get("items"),
            )
            jobs.append(job)

        # Jobs of the previous run this batch submitted again instead of
        # reconnecting to (remote_submission/reconnect.py): warned, not
        # cancelled.
        reconnect.warn_unmatched(jobs)
        return jobs

    def _run_single_job(self, index: int, job: ExPyRe) -> tuple[int, Any]:
        """Start one job and block until it resolves. Runs inside a worker
        thread of run_all_jobs_bounded's pool -- never lets an exception
        propagate, so one job's failure frees its slot without blocking or
        cancelling siblings.

        job.start() is serialized across threads via the per-host lock from
        _get_ssh_call_lock (see its docstring); job.get_results()'s own
        ssh-invoking calls are serialized the same way via the
        sync_remote_results_status() monkeypatch, applied once by
        _ensure_expyre_sync_serialized() in run_all_jobs_bounded(). The lock
        is only held for the moment of each subprocess call, not for
        get_results()'s check_interval sleeps in between, so each job's own
        polling cadence -- and hence real completion order -- stays
        independent: a fast job's result still becomes available immediately
        rather than waiting behind an earlier-submitted, still-running one.

        Lock acquisition is bounded by remote_info.lock_timeout (see
        _acquire_ssh_call_lock_or_raise) rather than waiting forever, so one
        job stuck on an unattended interactive-auth prompt can't silently
        freeze every other job on the same host indefinitely. The same
        timeout is stashed on the job instance for sync_remote_results_status
        to reuse later, since that call only has `self` to work with, not
        this RemoteJobExecutor.

        get_results() itself goes through _get_results_with_resume, which
        resumes polling on this same job (not a fresh submission) when a
        failure turns out to be transport-only rather than a genuine remote
        failure -- see that function's docstring.

        If _get_results_with_resume ultimately raises ExPyReJobDiedError --
        expyre itself has concluded, after giving the job one extra chance,
        that it is genuinely gone (no _succeeded/_error file and remote
        status is no longer queued/held/running) -- and
        remote_info.resubmit_killed_jobs is True (default False), this
        submits ONE fresh replacement via job.start(force_rerun=True) and
        waits on that instead. Off by default: a killed job (OOM-killed,
        walltime exceeded, node failure) often needs different resources or
        settings to succeed on retry, not just a second identical attempt --
        this is a deliberate opt-in, unlike the transport-failure resume
        above which is always safe."""
        job_name = getattr(job, "name", f"job_{index}")
        lock_timeout = getattr(self.remote_info, "lock_timeout", None)
        resubmit_killed_jobs = getattr(self.remote_info, "resubmit_killed_jobs", False)

        def _start_and_wait(force_rerun: bool) -> tuple[Any, str, str]:
            while True:
                try:
                    with _ssh_call_lock(
                        self.remote_info.sys_name,
                        lock_timeout,
                        f"job.start() for job {index + 1} ({job_name})",
                    ):
                        start_wall_time = time.time()
                        job.start(
                            resources=getattr(job, "_alomancy_resources", None)
                            or self.remote_info.resources,
                            system_name=self.remote_info.sys_name,
                            header_extra=getattr(self.remote_info, "header_extra", []),
                            exact_fit=getattr(self.remote_info, "exact_fit", True),
                            partial_node=getattr(
                                self.remote_info, "partial_node", False
                            ),
                            force_rerun=force_rerun,
                        )
                        job._alomancy_lock_timeout = lock_timeout
                    break
                except Exception as exc:
                    # A lost ssh login is not the job's fault: wait for a new
                    # login (outside the ssh lock) and start again. expyre
                    # sets "submitted" only after sbatch returned, so the job
                    # is still "created" and start() can simply be repeated.
                    if not is_ssh_auth_failure(exc):
                        raise
                    _note_ssh_auth_lost(self.remote_info.sys_name)
                    time.sleep(_SSH_AUTH_WAIT_SECONDS)
            logger.debug("Job %d submitted to queue: %s", index + 1, job_name)
            progress.TRACKER.submitted(
                self._batch_id,
                index,
                getattr(job, "remote_id", None),
                getattr(job, "id", None),
            )

            result, stdout, stderr = _get_results_with_resume(
                job,
                self.remote_info.timeout,
                getattr(self.remote_info, "check_interval", 10),
                index,
            )
            try:
                started_file = job.stage_dir / "_expyre_job_started"
                if started_file.exists():
                    queue_s = max(0.0, started_file.stat().st_mtime - start_wall_time)
                    logger.info("Job %d queue_time=%.1f s.", index + 1, queue_s)
            except Exception as _qe:
                logger.debug(
                    "Could not compute queue time for job %d: %s", index + 1, _qe
                )
            return result, stdout, stderr

        try:
            try:
                result, stdout, stderr = _start_and_wait(force_rerun=False)
            except ExPyReJobDiedError:
                # A job ExPyRe reattached to on a restart (job.recreated) may
                # have died while nothing was watching it (killed at its
                # time limit, a node failure, cancelled while queued). A
                # restart used to submit it fresh, because its id never
                # matched; reconnecting must not be worse than that, so it
                # gets one fresh attempt whatever resubmit_killed_jobs says.
                reattached = bool(getattr(job, "recreated", False))
                if not (resubmit_killed_jobs or reattached):
                    raise
                logger.warning(
                    "Job %d died (no _succeeded/_error file; remote job is "
                    "gone). %s -- submitting one fresh replacement instead of "
                    "giving up.",
                    index + 1,
                    "It was reattached to from the previous run"
                    if reattached
                    else "resubmit_killed_jobs is enabled",
                    extra={"event": "job_resubmitted", "data": _item_data(job)},
                )
                # Salvage whatever the dead attempt already produced BEFORE
                # resubmitting: force_rerun=True only wipes the *remote*
                # stage dir (expyre's start() calls
                # self.clean(wipe=True, remote_only=True)) and reuses this
                # same local stage_dir for the replacement job, so anything
                # not salvaged now risks being overwritten as the new
                # attempt's own output syncs in over it.
                self._salvage_partial_output(index, job)
                result, stdout, stderr = _start_and_wait(force_rerun=True)

            logger.info(
                "Job %d completed successfully.",
                index + 1,
                extra={"event": "job_succeeded", "data": _item_data(job)},
            )
            # A job "succeeding" only means the remote function returned
            # without raising -- it can still have logged warnings (e.g. a
            # near-total silent prediction-failure rate, previously
            # invisible because this stdout/stderr was captured into
            # _stdout/_stderr and immediately discarded) to its own
            # stdout/stderr. Log it at DEBUG, matching the failure path
            # below, so results/alomancy.log (which always captures DEBUG
            # regardless of console verbosity) has it for postmortem.
            if stdout:
                logger.debug("Job %d stdout:\n%s", index + 1, stdout)
            if stderr:
                logger.debug("Job %d stderr:\n%s", index + 1, stderr)
            progress.TRACKER.finished(self._batch_id, index, ok=True)
            return index, result
        except Exception as exc:
            logger.warning(
                "Job %d failed: %s",
                index + 1,
                exc,
                extra={
                    "event": "job_died"
                    if isinstance(exc, ExPyReJobDiedError)
                    else "job_failed",
                    "data": _item_data(job),
                },
            )
            logger.debug("Job %d failure traceback:", index + 1, exc_info=exc)
            self.failures[index] = failure_signature(exc)
            progress.TRACKER.finished(self._batch_id, index, ok=False)
            self._salvage_partial_output(index, job)
            return index, None

    @staticmethod
    def _salvage_partial_output(index: int, job: ExPyRe) -> None:
        """Best-effort recovery of a died/failed job's on-disk output.

        ExPyRe's own output_files stage-out (the "if self.status ==
        'succeeded'" block in expyre's get_results()) only runs for jobs
        that finish cleanly. A job that dies -- e.g. ExPyReJobDiedError, a
        hard crash (segfault, missing GPU driver, OOM-kill) with no
        _succeeded/_error sentinel ever written -- never reaches that code,
        so its output is discarded even when the data genuinely exists:
        get_remotes() (called by sync_remote_results_status() on every
        get_results() polling iteration while remote status isn't yet
        'done', including the final iteration where it transitions to
        'done') rsyncs the job's *entire* remote stage directory back into
        its local stage_dir regardless of eventual success -- unconditional,
        not filtered by output_files. Whatever a crashing remote process
        managed to write before dying (e.g. run_md's MD trajectory, flushed
        to disk on every snapshot) is therefore usually already sitting in
        job.stage_dir; this just performs the same local-to-cwd copy
        ExPyRe's own succeeded path would have done (ExPyRe._copy, reusing
        the same output_files list ExPyRe itself already recorded in
        job.stage_dir/_expyre_output_files at job construction time), for
        whichever output files actually exist.

        This matters most for structure_generation: a hard crash mid-MD-run
        (e.g. a numerically unstable structure from a gap in the
        committee's PES -- exactly the kind of structure active learning
        most needs) would otherwise silently drop that run's entire
        trajectory, discarding the most informative candidate along with
        it. Never raises: a failed salvage attempt (nothing was written
        yet, or the glob doesn't match) is logged at DEBUG and ignored, so
        it can never mask or replace the original job failure above.
        """
        marker = job.stage_dir / "_expyre_output_files"
        if not marker.exists():
            return
        output_files = [
            line.strip() for line in marker.read_text().splitlines() if line.strip()
        ]
        for out_file in output_files:
            try:
                ExPyRe._copy(job.stage_dir, Path.cwd(), out_file)
                logger.info(
                    "Job %d died/failed but salvaged partial output: %s",
                    index + 1,
                    out_file,
                )
            except Exception as copy_exc:
                logger.debug(
                    "Job %d: nothing to salvage for output %s (%s).",
                    index + 1,
                    out_file,
                    copy_exc,
                )

    def run_all_jobs_bounded(self) -> list[Any]:
        """Start and wait for all submitted jobs, keeping at most
        remote_info.max_num_of_concurrent_jobs started at once. The instant one
        finishes (success or failure), the next pending job is started to
        fill its slot -- ThreadPoolExecutor provides this rolling-window
        scheduling for free. Returned results stay index-aligned with the
        job_configs passed to submit_multiple_jobs, regardless of the order
        jobs actually complete in. Every individual ssh-invoking call (job
        start, and each job's own status/result sync while being monitored)
        is serialized per HPC host regardless of max_num_of_concurrent_jobs -- see
        _get_ssh_call_lock -- but the surrounding wait/poll cadence keeps
        real concurrency."""
        if not self.jobs:
            return []

        _ensure_expyre_db_thread_safe()
        _ensure_expyre_sync_serialized()

        max_num_of_concurrent_jobs = getattr(
            self.remote_info, "max_num_of_concurrent_jobs", 20
        )
        if not max_num_of_concurrent_jobs or max_num_of_concurrent_jobs < 1:
            logger.warning(
                "max_num_of_concurrent_jobs=%s is invalid; falling back to 1 "
                "(serial submission).",
                max_num_of_concurrent_jobs,
            )
            max_num_of_concurrent_jobs = 1
        max_workers = min(max_num_of_concurrent_jobs, len(self.jobs))
        logger.info(
            "Running %d remote job(s), at most %d at once.",
            len(self.jobs),
            max_workers,
            extra={"event": "jobs_started", "data": {"n": len(self.jobs)}},
        )

        results: list[Any] = [None] * len(self.jobs)
        self._batch_id = progress.TRACKER.register(
            getattr(self.remote_info, "job_name", None) or "remote jobs",
            [
                (
                    getattr(job, "_alomancy_item", None) or getattr(job, "name", ""),
                    self.remote_info.sys_name,
                )
                for job in self.jobs
            ],
            loop=next(
                (
                    loop
                    for job in self.jobs
                    if (loop := getattr(job, "_alomancy_loop", None)) is not None
                ),
                None,
            ),
            check_interval=getattr(self.remote_info, "check_interval", 10),
        )
        try:
            with (
                progress.ProgressMonitor(),
                ThreadPoolExecutor(
                    max_workers=max_workers,
                    # Workers log as their submitter: a background job's
                    # events carry its own loop and phase.
                    initializer=logging_config.inherit_thread_tags,
                    initargs=(logging_config.thread_tags(),),
                ) as pool,
            ):
                futures = {
                    pool.submit(self._run_single_job, i, job): i
                    for i, job in enumerate(self.jobs)
                }
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        index, result = future.result()
                        results[index] = result
                    except Exception as exc:
                        logger.error(
                            "Job %d worker raised unexpectedly: %s", index + 1, exc
                        )
        finally:
            progress.TRACKER.unregister(self._batch_id)

        return results

    def cleanup_jobs(self) -> None:
        """Mark every job processed, and wipe the local (and remote) stage
        directory for jobs that succeeded.

        ExPyRe's own mark_processed() is pure DB bookkeeping -- it never
        touches the stage directory, which for a succeeded job already has
        its useful output safely copied out to cwd (ExPyRe's own
        "if self.status == 'succeeded'" copy-out block inside get_results(),
        which runs before this method is ever reached). Left unwiped, every
        job's full stage directory -- for mlip_committee jobs, this includes
        every checkpoint file rsynced during training -- accumulates on
        local disk forever. Observed in production: 297 leftover
        run_mlip_committee_* stage directories, 249GB, going back to a run's
        very first loop, repeatedly triggering "No space left on device"
        during later jobs' mid-training syncs -- which in turn caused at
        least one job's get_results() to fail outright and its local
        prediction-eval output to end up corrupted/stale rather than the
        successful run's actual data.

        Failed/died jobs are deliberately left alone: _salvage_partial_output
        (called from _run_single_job's except block) may already have
        recovered what it could, but the stage directory itself can still be
        useful for manual postmortem, so only a job that actually finished
        (status == 'succeeded') gets wiped here.

        job.clean(wipe=True) shells out over ssh to also delete the remote
        stage directory, so each call is serialized through the same
        per-host lock every other ssh-invoking call in this module uses
        (_get_ssh_call_lock) -- this runs in the main thread after
        run_all_jobs_bounded() returns, so there's no cross-thread race to
        guard against, just avoiding an unbounded flurry of concurrent ssh
        sessions to one host.

        mark_processed() is skipped for jobs still in an "ongoing" status
        (created/submitted/started -- matching expyre's own JobsDB.status_group
        definition) rather than called unconditionally: this is the case
        where _run_single_job exhausted its resume-on-transport-failure
        retries (see _get_results_with_resume) and gave up while the remote
        Slurm job may still genuinely be running. expyre's own
        can_produce_results status group (jobsdb.py) -- consulted by
        try_restart_from_prev when a later ExPyRe(...) call with the same
        name/args is constructed -- excludes 'processed', so marking one of
        these processed here would make it permanently unreattachable on a
        restart even though the underlying Slurm job might finish
        successfully on its own a few minutes later. 'failed'/'died' jobs
        (definitively terminal) are still marked processed as before.
        """
        for job in self.jobs:
            status = getattr(job, "status", None)
            if status == "succeeded":
                job_name = getattr(job, "name", str(job))
                try:
                    with _ssh_call_lock(
                        self.remote_info.sys_name,
                        getattr(self.remote_info, "lock_timeout", None),
                        f"cleanup of job {job_name}",
                    ):
                        job.clean(wipe=True)
                except Exception as exc:
                    logger.debug(
                        "Failed to wipe stage directory for job %s: %s",
                        job_name,
                        exc,
                    )
            if status in _ONGOING_JOB_STATUSES:
                logger.debug(
                    "Job %s still has ongoing status %r after giving up on it; "
                    "leaving unprocessed so a future run can reattach to it.",
                    getattr(job, "name", str(job)),
                    status,
                )
                continue
            job.mark_processed()

    def run_and_wait(
        self,
        function: Callable,
        job_configs: list[dict[str, Any]],
        **kwargs,
    ) -> list[Any]:
        logger.debug("run_and_wait working directory: %s", os.getcwd())
        self.submit_multiple_jobs(function, job_configs, **kwargs)
        results = self.run_all_jobs_bounded()
        self.cleanup_jobs()
        return results


def failure_signature(exc: BaseException) -> str:
    """The exception's type and message with paths replaced, so the same
    error in different jobs (each with its own stage directory) compares
    equal: e.g. ``UnknownFileTypeError: Empty file: <path>``."""
    message = re.sub(r"\S*/\S+", "<path>", str(exc))
    return f"{type(exc).__name__}: {message}"


def submit_n(
    function: Callable,
    job_configs: list[dict[str, Any]],
    remote_info: RemoteInfo,
    failures: dict[int, str] | None = None,
    **kwargs: Any,
) -> list[Any]:
    """Generic N-times remote submission primitive: submit `function` once
    per entry in `job_configs`, wait for every result, and clean up.

    This is the one shared mechanism the modular AL architecture's
    submission shapes are built from (see the registry/skeleton design):
    the skeleton calls it directly to drive a trainer's N-times committee
    loop (one job_configs entry per fit); a generator/evaluator module's
    own local orchestrator entry point calls it internally to fan out
    however many jobs it needs (one per selected MD seed, one per DFT
    structure) -- the caller decides the shape, this function only handles
    "submit these, wait, return index-aligned results, clean up".

    Each entry of `job_configs` is the same shape `submit_multiple_jobs`/
    `run_and_wait` already accept: a dict with `function_kwargs` (required)
    and optionally `input_files`, `output_files`, `job_name`, `function`
    (a per-job override of `function`, e.g. for mixed GO/SP batches).

    Returns a list aligned to `job_configs` by index; a job whose worker
    raised, or that could not be resumed to completion, contributes `None`
    at its index rather than raising -- callers are expected to count
    failures themselves and decide whether enough of the batch succeeded
    to proceed (see the plan's partial-aware, failure-counted restart
    design), not to treat a `None` as fatal on its own.

    A thin wrapper around `RemoteJobExecutor.run_and_wait` -- it exists as
    its own function so module entry points (trainer, generator, evaluator)
    can depend on one stable, generic submission primitive without each
    needing to know about `RemoteJobExecutor`/`RemoteInfo` construction
    directly.
    """
    executor = RemoteJobExecutor(remote_info)
    results = executor.run_and_wait(function, job_configs, **kwargs)
    if failures is not None:
        # index -> failure_signature for each job that raised.
        failures.update(executor.failures)
    return results
