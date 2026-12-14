"""Name the previous run's jobs a restart didn't reconnect to.

ExPyRe reconnects a restart to the jobs it still has queued or running when
the restart submits the same job (same function, arguments and input files:
remote_submission/canonical.py, and the DFT batch manifest in
high_accuracy_calc_interface). Anything that still changes a job between
runs makes ExPyRe submit it again, next to the old one, which keeps its
place in the queue and its share of the allocation until someone cancels
it. That used to go unnoticed for days (good_c, yun_an, Nov 2026).

``record_previous_jobs`` (pre_run_checks) takes the jobs still ongoing in
the run's ExPyRe database before this process submits anything. After each
batch is created, ``warn_unmatched`` warns (event ``orphaned_jobs``) about
those of the same job name the batch submitted again instead of
reconnecting to. Nothing is cancelled: that stays the user's call
(``scancel``, or ``alomancy cancel`` for the whole run).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)

#: id -> ExPyRe DB record of each job ongoing when this process started;
#: None until record_previous_jobs ran (tests, or no run yet).
_previous: dict[str, dict[str, Any]] | None = None
_reconnected: set[str] = set()
_warned: set[str] = set()


def record_previous_jobs(db: Any = None) -> list[dict[str, Any]]:
    """Snapshot the run's ExPyRe jobs still created/submitted/started, i.e.
    left by an earlier process. Logs how many; returns them."""
    global _previous
    from alomancy.cli.cancel import ongoing_jobs

    if db is None:
        from expyre import config as expyre_config

        db = expyre_config.db
    records = ongoing_jobs(db)
    _previous = {r["id"]: r for r in records}
    _reconnected.clear()
    _warned.clear()
    if records:
        logger.info(
            "%d job(s) from the previous run are still queued or running; "
            "they'll be reconnected to if this run submits the same work.",
            len(records),
        )
    return records


def note_job(job: Any) -> None:
    """Called for every job created: remember the ones ExPyRe reattached."""
    if getattr(job, "recreated", False):
        _reconnected.add(job.id)


def warn_unmatched(jobs: Iterable[Any]) -> list[dict[str, Any]]:
    """For each job name this batch created a *new* job under, warn about
    that name's previous-run jobs that weren't reconnected to. Returns the
    records warned about."""
    if not _previous:
        return []
    new_names = {
        getattr(job, "_alomancy_name", None)
        for job in jobs
        if not getattr(job, "recreated", False)
    }
    orphans = [
        record
        for job_id, record in _previous.items()
        if record.get("name") in new_names
        and job_id not in _reconnected
        and job_id not in _warned
    ]
    by_name: dict[str, list[dict[str, Any]]] = {}
    for record in orphans:
        by_name.setdefault(record["name"], []).append(record)
        _warned.add(record["id"])
    for name, records in by_name.items():
        remote_ids = [str(r.get("remote_id")) for r in records if r.get("remote_id")]
        logger.warning(
            "%d job(s) named %r from the previous run are still queued or "
            "running, and this run submitted %r jobs again instead of "
            "reconnecting to them (their inputs differ). They are left alone: "
            "cancel them yourself if they're not needed (scheduler ids: %s).",
            len(records),
            name,
            name,
            ", ".join(remote_ids) or "none recorded",
            extra={
                "event": "orphaned_jobs",
                "data": {"name": name, "n": len(records), "remote_ids": remote_ids},
            },
        )
    return orphans
