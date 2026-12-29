import functools
import json
import logging
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from sage_lib.partition.Partition import Partition
from sage_lib.single_run.SingleRun import SingleRun

from alomancy.mlip.evaluation import stress_pair_gpa
from alomancy.utils.clean_structures import drop_unwritable_info
from alomancy.utils.import_structures import filter_by_elements

_DEFAULT_DEDUP_CONFIG_TYPES = ["IsolatedAtom", "init_MP"]

logger = logging.getLogger(__name__)


def _guarded_write(method):
    """Wrap a GlobalDatabase write so it never lands in a replaced DB.

    Checks before the write that the files on disk are still the ones this
    instance has open, recovering them (_recover_from_open_handles) if not.
    If the write raises and the DB turns out to have been replaced, recovers
    and retries once, provided the failed call added no structures.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if self.read_only:
            raise RuntimeError(
                f"{method.__name__}: the database at {self.db_path} was "
                "opened read-only."
            )
        self.ensure_on_disk()
        n_before = self.partition.N
        try:
            return method(self, *args, **kwargs)
        except Exception:
            if not self.db_replaced():
                raise
            self._recover_from_open_handles()
            if n_before != self.partition.N:
                raise
            return method(self, *args, **kwargs)

    return wrapper


def is_in_training_set(metadata: dict) -> bool:
    """Whether a container with this metadata is part of the training set:
    train split, not flagged a duplicate or by the quality filter, and not
    rejected by dataset curation. GlobalDatabase.get_train_atoms and
    redundancy removal share this rule."""
    return (
        metadata.get("split") == "train"
        and metadata.get("is_training_eligible", True)
        and not metadata.get("is_duplicate", False)
        and not metadata.get("is_quality_filtered", False)
    )


# Container metadata key of the structure's pbc (sage_lib doesn't keep it).
_PBC_KEY = "_pbc"


def atoms_from_container(container: Any, *, labels: bool = True) -> Atoms:
    """Reconstruct an ASE Atoms object from a sage_lib SingleRun container.

    With *labels* (an ALomancy DB), the stored energy, forces and stress are
    the DFT labels (REF_*) and the metadata becomes atoms.info. Without
    (another program's storage, e.g. EZGA's, whose energies come from a
    model), only the geometry is rebuilt: no REF_* keys, no calculator, no
    metadata; the caller copies what it needs from container metadata."""
    apm = container.AtomPositionManager
    meta = dict(apm.metadata)
    # Stored since pbc was kept; older entries fall back to sage_lib's
    # guess from the cell.
    pbc = meta.pop(_PBC_KEY, None)
    atoms = Atoms(
        symbols=list(apm.atomLabelsList),
        positions=apm.atomPositions,
        cell=apm.latticeVectors,
        pbc=[bool(p) for p in (pbc if pbc is not None else apm.pbc)],
    )
    if not labels:
        return atoms
    stress = meta.pop("_REF_stresses", None)
    # Cached descriptors (store_descriptors) are DB-internal: a 128-float
    # array in atoms.info would be written into every train xyz file.
    for key in [k for k in meta if k.startswith("char_vec")]:
        del meta[key]
    energy = apm.energy
    forces = apm.forces
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
    atoms.info.update(meta)
    atoms.info["REF_energy"] = energy
    if forces is not None:
        atoms.arrays["REF_forces"] = forces
    if stress is not None:
        atoms.info["REF_stresses"] = np.array(stress)
    # e.g. quality_filter_reasons=[]: kept in the DB, but would corrupt
    # the next key of any xyz file written from these atoms.
    drop_unwritable_info(atoms)
    return atoms


_SQLITE_SIDECARS = ("-wal", "-shm")


class StaleWalError(RuntimeError):
    """A sage_lib storage copied back from a remote job has a -wal file
    that does not belong to its db_index.sqlite (see read_storage)."""


class DatabaseInUseError(ValueError):
    """A read-only open found the database held by another process (most
    likely its run is still going): HDF5 refuses to lock the file."""


def _raise_if_held(exc: OSError, message: str) -> NoReturn:
    """Turn the HDF5 lock error a read-only open of a held sage_lib storage
    raises into DatabaseInUseError(*message*); re-raise anything else."""
    if "lock" not in str(exc).lower():
        raise exc
    raise DatabaseInUseError(message) from exc


def _sqlite_journal_byte(sqlite_path: Path) -> int:
    """Byte 18 of the SQLite header (file format write version): 1 for a
    rollback-journal database, 2 for one in WAL mode."""
    with open(sqlite_path, "rb") as f:
        header = f.read(100)
    if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
        raise ValueError(f"{sqlite_path} is not an SQLite database.")
    return header[18]


def finalize_sqlite(db_dir: str | Path, timeout: float = 30.0) -> None:
    """Make the sage_lib storage in *db_dir* one self-contained file: merge
    its WAL into db_index.sqlite and switch it out of WAL mode, which makes
    SQLite delete the -wal and -shm files. Run by a remote job on its own
    output once nothing else has the database open.

    ExPyRe's polling rsyncs a running job's files back without --delete,
    so a -wal copied mid-run stays in the local copy after the job removed
    its own; SQLite replays any -wal it finds, and an old one replayed over
    the finished database corrupts it or silently drops rows. A database
    finalized here has a rollback-mode header, which tells read_storage
    that any -wal next to it is such a leftover.

    Raises RuntimeError if the database can't leave WAL mode (another
    connection still holds it)."""
    import sqlite3

    sqlite_path = Path(db_dir) / "db_index.sqlite"
    con = sqlite3.connect(sqlite_path, timeout=timeout)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        mode = con.execute("PRAGMA journal_mode=DELETE;").fetchone()[0]
    except sqlite3.OperationalError as exc:
        raise RuntimeError(
            f"Could not take {sqlite_path} out of WAL mode ({exc}): another "
            "connection still has it open."
        ) from exc
    finally:
        con.close()
    if str(mode).lower() != "delete":
        raise RuntimeError(
            f"Could not take {sqlite_path} out of WAL mode (journal_mode is "
            f"{mode!r}): another connection still has it open."
        )


def drop_stale_sqlite_sidecars(path: str | Path) -> list[Path]:
    """Delete the -wal/-shm files next to the db_index.sqlite in *path* if
    the database is in rollback mode (finalize_sqlite): SQLite would
    otherwise replay a -wal that cannot belong to it. A database still in
    WAL mode is left alone. Returns the files removed."""
    sqlite_path = Path(path) / "db_index.sqlite"
    if _sqlite_journal_byte(sqlite_path) != 1:
        return []
    removed = []
    for suffix in _SQLITE_SIDECARS:
        sidecar = sqlite_path.with_name(sqlite_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()
            removed.append(sidecar)
    return removed


def _wal_last_commit_pages(wal_path: Path) -> int | None:
    """The database size, in pages, recorded by the last commit frame of
    *wal_path* that belongs to its current header (salt match); None if it
    has none."""
    import struct

    data = wal_path.read_bytes()
    if len(data) < 32:
        return None
    page_size = struct.unpack(">I", data[8:12])[0]
    salts = data[16:24]
    frame_size = 24 + page_size
    last = None
    for offset in range(32, len(data) - frame_size + 1, frame_size):
        if data[offset + 8 : offset + 16] != salts:
            break
        db_pages = struct.unpack(">I", data[offset + 4 : offset + 8])[0]
        if db_pages:
            last = db_pages
    return last


def _check_wal(sqlite_path: Path) -> None:
    """Refuse a WAL-mode database whose -wal is provably not its own: one
    whose last commit describes a smaller database than the file on disk
    (an earlier snapshot of the same database), or one that makes the
    database fail SQLite's integrity check. A clean result doesn't prove a
    -wal current; it only rules out these two signs."""
    import sqlite3

    wal_path = sqlite_path.with_name(sqlite_path.name + "-wal")
    hint = (
        f"{wal_path} looks like a leftover from a mid-run copy of a remote "
        f"job (ExPyRe syncs without --delete). {sqlite_path.name} without it "
        "may be intact: move the -wal and -shm aside to read it."
    )
    with open(sqlite_path, "rb") as f:
        header = f.read(100)
    page_size = int.from_bytes(header[16:18], "big")
    page_size = 65536 if page_size == 1 else page_size
    file_pages = sqlite_path.stat().st_size // page_size
    wal_pages = _wal_last_commit_pages(wal_path)
    if wal_pages is not None and wal_pages < file_pages:
        raise StaleWalError(
            f"Its last commit has {wal_pages} pages, the database file "
            f"{file_pages}. {hint}"
        )
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        result = con.execute("PRAGMA integrity_check;").fetchone()[0]
    except sqlite3.DatabaseError as exc:
        raise StaleWalError(f"{exc}. {hint}") from exc
    finally:
        con.close()
    if result != "ok":
        raise StaleWalError(f"Integrity check: {result}. {hint}")


def read_storage(path: str | Path) -> list:
    """Every container of the sage_lib hybrid storage directly in *path*
    (db_index.sqlite + db_objects.h5, the layout EZGA writes), opened
    read-only. GlobalDatabase keeps its own storage one level down
    (hybrid_local/) and opens it read-write.

    The one change it makes on disk: a database a remote job finalized
    (finalize_sqlite) can't have a -wal of its own, so any -wal/-shm next
    to it is a leftover from a mid-run copy and is deleted first. A
    database still in WAL mode with a -wal is checked (_check_wal) and a
    stale one raises StaleWalError instead of being read."""
    path = Path(path)
    sqlite_path = path / "db_index.sqlite"
    if not sqlite_path.exists():
        raise FileNotFoundError(f"No sage_lib storage at {path}.")
    removed = drop_stale_sqlite_sidecars(path)
    if removed:
        logger.warning(
            "Removed %s: left over from a mid-run copy of a remote job, and "
            "SQLite would have replayed it over the finished database.",
            ", ".join(p.name for p in removed),
            extra={
                "event": "stale_sqlite_sidecars_removed",
                "data": {"path": str(path), "files": [p.name for p in removed]},
            },
        )
    elif sqlite_path.with_name(sqlite_path.name + "-wal").exists():
        _check_wal(sqlite_path)
    partition = Partition(storage="hybrid", local_root=str(path), access="ro")
    return list(partition.list_containers())


# atoms.info key the DFT orchestrator stamps on every result: the digest
# of the structure as it was sent to DFT
# (high_accuracy_calc_interface.DFT_INPUT_DIGEST_KEY).
_DFT_INPUT_DIGEST_KEY = "dft_input_digest"


def _digest_key(info: dict) -> tuple[str, bool] | None:
    """The identity of one DFT result: its input digest, and whether it is
    a geometry optimisation's starting frame (which shares the final
    result's digest). None for structures not labelled by ALomancy."""
    digest = info.get(_DFT_INPUT_DIGEST_KEY)
    if not digest:
        return None
    return str(digest), bool(info.get("geometry_initial", False))


class GlobalDatabase:
    """
    Persistent store for all DFT-evaluated structures across the AL workflow.

    Wraps sage_lib's Partition (hybrid storage: HDF5 + SQLite) and adds
    domain-specific helpers for counting by config_type, per-element-combo
    deduplication, and round-tripping ASE Atoms objects (including REF_forces).

    Only post-DFT structures (with REF_energy / REF_forces) should be added.
    The DB is the authoritative source for what has been evaluated; individual
    modules still work with xyz files and are unaware of the DB.
    """

    def __init__(
        self, db_path: str = "results/global_database", read_only: bool = False
    ) -> None:
        """Open (read-write, creating it if missing) the database at
        *db_path*. With *read_only*, open an existing database without
        changing anything on disk, for readers of another process's run
        (replot, report): a read-write open of a database a run holds makes
        sage_lib move that run's files aside. A held database then raises
        DatabaseInUseError, a missing one FileNotFoundError, and every write
        raises RuntimeError."""
        self.db_path = Path(db_path)
        self.read_only = read_only
        if read_only:
            if not (self.db_path / "hybrid_local" / "db_index.sqlite").exists():
                raise FileNotFoundError(f"No ALomancy database at {db_path}.")
        else:
            self.db_path.mkdir(parents=True, exist_ok=True)
        self._open()

    def _open(self) -> None:
        if self.read_only:
            try:
                self.partition = Partition(
                    path=str(self.db_path), storage="hybrid", access="ro"
                )
            except OSError as exc:
                _raise_if_held(
                    exc,
                    f"The database at {self.db_path} is open in another process "
                    "(most likely its run is still going). Wait for the run to "
                    "stop, or copy the database (cp -a) and read the copy.",
                )
        else:
            self.partition = Partition(path=str(self.db_path), storage="hybrid")
        self._open_inodes = {path: _inode(path) for path in self._store_paths()}

    # ------------------------------------------------------------------
    # Replaced-DB detection and recovery
    #
    # When another process opens this DB read-write while we hold it,
    # sage_lib's HybridStorage takes HDF5's lock error for corruption: it
    # renames our live files to *.corrupted_<ts> and creates empty ones.
    # Our handles still point at the renamed (possibly since deleted)
    # files, so every later write succeeds but is invisible on disk and is
    # lost when the process exits. Touches sage_lib internals (_store,
    # _h5, _conn, h5_path, sqlite_path), kept to these methods.
    # ------------------------------------------------------------------

    def _store_paths(self) -> list[str]:
        store = getattr(self.partition, "_store", None)
        return [
            path
            for path in (
                getattr(store, "sqlite_path", None),
                getattr(store, "h5_path", None),
            )
            if path
        ]

    def db_replaced(self) -> bool:
        """Whether the DB files on disk are no longer the ones this
        instance has open (renamed, deleted or replaced by another
        process)."""
        return any(
            opened is not None and _inode(path) != opened
            for path, opened in self._open_inodes.items()
        )

    def ensure_on_disk(self) -> None:
        """Recover the DB files from this instance's open handles if they
        were replaced on disk; a no-op otherwise."""
        if self.db_replaced():
            self._recover_from_open_handles()

    def _recover_from_open_handles(self) -> None:
        """Put the data this instance has open back at the DB's paths.

        Commits and checkpoints SQLite so its main file holds everything,
        moves whatever now sits at the paths aside to *.replaced_<ts>
        (never deleted: it may be another process's data), copies the open
        files back through their descriptors (found via /proc/self/fd or
        /dev/fd), and reopens. Raises RuntimeError when the open files can't
        be reached, rather than keep writing where nothing will be saved.
        """
        store = self.partition._store
        n_before = self.partition.N
        store._h5.flush()
        store._conn.commit()
        store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        fds = _fds_by_inode(set(self._open_inodes.values()) - {None})
        missing = [path for path, ino in self._open_inodes.items() if ino not in fds]
        if missing:
            raise RuntimeError(
                f"The database at {self.db_path} was replaced on disk while this "
                f"run had it open, and the open files can't be reached to "
                f"recover it ({', '.join(missing)}). Before this process exits, "
                f"copy its open database files (ls -l /proc/{os.getpid()}/fd/ "
                f"on Linux, lsof -p {os.getpid()} elsewhere, shows which) back into "
                f"{Path(missing[0]).parent}."
            )

        stamp = int(time.time())
        moved = []
        for path in self._open_inodes:
            # SQLite pairs a database with "<name>-wal"/"<name>-shm", so the
            # moved-aside copy keeps that pairing (as sage_lib's own
            # *.corrupted_<ts> backups do) and opens with its WAL rows.
            for suffix in ("", "-wal", "-shm"):
                sidecar = f"{path}{suffix}"
                if os.path.exists(sidecar):
                    target = f"{path}.replaced_{stamp}{suffix}"
                    os.replace(sidecar, target)
                    moved.append(target)
        for path, ino in self._open_inodes.items():
            _copy_fd(fds[ino], path)

        self.partition.close()
        self._open()
        if n_before != self.partition.N:
            raise RuntimeError(
                f"Recovered database at {self.db_path} holds {self.partition.N} "
                f"structures, expected {n_before}."
            )
        logger.error(
            "The database at %s was replaced on disk while this run had it open "
            "(another process opened it read-write). Restored its %d structures "
            "from the open files; the files found in its place were moved to %s.",
            self.db_path,
            n_before,
            moved or "nowhere (none were left)",
            extra={
                "event": "database_recovered",
                "data": {"n": n_before, "moved_aside": moved},
            },
        )

    @_guarded_write
    def clear(self) -> None:
        """Remove every structure, leaving this instance otherwise reusable.

        Constructing a fresh GlobalDatabase (sage_lib's Partition(storage=
        "hybrid") bootstrapping real HDF5+SQLite files on disk) costs
        roughly 1-3s even for an empty DB -- confirmed by direct
        benchmarking. clear() reuses the already-constructed instance and
        costs ~0.002s instead, via sage_lib's public get_ids()/
        remove_container() API (no private attributes touched). Primarily
        exists so tests that need a pristine DB between cases don't have to
        pay the full construction cost per test -- see tests/conftest.py's
        shared-instance fixtures. add_structures's global_db_id numbering
        is derived fresh from self.partition.N at add-time, so it correctly
        restarts from 0 after clear() exactly as it would for a brand-new
        instance -- no stale-counter risk.
        """
        ids = self.partition.get_ids()
        if ids:
            self.partition.remove_container(ids)
        self._imported_sources_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Imported sources (general.start_from)
    # ------------------------------------------------------------------

    @property
    def _imported_sources_path(self) -> Path:
        return self.db_path / "imported_sources.json"

    @property
    def imported_sources(self) -> dict[str, dict]:
        """{marker: {"n_added", "imported"}} for every start_from source
        already imported, from imported_sources.json next to the DB. A
        source whose structures were all excluded (other elements, or all
        duplicates) has no structure carrying its marker, so without this
        record it would be re-read on every start."""
        path = self._imported_sources_path
        if not path.exists():
            return {}
        return dict(json.loads(path.read_text()))

    def is_imported(self, marker: str, metadata_key: str) -> bool:
        """Whether the source *marker* was imported before: recorded in
        imported_sources.json, or (databases written before that file
        existed) carried by any stored structure as *metadata_key*."""
        if marker in self.imported_sources:
            return True
        return any(
            c.AtomPositionManager.metadata.get(metadata_key) == marker
            for c in self.partition.list_containers()
        )

    def record_import(self, marker: str, n_added: int) -> None:
        """Record *marker* as imported, even when it added nothing."""
        sources = self.imported_sources
        sources[marker] = {
            "n_added": int(n_added),
            "imported": datetime.now().isoformat(timespec="seconds"),
        }
        path = self._imported_sources_path
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(sources, indent=2, sort_keys=True))
        os.replace(tmp, path)

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    @_guarded_write
    def add_structures(
        self,
        atoms_list: list[Atoms],
        skip_duplicates: bool = True,
        config_types_to_dedup: list[str] | None = None,
        split: str | None = None,
    ) -> int:
        """
        Add post-DFT structures to the database.

        Deduplication strategy:

        - For config_types in config_types_to_dedup (default: IsolatedAtom,
          init_MP): exact dedup by (config_type, formula) — prevents adding
          the same element's isolated atom twice if two external datasets
          provide it.
        - Every structure carrying a dft_input_digest (all DFT results):
          skipped when a structure with the same digest, and the same
          place in its geometry optimisation (final result or starting
          frame), is already stored. A restart that reloads cached DFT
          results (e.g. the initialisation phase, re-entered while one of
          its needs can never be met) used to add them all again.
        - All other structures: always added; use
          compute_initialization_needs() for count-based checking before
          generating new structures.

        REF_forces (Nx3 array) are serialised into atoms.info before adding
        because sage_lib only persists atoms.info, not atoms.arrays.

        split: optional "train" or "test" tag stored in container metadata.
            Used by get_train_atoms() / get_test_atoms() for restart and
            by remove_redundancy_from_partition for filtered deduplication.

        Returns the number of structures actually added.
        """
        if config_types_to_dedup is None:
            config_types_to_dedup = _DEFAULT_DEDUP_CONFIG_TYPES

        existing = self._get_config_type_formula_set() if skip_duplicates else set()
        digests = self._get_digest_set() if skip_duplicates else set()
        added = 0
        sr_list = []
        for atoms in atoms_list:
            config_type = atoms.info.get("config_type", "")
            formula = atoms.get_chemical_formula()

            key = (config_type, formula)

            if (
                skip_duplicates
                and config_type in config_types_to_dedup
                and key in existing
            ):
                continue
            digest_key = _digest_key(atoms.info)
            if skip_duplicates and digest_key is not None and digest_key in digests:
                continue
            storage_ready_apm = self._prepare_for_storage(atoms)

            if storage_ready_apm is not None:
                if split is not None:
                    storage_ready_apm.atoms.metadata["split"] = split
                sr_list.append(storage_ready_apm)
                existing.add(key)
                if digest_key is not None:
                    digests.add(digest_key)
                added += 1

        start_id = self.partition.N
        for i, sr in enumerate(sr_list):
            sr.atoms.metadata["global_db_id"] = start_id + i

        self.partition.add(sr_list)
        return added

    def import_from_database(
        self, source_path: str | Path, *, elements: list[str] | None = None
    ) -> int:
        """Copy every structure of a former ALomancy GlobalDatabase into this
        one, keeping its config_type, split and duplicate flags.

        The source is only read, never written. Quality-filter flags are
        recomputed by this run's own train/test filters. Its ``global_db_id`` becomes
        ``source_global_db_id`` (this DB assigns its own ids), per-loop model
        predictions are dropped (they describe the old run's models), and
        every copy is tagged ``source_database`` so importing the same DB
        again is a no-op. With *elements*, structures containing any other
        element are not imported. Returns the number of structures added.
        """
        source = Path(source_path).resolve()
        if not source.is_dir():
            raise FileNotFoundError(f"No ALomancy database at {source}.")
        if source == self.db_path.resolve():
            raise ValueError(
                f"{source} is this run's own database; start_from.database must "
                "point at a different (former) run's database."
            )
        marker = str(source)
        if self.is_imported(marker, "source_database"):
            logger.info("Database %s already imported; skipping.", source)
            return 0

        # Read-only: opening read-write while the source's own run holds it
        # makes sage_lib take HDF5's lock error for corruption and rename
        # that run's live DB aside (see "Replaced-DB detection" above).
        try:
            containers = read_storage(source / "hybrid_local")
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"No ALomancy database at {source}.") from exc
        except OSError as exc:
            _raise_if_held(
                exc,
                f"start_from.database {source} is open in another process "
                "(most likely its run is still going). Stop that run, or copy "
                "the database (cp -a) and point start_from.database at the copy.",
            )
        if not containers:
            raise ValueError(
                f"start_from.database {source} holds no structures; nothing to "
                "import. Check the path, and for *.corrupted_* files in "
                f"{source / 'hybrid_local'}."
            )
        atoms_list = [atoms_from_container(c) for c in containers]
        if elements is not None:
            atoms_list = filter_by_elements(atoms_list, elements, source=marker)
        for atoms in atoms_list:
            old_id = atoms.info.pop("global_db_id", None)
            if old_id is not None:
                atoms.info["source_global_db_id"] = old_id
            atoms.info["source_database"] = marker
            for key in [k for k in atoms.info if k.startswith(("model_", "mace_"))]:
                del atoms.info[key]
        added = self.add_structures(atoms_list, skip_duplicates=True)
        self.record_import(marker, added)
        logger.info(
            "Imported %d of %d structure(s) from database %s.",
            added,
            len(atoms_list),
            source,
        )
        return added

    # ------------------------------------------------------------------
    # Querying / counting
    # ------------------------------------------------------------------

    def count_by_config_type(self) -> dict[str, int]:
        """Return {config_type: count} for all structures in the DB."""
        return {
            ct: sum(counts.values())
            for ct, counts in self.count_all_by_config_type_and_formula().items()
        }

    def count_by_config_type_and_formula(self, config_type: str) -> dict[str, int]:
        """
        Return {formula: count} for all structures with the given config_type.
        Used by compute_initialization_needs for per-element-combo checking.
        """
        counts: Counter[str] = Counter()
        for c in self.partition.list_containers():
            apm = c.AtomPositionManager
            if apm.metadata.get("config_type") == config_type:
                counts[apm.formula] += 1
        return dict(counts)

    def count_all_by_config_type_and_formula(
        self,
    ) -> dict[str, dict[str, int]]:
        """
        Single-pass scan returning {config_type: {formula: count}} for all structures.

        Use this in preference to multiple count_by_config_type_and_formula calls
        when several config_types need to be queried at once.
        """
        result: dict[str, Counter] = {}
        for c in self.partition.list_containers():
            apm = c.AtomPositionManager
            ct = apm.metadata.get("config_type", "")
            if ct not in result:
                result[ct] = Counter()
            result[ct][apm.formula] += 1
        return {ct: dict(counts) for ct, counts in result.items()}

    def get_structures_by_config_type(self, config_types: list[str]) -> list[Atoms]:
        """Return all structures whose config_type is in config_types."""
        return [
            self._atoms_from_container(c)
            for c in self.partition.list_containers()
            if c.AtomPositionManager.metadata.get("config_type") in config_types
        ]

    def get_all_as_atoms(self) -> list[Atoms]:
        """Return all structures in the DB as ASE Atoms objects."""
        return [self._atoms_from_container(c) for c in self.partition.list_containers()]

    def get_train_atoms(
        self,
        exclude_duplicates: bool = True,
        exclude_quality_filtered: bool = True,
        exclude_ineligible: bool = True,
    ) -> list[Atoms]:
        """Return all train-split structures, optionally excluding flagged
        containers. ``is_quality_filtered`` is set by utils/split_filter.py
        (general.train_filter). The legacy ``is_high_force`` flag written by
        older versions is ignored."""
        ignored = {
            "is_training_eligible": not exclude_ineligible,
            "is_duplicate": not exclude_duplicates,
            "is_quality_filtered": not exclude_quality_filtered,
        }
        return [
            self._atoms_from_container(c)
            for c in self.partition.list_containers()
            if is_in_training_set(
                {
                    k: v
                    for k, v in c.AtomPositionManager.metadata.items()
                    if not ignored.get(k, False)
                }
            )
        ]

    def get_test_atoms(
        self, exclude_ineligible: bool = True, exclude_quality_filtered: bool = True
    ) -> list[Atoms]:
        """Return all test-split structures, excluding those flagged by
        general.test_filter (utils/split_filter.py) unless asked not to."""
        return [
            self._atoms_from_container(c)
            for c in self.partition.list_containers()
            if c.AtomPositionManager.metadata.get("split") == "test"
            and (
                not exclude_ineligible
                or c.AtomPositionManager.metadata.get("is_training_eligible", True)
            )
            and not (
                exclude_quality_filtered
                and c.AtomPositionManager.metadata.get("is_quality_filtered", False)
            )
        ]

    def get_split_partition(self, split: str) -> Partition:
        """Export an in-memory Partition containing only structures with the given split tag.

        Used by remove_redundancy_from_partition to work on sage_lib objects
        rather than plain Atoms lists.
        """
        indices = [
            i
            for i, c in enumerate(self.partition.list_containers())
            if c.AtomPositionManager.metadata.get("split") == split
        ]
        return self.partition.export_subset(
            indices, new_path=None, new_storage="memory", batch_size=500, verbose=False
        )

    # ------------------------------------------------------------------
    # In-place metadata update helpers
    # ------------------------------------------------------------------

    @_guarded_write
    def store_model_predictions(
        self,
        loop_idx: int,
        fit_idx: int,
        predictions: dict[int, dict],
    ) -> None:
        """Write per-structure trainer predictions for one committee member.

        predictions: {global_db_id: {"energy": float, "forces": list[list[float]]}}
        Writes keys ``model_energy_loop_{loop_idx}_fit_{fit_idx}`` and
        ``model_forces_loop_{loop_idx}_fit_{fit_idx}`` (and ``model_stress_...``,
        Voigt 6 in eV/Å^3, when the prediction has "stress") into each
        container's metadata. Named generically (not mace_*) since the trainer backend
        is no longer assumed to be MACE -- see the module registry.
        """
        id_meta_map = {
            gid: {
                f"model_energy_loop_{loop_idx}_fit_{fit_idx}": p["energy"],
                f"model_forces_loop_{loop_idx}_fit_{fit_idx}": p["forces"],
                **(
                    {f"model_stress_loop_{loop_idx}_fit_{fit_idx}": p["stress"]}
                    if p.get("stress") is not None
                    else {}
                ),
            }
            for gid, p in predictions.items()
        }
        self.partition.set_metadata_bulk(id_meta_map, use_indices=True)

    def get_isolated_atom_energies(self) -> dict[str, float]:
        """Return {element_symbol: REF_energy} from stored IsolatedAtom structures.

        Used to compute formation energies for parity plots (the same per-element
        E0 is subtracted from both DFT and model energy for a given structure).
        Returns an empty dict if no IsolatedAtom structures are stored — callers
        must treat that as "cannot compute formation energy" and fall back.
        """
        e0: dict[str, float] = {}
        for atoms in self.get_structures_by_config_type(["IsolatedAtom"]):
            if "REF_energy" not in atoms.info:
                continue
            # Single-atom Atoms -> get_chemical_formula() is the bare element symbol.
            e0[atoms.get_chemical_formula()] = atoms.info["REF_energy"]
        return e0

    def get_model_predictions(
        self,
        loop_idx: int,
        fit_idx: int,
        e0: dict[str, float] | None = None,
    ) -> dict[str, tuple] | None:
        """Retrieve stored trainer predictions for parity plotting, split by train/test.

        Returns {"train": (e_dft, e_pred, f_dft, f_pred, s_dft, s_pred),
        "test": (...)} where each element is a numpy array (f values flat
        eV/Å; s values flat Voigt components in GPa, empty when no structure
        has both a DFT and a model stress). Energy values are
        per-atom eV/atom; if `e0` (element -> isolated-atom energy) is given,
        each structure's per-element E0 sum is subtracted before dividing by
        atom count, yielding formation energy per atom instead of raw energy
        per atom. If any structure contains an element missing from `e0`, the
        whole call falls back to raw per-atom energy (logging one warning)
        rather than mixing formation- and raw-energy points in one figure.
        Returns None if no predictions are stored for this loop/fit.
        """
        energy_key = f"model_energy_loop_{loop_idx}_fit_{fit_idx}"
        forces_key = f"model_forces_loop_{loop_idx}_fit_{fit_idx}"
        stress_key = f"model_stress_loop_{loop_idx}_fit_{fit_idx}"

        buckets: dict[str, dict] = {
            split: {
                k: [] for k in ("e_dft", "e_pred", "f_dft", "f_pred", "s_dft", "s_pred")
            }
            for split in ("train", "test")
        }
        points: dict[str, list[dict]] = {"train": [], "test": []}
        found = False
        energy_only = 0

        for c in self.partition.list_containers():
            apm = c.AtomPositionManager
            if energy_key not in apm.metadata:
                continue
            if forces_key not in apm.metadata:
                # An energy with no forces was not written by
                # store_model_predictions (which writes both): it was
                # inherited from the structure an MD run started from,
                # before clean_structures dropped such keys, and describes
                # that seed's geometry, not this one's.
                energy_only += 1
                continue
            found = True
            split = apm.metadata.get("split", "train")
            bucket_key = split if split in points else "train"
            symbols = apm.atomLabelsList
            point = {
                "n": len(symbols),
                "symbols": symbols,
                "e_dft_total": apm.energy,
                "e_pred_total": apm.metadata[energy_key],
                "f_dft": apm.forces.flatten().tolist()
                if apm.forces is not None
                else [],
                "f_pred": (
                    np.array(apm.metadata[forces_key]).flatten().tolist()
                    if apm.forces is not None
                    else []
                ),
                "stress": stress_pair_gpa(
                    apm.metadata.get("_REF_stresses"), apm.metadata.get(stress_key)
                ),
            }
            points[bucket_key].append(point)

        if energy_only:
            logger.info(
                "Parity data for loop %d fit %d: skipped %d structure(s) "
                "whose %s has no matching forces (inherited from an MD seed, "
                "not predicted on this geometry).",
                loop_idx,
                fit_idx,
                energy_only,
                energy_key,
            )
        if not found:
            return None

        use_e0 = e0 is not None
        e0_map: dict[str, float] = e0 if e0 is not None else {}
        if use_e0:
            missing = {
                s
                for pts in points.values()
                for p in pts
                for s in p["symbols"]
                if s not in e0_map
            }
            if missing:
                logger.warning(
                    "E0 dict missing energies for elements %s (loop %d fit %d) — "
                    "parity data falling back to raw per-atom energy instead of "
                    "formation energy.",
                    sorted(missing),
                    loop_idx,
                    fit_idx,
                )
                use_e0 = False

        for split, pts in points.items():
            bucket = buckets[split]
            for p in pts:
                shift = sum(e0_map[s] for s in p["symbols"]) if use_e0 else 0.0
                bucket["e_dft"].append((p["e_dft_total"] - shift) / p["n"])
                bucket["e_pred"].append((p["e_pred_total"] - shift) / p["n"])
                bucket["f_dft"].extend(p["f_dft"])
                bucket["f_pred"].extend(p["f_pred"])
                if p["stress"] is not None:
                    bucket["s_dft"].extend(p["stress"][0])
                    bucket["s_pred"].extend(p["stress"][1])

        return {
            split: (
                np.array(b["e_dft"]),
                np.array(b["e_pred"]),
                np.array(b["f_dft"]),
                np.array(b["f_pred"]),
                np.array(b["s_dft"]),
                np.array(b["s_pred"]),
            )
            for split, b in buckets.items()
            if b["e_dft"]
        }

    @_guarded_write
    def set_metadata_bulk(self, updates: dict[int, dict]) -> None:
        """Merge *updates* ({positional index: {key: value}}) into container
        metadata. Callers outside this class write metadata through this,
        so the write is guarded like every other."""
        self.partition.set_metadata_bulk(updates, use_indices=True)

    @_guarded_write
    def clear_duplicate_flags(self, config_types: list[str] | None = None) -> int:
        """Set is_duplicate=False on every flagged container (only those of
        *config_types*, if given). Never called by the workflow, whose
        redundancy passes rewrite the flags of the config_types they
        deduplicate: for other types or manual use. Returns the number
        cleared."""
        updates = {
            i: {"is_duplicate": False}
            for i, c in enumerate(self.partition.list_containers())
            if c.AtomPositionManager.metadata.get("is_duplicate", False)
            and (
                config_types is None
                or c.AtomPositionManager.metadata.get("config_type") in config_types
            )
        }
        if updates:
            self.partition.set_metadata_bulk(updates, use_indices=True)
        logger.info("Cleared %d duplicate flag(s).", len(updates))
        return len(updates)

    @_guarded_write
    def flag_as_duplicates(self, positional_indices: list[int]) -> None:
        """Set is_duplicate=True on containers at the given positional indices.

        Near-duplicates are never deleted from the archive; this flag causes
        get_train_atoms(exclude_duplicates=True) to omit them from XYZ outputs.
        """
        id_meta_map = {i: {"is_duplicate": True} for i in positional_indices}
        self.partition.set_metadata_bulk(id_meta_map, use_indices=True)

    @_guarded_write
    def store_descriptors(self, descriptors: dict[int, list[float]], key: str) -> None:
        """Cache structure descriptors (e.g. redundancy removal's char_vec)
        in container metadata, keyed by positional index, so they are
        computed once per structure rather than on every loop/restart.
        Never exposed via atoms.info (see _atoms_from_container)."""
        self.partition.set_metadata_bulk(
            {i: {key: vector} for i, vector in descriptors.items()}, use_indices=True
        )

    @_guarded_write
    def assign_global_db_ids(self) -> int:
        """Assign global_db_id to any container that does not already have one.

        Uses the container's 0-based positional index as the ID. Safe to call on
        a DB populated before this feature existed — already-tagged containers are
        skipped. Returns the number of containers newly tagged.
        """
        untagged = {
            i: {"global_db_id": i}
            for i, c in enumerate(self.partition.list_containers())
            if "global_db_id" not in c.AtomPositionManager.metadata
        }
        if untagged:
            self.partition.set_metadata_bulk(untagged, use_indices=True)
        logger.info("assign_global_db_ids: tagged %d container(s).", len(untagged))
        return len(untagged)

    def migrate_mace_prediction_keys(self) -> int:
        """One-time migration: copy every legacy mace_energy_loop_*/
        mace_forces_loop_* metadata key to its generalized
        model_energy_loop_*/model_forces_loop_* name (the trainer backend is
        no longer assumed to be MACE -- see the module registry;
        store_model_predictions/get_model_predictions above write/read only
        the new names).

        The old mace_* keys are deliberately left in place rather than
        deleted: set_metadata_bulk has no per-key delete, only a
        whole-container clear=True overwrite, which would risk silently
        wiping unrelated metadata (config_type, global_db_id, split, ...)
        for any container that happens to carry a legacy prediction key.
        Leaving them is harmless -- every reader now looks only for the
        model_* names, and the DB-seeding key-strippers
        (active_learning_workflow.ActiveLearningWorkflow.
        _import_xyz via utils.import_structures, utils.recover_dft_labels) strip both
        prefixes.

        Idempotent -- safe to call more than once. Already-migrated
        containers (whose model_* key already has the same value) are
        skipped. Returns the number of containers updated.
        """
        updates: dict[int, dict] = {}
        for i, c in enumerate(self.partition.list_containers()):
            meta = c.AtomPositionManager.metadata
            new_keys = {}
            for key, value in meta.items():
                if key.startswith("mace_energy_loop_"):
                    new_key = key.replace("mace_energy_loop_", "model_energy_loop_", 1)
                elif key.startswith("mace_forces_loop_"):
                    new_key = key.replace("mace_forces_loop_", "model_forces_loop_", 1)
                else:
                    continue
                if meta.get(new_key) != value:
                    new_keys[new_key] = value
            if new_keys:
                updates[i] = new_keys
        if updates:
            self.set_metadata_bulk(updates)
        logger.info(
            "migrate_mace_prediction_keys: updated %d container(s).", len(updates)
        )
        return len(updates)

    @_guarded_write
    def apply_train_test_split(
        self,
        test_fraction: float = 0.1,
        seed: int = 803,
        eligible_config_types: list[str] | None = None,
    ) -> tuple[int, int]:
        """Apply a random train/test split to all containers that lack a split tag.

        Intended for migrating a DB that was populated before split tagging was
        introduced. Already-tagged containers are left untouched.

        Args:
            test_fraction: Fraction of eligible structures to assign to test.
            seed: Random seed for reproducibility.
            eligible_config_types: If provided, only structures whose config_type
                is in this list are eligible for the test set; all other untagged
                structures are assigned to train unconditionally. If None, every
                untagged structure is eligible.

        Returns:
            (n_train, n_test) — counts of newly tagged containers.
        """
        import random

        eligible_set = (
            set(eligible_config_types) if eligible_config_types is not None else None
        )

        train_only: list[int] = []
        split_eligible: list[int] = []
        for i, c in enumerate(self.partition.list_containers()):
            if c.AtomPositionManager.metadata.get("split"):
                continue  # already tagged
            ct = c.AtomPositionManager.metadata.get("config_type", "")
            if eligible_set is not None and ct not in eligible_set:
                train_only.append(i)
            else:
                split_eligible.append(i)

        if not train_only and not split_eligible:
            logger.info(
                "apply_train_test_split: all containers already tagged, nothing to do."
            )
            return 0, 0

        meta_map: dict[int, dict] = {i: {"split": "train"} for i in train_only}

        if split_eligible:
            rng = random.Random(seed)
            rng.shuffle(split_eligible)
            n_test = max(1, round(len(split_eligible) * test_fraction))
            test_indices = split_eligible[:n_test]
            train_indices = split_eligible[n_test:]
            meta_map.update({i: {"split": "test"} for i in test_indices})
            meta_map.update({i: {"split": "train"} for i in train_indices})
        else:
            test_indices = []
            train_indices = []

        self.partition.set_metadata_bulk(meta_map, use_indices=True)

        n_train_total = len(train_only) + len(train_indices)
        n_test_total = len(test_indices)
        logger.info(
            "apply_train_test_split: tagged %d train, %d test (%.0f%% test fraction, %d config-type-restricted to train).",
            n_train_total,
            n_test_total,
            100 * test_fraction,
            len(train_only),
        )
        return n_train_total, n_test_total

    @_guarded_write
    def update_splits_post_hoc(
        self, train_atoms: list[Atoms], test_atoms: list[Atoms]
    ) -> int:
        """Match atoms to DB containers by positional hash and set their split tag.

        Called after initialize_training_set to tag structures that were added
        to the DB without a split tag during the DFT evaluation phase. Matching
        uses (config_type, formula, n_atoms, hash-of-rounded-positions) which
        is unique for initialization structures by design.

        Returns the number of containers whose split tag was updated.
        """

        def _key(a: Atoms) -> tuple:
            return (
                a.info.get("config_type", ""),
                a.get_chemical_formula(),
                len(a),
                hash(tuple(a.positions.round(3).flatten().tolist())),
            )

        train_keys = {_key(a) for a in train_atoms}
        test_keys = {_key(a) for a in test_atoms}

        split_meta_map: dict[int, dict] = {}
        for i, container in enumerate(self.partition.list_containers()):
            if container.atoms.metadata.get("split"):
                continue  # already tagged
            a = self._atoms_from_container(container)
            k = _key(a)
            if k in train_keys:
                split_meta_map[i] = {"split": "train"}
            elif k in test_keys:
                split_meta_map[i] = {"split": "test"}

        if split_meta_map:
            self.partition.set_metadata_bulk(split_meta_map, use_indices=True)
        updated = len(split_meta_map)
        logger.debug("update_splits_post_hoc: tagged %d containers.", updated)
        return updated

    @property
    def size(self) -> int:
        return self.partition.N

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def count_by_info(self, config_type: str, key: str) -> dict[tuple[str, str], int]:
        """{(chemical formula, str(metadata[key])): n} over the structures of
        *config_type*: counts that formula alone can't tell apart (fcc and
        bcc Pt are both "Pt"), e.g. key "crystal_structure" for
        init_crystal."""
        counts: dict[tuple[str, str], int] = {}
        for c in self.partition.list_containers():
            apm = c.AtomPositionManager
            meta = apm.metadata
            if meta.get("config_type") != config_type or key not in meta:
                continue
            formula = Atoms(list(apm.atomLabelsList)).get_chemical_formula()
            k = (formula, str(meta[key]))
            counts[k] = counts.get(k, 0) + 1
        return counts

    def _get_digest_set(self) -> set[tuple[str, bool]]:
        """_digest_key of every stored structure that has one."""
        keys = set()
        for c in self.partition.list_containers():
            key = _digest_key(c.AtomPositionManager.metadata)
            if key is not None:
                keys.add(key)
        return keys

    def _get_config_type_formula_set(self) -> set[tuple[str, str]]:
        """Return set of (config_type, formula) pairs already in the DB."""
        return {
            (ct, formula)
            for ct, formulas in self.count_all_by_config_type_and_formula().items()
            for formula in formulas
        }

    @staticmethod
    def _prepare_for_storage(atoms: Atoms) -> SingleRun | None:
        """
        Return a copy of atoms ready for sage_lib storage, or None to skip.

        Normalises REF_energy / REF_forces from either atoms.info/arrays or a
        calculator. REF_forces round-trip natively via
        AtomPositionManager.configure(total_force=...)/apm.forces -- no
        info-key workaround needed. REF_stresses has no native slot on
        AtomPositionManager (only total_force exists for force-like data), so
        it IS manually serialised into info["_REF_stresses"] (as a JSON-safe
        list) because sage_lib only persists atoms.info, not atoms.arrays or
        any other attribute. Returns None (and logs a warning) if no energy
        source can be found.
        """
        formula = atoms.get_chemical_formula()
        config_type = atoms.info.get("config_type", "unknown")
        energy = atoms.info.get("REF_energy")
        if energy is None:
            try:
                energy = atoms.get_potential_energy()
            except Exception:
                logger.warning(
                    "No REF_energy and no calculator energy for %s (config_type=%s) — skipping.",
                    formula,
                    config_type,
                )
                return None

        forces = atoms.arrays.get("REF_forces")
        if forces is None:
            try:
                forces = atoms.get_forces()
            except Exception:
                logger.warning(
                    "No REF_forces and no calculator forces for %s (config_type=%s) — storing energy only.",
                    formula,
                    config_type,
                )

        a = SingleRun()
        configure_kwargs: dict = {
            "atomPositions": atoms.positions,
            "atomLabels": atoms.symbols,
            "latticeVectors": atoms.cell,
            "E": energy,
        }
        if forces is not None:
            configure_kwargs["total_force"] = forces
        a.AtomPositionManager.configure(**configure_kwargs)
        metadata = {}
        for key, value in atoms.info.items():
            # ASE extxyz parses integer provenance (source_index, seed IDs) as NumPy scalars.
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (str, int, float, bool, list, dict)):
                metadata[key] = value
        a.atoms.metadata = metadata

        stress = atoms.info.get("REF_stresses")
        if stress is not None:
            a.atoms.metadata["_REF_stresses"] = np.asarray(stress).tolist()
        # sage_lib infers pbc from the cell (any cell: all True), which
        # made molecules, clusters and slabs periodic on the way back.
        a.atoms.metadata[_PBC_KEY] = [bool(p) for p in atoms.pbc]

        return a

    @staticmethod
    def _atoms_from_container(container) -> Atoms:
        """Reconstruct an ASE Atoms object from a sage_lib SingleRun container."""
        return atoms_from_container(container)


def _inode(path: str) -> tuple[int, int] | None:
    """(device, inode) of *path*, or None if it doesn't exist."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino


def _fds_by_inode(inodes: set[tuple[int, int]]) -> dict[tuple[int, int], int]:
    """This process's open file descriptors for *inodes*: listed from
    /proc/self/fd on Linux, /dev/fd elsewhere (macOS)."""
    found: dict[tuple[int, int], int] = {}
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        try:
            names = os.listdir(fd_dir)
        except OSError:
            continue
        break
    else:
        return found
    for name in names:
        try:
            # fstat, not stat of the link: /dev/fd entries aren't symlinks,
            # and the descriptor listdir itself used is closed by now.
            st = os.fstat(int(name))
        except (OSError, ValueError):
            continue
        key = (st.st_dev, st.st_ino)
        if key in inodes:
            found.setdefault(key, int(name))
    return found


def _copy_fd(fd: int, path: str) -> None:
    """Copy the whole file open as *fd* to *path*. pread reads from offset
    0 without moving the descriptor's own position, which the open
    database still uses."""
    chunk = 1 << 20
    offset = 0
    with open(path, "wb") as out:
        while data := os.pread(fd, chunk, offset):
            out.write(data)
            offset += len(data)
