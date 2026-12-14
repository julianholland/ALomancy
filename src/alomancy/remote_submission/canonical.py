"""Job arguments in one canonical form, so a restart reconnects.

ExPyRe names a job by a hash of its function, its pickled arguments and its
input files, and reattaches to a queued or finished job with the same name
(``try_restart_from_prev``). A restart rebuilds a phase's arguments from what
the first run saved to disk (``md_seeds.xyz``, the candidates, the selected
structures), and a structure read back from extxyz doesn't pickle like the
in-memory one the first run submitted: extxyz drops empty values, reformats
floats and reorders keys. So the restart's jobs got new names and were
submitted next to the ones still queued (good_c, 3 Nov 2026: 44 duplicate MD
jobs).

``canonical_args`` replaces every ``ase.Atoms`` in a job's arguments by its
extxyz round trip (after ``drop_unwritable_info``), whether it came from the
database or from a file. The round trip is idempotent, so the first run and
any restart submit the same bytes.

Only when the round trip is faithful (``_unfaithful`` finds nothing): extxyz reads string
values that look like numbers or booleans as such (``"T"`` -> True, ``"1e3"``
-> 1000.0, ``"0_5"`` -> 5), ``None`` as True, and keeps only FixAtoms and
FixCartesian constraints. A structure it would change is submitted as it is:
a restart then can't reconnect to its job (the unmatched-job warning names
it), but no worker ever gets altered input.
"""

from __future__ import annotations

import io
import logging
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read, write

from alomancy.utils.clean_structures import drop_unwritable_info

logger = logging.getLogger(__name__)

#: extxyz writes positions and per-atom arrays with 8 decimals.
_ARRAY_ATOL = 1e-7


def _round_trip(atoms: Atoms) -> Atoms:
    buffer = io.StringIO()
    write(buffer, atoms, format="extxyz")
    buffer.seek(0)
    out = read(buffer, format="extxyz")
    if not isinstance(out, Atoms):  # read(":") would give a list
        raise TypeError(f"extxyz round trip gave {type(out).__name__}")
    out.calc = None
    return out


def canonical_atoms(atoms: Atoms) -> Atoms:
    """*atoms* as an extxyz round trip gives it back (what a restart reads
    from a file the first run wrote), if that round trip is faithful;
    otherwise *atoms* itself. Empty ``info`` values (which extxyz can't
    keep) and the calculator (workers attach their own) are dropped either
    way."""
    copy = drop_unwritable_info(atoms.copy())
    out = _round_trip(copy)
    problem = _unfaithful(copy, out)
    if problem is not None:
        logger.debug(
            "Submitting %s as it is, not its extxyz round trip (%s); a restart "
            "can't reconnect to this job.",
            copy.get_chemical_formula(),
            problem,
        )
        return copy
    return out


def _unfaithful(original: Atoms, back: Atoms) -> str | None:
    """Why *back* (an extxyz round trip) isn't *original*, or None."""
    if len(original) != len(back) or not np.array_equal(original.numbers, back.numbers):
        return "atoms changed"
    if not np.array_equal(original.pbc, back.pbc) or not np.allclose(
        original.cell.array, back.cell.array, rtol=0, atol=_ARRAY_ATOL
    ):
        return "cell changed"
    for name, value in original.arrays.items():
        if name not in back.arrays or not _same(value, back.arrays[name]):
            return f"array {name!r} changed"
    if set(original.info) != set(back.info):
        return f"info keys changed ({sorted(set(original.info) ^ set(back.info))})"
    for key, value in original.info.items():
        if not _same(value, back.info[key]):
            return f"info {key!r} changed ({value!r} -> {back.info[key]!r})"
    if [_constraint_key(c) for c in original.constraints] != [
        _constraint_key(c) for c in back.constraints
    ]:
        return "constraints changed"
    return None


def _constraint_key(constraint: Any) -> tuple:
    return (type(constraint).__name__, repr(constraint.todict()))


def _kind(value: Any) -> str:
    """A value's kind as extxyz keeps it: str, bool, int, float, dict,
    none, or the dtype kind of an array (a list reads back as an array)."""
    if value is None:
        return "none"
    if isinstance(value, str | np.str_):
        return "str"
    if isinstance(value, bool | np.bool_):
        return "bool"
    if isinstance(value, int | np.integer):
        return "int"
    if isinstance(value, float | np.floating):
        return "float"
    if isinstance(value, dict):
        return "dict"
    try:
        array = np.asarray(value)
    except Exception:
        return type(value).__name__
    kind = {"b": "bool", "i": "int", "u": "int", "f": "float"}.get(array.dtype.kind)
    return f"array[{kind or array.dtype.kind}]"


def _same(a: Any, b: Any) -> bool:
    kind = _kind(a)
    if kind != _kind(b):
        return False
    if kind in ("none", "str", "bool", "int"):
        return bool(a == b)
    if kind == "float":
        return bool(np.isclose(a, b, rtol=1e-12, atol=0) or a == b)
    if kind == "dict":
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    array_a, array_b = np.asarray(a), np.asarray(b)
    if array_a.shape != array_b.shape:
        return False
    if array_a.dtype.kind in "biu":
        return bool(np.array_equal(array_a, array_b))
    if array_a.dtype.kind == "f":
        return bool(np.allclose(array_a, array_b, rtol=0, atol=_ARRAY_ATOL))
    return bool(np.array_equal(array_a, array_b))


def canonical_args(value: Any) -> Any:
    """*value* with every ``Atoms`` inside it (dicts, lists, tuples, and
    attributes of plain objects such as ``CalculatorSpec`` are left alone)
    replaced by ``canonical_atoms``. Containers are rebuilt, never changed
    in place: the caller's structures stay as they were."""
    if isinstance(value, Atoms):
        return canonical_atoms(value)
    if isinstance(value, dict):
        return {key: canonical_args(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonical_args(item) for item in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(canonical_args(item) for item in value)
    return value
