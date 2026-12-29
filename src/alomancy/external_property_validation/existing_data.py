"""Labelled frames already in the database that a QoI reference can reuse.

Stretch/compress frames (``config_type: init_stretch_compress``,
initialize/stretch_and_compress.py) are a target structure scaled
isotropically: points on its E(V) curve. An EOS reference fits the ones
inside its volume_range together with its own frames, or needs no DFT at all
when there are enough (reference_dft.pending_requests).

A stretch frame is linked to its parent by ``parent_dft_input_digest``, the
DFT input digest of the structure it was generated from (stamped at
generation since this change; the parent's DB entry carries the same
``dft_input_digest``). Frames from older runs carry no link and are matched
geometrically: same symbols in order, same cell shape up to scale, and
atoms at the same fractional positions within ``POSITION_TOLERANCE`` (Å,
minimum image; tolerates the parent's ionic relaxation). A frame matching
more than one parent is left out (warning
``external_property_validation_stretch_ambiguous``).

Surface slabs (``config_type: init_surface``, initialize/surfaces.py) are
cut from a relaxed bulk and carry its digest the same way: the
surface_energy reference reuses them (``surface_slabs_by_parent``).

Only frames labelled at the evaluator's level of theory are kept: energies
from another code or functional never enter a fit.
"""

import logging
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from alomancy.high_accuracy_evaluation.level_of_theory import stored_identity_id

if TYPE_CHECKING:
    from alomancy.database.global_database import GlobalDatabase

logger = logging.getLogger(__name__)

STRETCH_CONFIG_TYPE = "init_stretch_compress"
SURFACE_CONFIG_TYPE = "init_surface"
PARENT_DIGEST_KEY = "parent_dft_input_digest"
_DFT_INPUT_DIGEST_KEY = "dft_input_digest"
POSITION_TOLERANCE = 0.3  # Å
_SHAPE_TOLERANCE = 1e-4


def stretch_frames_by_parent(
    db: "GlobalDatabase", parents: list[Atoms], *, level_id: str
) -> dict[int, list[Atoms]]:
    """{parent global_db_id: [its labelled stretch/compress frames]} for
    *parents* (DB structures). Frames not labelled at *level_id*, without
    REF_energy, or flagged as GO starting frames are left out."""
    if not parents:
        return {}
    frames = [
        f
        for f in db.get_structures_by_config_type([STRETCH_CONFIG_TYPE])
        if "REF_energy" in f.info
        and not f.info.get("geometry_initial", False)
        and stored_identity_id(f.info) == level_id
    ]
    by_digest: dict[str, list[int]] = {}
    for parent in parents:
        digest = parent.info.get(_DFT_INPUT_DIGEST_KEY)
        if digest:
            by_digest.setdefault(str(digest), []).append(_gid(parent))

    out: dict[int, list[Atoms]] = {}
    ambiguous = 0
    for frame in frames:
        linked = frame.info.get(PARENT_DIGEST_KEY)
        if linked:
            matches = by_digest.get(str(linked), [])
        else:
            matches = [_gid(p) for p in parents if same_structure_scaled(p, frame)]
        if len(matches) > 1:
            ambiguous += 1
            continue
        if matches:
            out.setdefault(matches[0], []).append(frame)
    if ambiguous:
        logger.warning(
            "external property validation: %d stretch/compress frame(s) match "
            "more than one structure and are not reused.",
            ambiguous,
            extra={
                "event": "external_property_validation_stretch_ambiguous",
                "data": {"frames": ambiguous},
            },
        )
    return out


def surface_slabs_by_parent(
    db: "GlobalDatabase", parents: list[Atoms], *, level_id: str
) -> dict[int, list[Atoms]]:
    """{parent global_db_id: [the labelled init_surface slabs cut from it]}
    for *parents* (DB structures), linked by parent_dft_input_digest. Slabs
    not labelled at *level_id* or flagged as GO starting frames are left
    out."""
    by_digest: dict[str, int] = {}
    for parent in parents:
        digest = parent.info.get(_DFT_INPUT_DIGEST_KEY)
        if digest:
            by_digest[str(digest)] = _gid(parent)
    if not by_digest:
        return {}
    out: dict[int, list[Atoms]] = {}
    for slab in db.get_structures_by_config_type([SURFACE_CONFIG_TYPE]):
        parent_id = by_digest.get(str(slab.info.get(PARENT_DIGEST_KEY)))
        if (
            parent_id is None
            or "REF_energy" not in slab.info
            or slab.info.get("geometry_initial", False)
            or stored_identity_id(slab.info) != level_id
        ):
            continue
        out.setdefault(parent_id, []).append(slab)
    return out


def same_structure_scaled(parent: Atoms, frame: Atoms) -> bool:
    """Whether *frame* is *parent* scaled isotropically: same symbols in
    order, same periodicity, cells equal after dividing by volume^(1/3),
    and atoms within POSITION_TOLERANCE of the parent's fractional
    positions (minimum image, measured on the parent's cell)."""
    if len(parent) != len(frame) or parent.get_chemical_symbols() != (
        frame.get_chemical_symbols()
    ):
        return False
    if not (np.all(parent.pbc) and np.all(frame.pbc)):
        return False
    v_parent, v_frame = parent.get_volume(), frame.get_volume()
    if v_parent <= 0 or v_frame <= 0:
        return False
    shape_parent = parent.cell.array / v_parent ** (1 / 3)
    shape_frame = frame.cell.array / v_frame ** (1 / 3)
    if not np.allclose(shape_parent, shape_frame, atol=_SHAPE_TOLERANCE):
        return False
    delta = frame.get_scaled_positions(wrap=False) - parent.get_scaled_positions(
        wrap=False
    )
    delta -= np.round(delta)
    distances = np.linalg.norm(delta @ parent.cell.array, axis=1)
    return bool(np.all(distances <= POSITION_TOLERANCE))


def _gid(atoms: Atoms) -> int:
    return int(atoms.info["global_db_id"])
