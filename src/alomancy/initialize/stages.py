"""Staged initialisation: structures built from other structures' DFT
results wait for them.

Initialisation runs in waves (stages). Stage 1 holds every block whose
structures need nothing else (isolated atoms, dimers, trimers, amorphous
cells, clusters, molecules, crystals, Materials Project structures). A
derived block runs one stage after the structures it is built from, on
their DFT-relaxed geometries read back from the database: stretch/compress
(`init_stretch_compress`) and rattle (`init_rattle`) of every target
structure (`general.dataset_kwargs.target_config_types`). Each stage is one
DFT evaluation with its own results directory (`stage_name`), so a restart
resumes in the stage it stopped in.

A derived structure records its parent in
``info["parent_dft_input_digest"]`` (the parent's own
``dft_input_digest``, the digest of the structure as it was sent to DFT).
The still-needed count is per parent, from the frames linked to it; frames
written before the link existed are matched by geometry instead
(`_legacy_match`), so restarting an older run doesn't make them again.
"""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms

from alomancy.external_property_validation.existing_data import (
    same_structure_scaled,
)
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    DFT_INPUT_DIGEST_KEY,
    dft_input_digest,
)
from alomancy.high_accuracy_evaluation.slab import DIPOLE_CORRECTION_KEY
from alomancy.initialize.rattle import (
    SINGLE_ATOM_SUPERCELL,
    create_rattle_atoms_list,
)
from alomancy.initialize.stretch_and_compress import (
    create_stretch_compress_atoms_list,
)

if TYPE_CHECKING:
    from alomancy.database.global_database import GlobalDatabase

logger = logging.getLogger(__name__)

STRETCH_CONFIG_TYPE = "init_stretch_compress"
RATTLE_CONFIG_TYPE = "init_rattle"
DERIVED_CONFIG_TYPES = (STRETCH_CONFIG_TYPE, RATTLE_CONFIG_TYPE)
PARENT_DIGEST_KEY = "parent_dft_input_digest"

# The stage that makes each config_type a derived block can be built from.
# Only these are parents: a target config_type made elsewhere (AL loops,
# imported data with another config_type) is never stretched or rattled.
PARENT_CONFIG_TYPE_STAGES: dict[str, int] = {
    "IsolatedAtom": 1,
    "init_dimer": 1,
    "init_trimer": 1,
    "init_amorphous": 1,
    "init_MP": 1,
    "init_molecule": 1,
    "init_molecules_in_box": 1,
    "init_amorphous_cluster": 1,
    "init_molecule_cluster": 1,
    "init_crystal": 1,
    "init_surface_bulk": 1,
    "init_surface": 2,
}

# The stage that cuts slabs (initialize/surfaces.py): one after their bulks.
SURFACE_STAGE = 2

# Parent info a derived structure keeps (provenance and per-structure DFT
# settings); labels, digests and relaxation flags are never copied.
INHERITED_INFO_KEYS = (
    "mp_id",
    "mp_energy_above_hull",
    "crystal_structure",
    "domain",
    # A slab's copies are slabs too (high_accuracy_evaluation/slab.py).
    DIPOLE_CORRECTION_KEY,
    "miller_index",
    "termination",
)

_FIRST_STAGE_NAME = "initialization"


def stage_name(stage: int) -> str:
    """The results directory (base_name) of initialisation stage *stage*:
    stage 1 keeps ``initialization``, so runs started before staging
    resume where they were."""
    if stage < 1:
        raise ValueError(f"Initialisation stages start at 1, not {stage}.")
    return _FIRST_STAGE_NAME if stage == 1 else f"{_FIRST_STAGE_NAME}_stage_{stage}"


def last_stage(
    target_config_types: list[str] | None,
    derived_enabled: bool,
    surfaces_enabled: bool = False,
) -> int:
    """The last stage this configuration can need: the surface stage when
    surfaces are on, and one after the latest parent stage among the
    targets when a derived block is on (slabs are parents only with
    surfaces on)."""
    last = SURFACE_STAGE if surfaces_enabled else 1
    if not derived_enabled:
        return last
    stages = [
        PARENT_CONFIG_TYPE_STAGES[ct]
        for ct in target_config_types or []
        if ct in PARENT_CONFIG_TYPE_STAGES
        and (surfaces_enabled or ct != "init_surface")
    ]
    return max([last, *(stage + 1 for stage in stages)])


def parent_config_types(target_config_types: list[str] | None, stage: int) -> list[str]:
    """The target config_types whose structures are parents in *stage*
    (made in the stage before it)."""
    return [
        ct
        for ct in target_config_types or []
        if PARENT_CONFIG_TYPE_STAGES.get(ct) == stage - 1
    ]


def parent_structures(
    db: "GlobalDatabase", target_config_types: list[str] | None, stage: int
) -> list[Atoms]:
    """The DB structures derived blocks build on in *stage*: labelled
    targets made in the stage before, without GO starting frames and
    duplicates."""
    config_types = parent_config_types(target_config_types, stage)
    if not config_types:
        return []
    return [
        atoms
        for atoms in db.get_structures_by_config_type(config_types)
        if "REF_energy" in atoms.info
        and not atoms.info.get("geometry_initial", False)
        and not atoms.info.get("is_duplicate", False)
    ]


def parent_key(parent: Atoms) -> str:
    """The parent's ``dft_input_digest``; for a structure stored without one
    (imported data), the digest of its stored geometry, which is stable
    across restarts too."""
    digest = parent.info.get(DFT_INPUT_DIGEST_KEY)
    return str(digest) if digest else dft_input_digest(parent_geometry(parent))


def parent_geometry(parent: Atoms) -> Atoms:
    """A clean copy of *parent* to build from: geometry, periodicity and
    `INHERITED_INFO_KEYS` only (no labels, calculator or constraints)."""
    atoms = Atoms(
        numbers=parent.numbers,
        positions=parent.positions,
        cell=parent.cell,
        pbc=parent.pbc,
    )
    for key in INHERITED_INFO_KEYS:
        if key in parent.info:
            atoms.info[key] = parent.info[key]
    if "config_type" in parent.info:
        atoms.info["config_type"] = parent.info["config_type"]
    return atoms


def stretch_deformations(
    num_structures: int, max_lattice_deformation: float
) -> list[str]:
    """The ``deformation`` labels of the copies to make: those
    create_stretch_compress_atoms_list gives, without the scaling of 1. That
    copy would repeat the relaxed parent's own geometry (a DFT single point
    of a structure already labelled)."""
    if num_structures <= 0:
        return []
    labels = [
        _deformation_label(x)
        for x in np.linspace(
            1 - max_lattice_deformation, 1 + max_lattice_deformation, num_structures
        )
    ]
    return [label for label in labels if label != _UNDEFORMED]


_UNDEFORMED = "1.000"


def _deformation_label(value: Any) -> str:
    # extxyz reads "0.800" back as the float 0.8.
    return f"{float(value):.3f}"


def rattle_count(parent: Atoms, num_structures: int) -> int:
    """How many rattled copies of *parent* create_rattle_atoms_list can
    make: none of a non-periodic single atom (it would only translate)."""
    if len(parent) == 1 and not parent.pbc.all():
        return 0
    return max(0, num_structures)


def _legacy_rattle_match(parent: Atoms, frame: Atoms) -> bool:
    """Whether an unlinked rattled frame was made from *parent*: same atoms
    and the same cell (a 1-atom parent was rattled as a supercell)."""
    cell = parent.cell.array
    numbers = parent.numbers
    if len(parent) == 1:
        cell = cell * np.array(SINGLE_ATOM_SUPERCELL)[:, None]
        numbers = np.repeat(numbers, int(np.prod(SINGLE_ATOM_SUPERCELL)))
    return (
        len(frame) == len(numbers)
        and sorted(frame.numbers) == sorted(numbers)
        and np.allclose(frame.cell.array, cell, atol=1e-4)
    )


def _legacy_match(parent: Atoms, frame: Atoms) -> bool:
    if frame.info.get("config_type") == STRETCH_CONFIG_TYPE:
        return same_structure_scaled(parent, frame)
    return _legacy_rattle_match(parent, frame)


def derived_needs(
    db: "GlobalDatabase",
    parents: list[Atoms],
    *,
    num_of_stretch_compress_per_target: int,
    max_lattice_deformation: float,
    num_of_rattled_per_target: int,
) -> list[dict]:
    """Per parent, what is still missing: ``{"parent", "key",
    "stretch": [missing deformation labels], "rattle": count,
    "rattle_offset": rattled copies already held}``. Parents with nothing
    missing are left out."""
    if not parents:
        return []
    deformations = stretch_deformations(
        num_of_stretch_compress_per_target, max_lattice_deformation
    )
    keyed = [(parent_key(p), p) for p in parents]
    have_stretch: dict[str, set[str]] = {key: set() for key, _ in keyed}
    have_rattle: dict[str, int] = dict.fromkeys(have_stretch, 0)
    for frame in db.get_structures_by_config_type(list(DERIVED_CONFIG_TYPES)):
        if frame.info.get("geometry_initial", False):
            continue
        linked = frame.info.get(PARENT_DIGEST_KEY)
        if linked:
            key = str(linked) if str(linked) in have_stretch else None
        else:
            key = next((k for k, p in keyed if _legacy_match(p, frame)), None)
        if key is None:
            continue
        if frame.info.get("config_type") == STRETCH_CONFIG_TYPE:
            if "deformation" in frame.info:
                have_stretch[key].add(_deformation_label(frame.info["deformation"]))
        else:
            have_rattle[key] += 1

    needs = []
    for key, parent in keyed:
        stretch = [d for d in deformations if d not in have_stretch[key]]
        rattle = max(
            0, rattle_count(parent, num_of_rattled_per_target) - have_rattle[key]
        )
        if stretch or rattle:
            needs.append(
                {
                    "parent": parent,
                    "key": key,
                    "stretch": stretch,
                    "rattle": rattle,
                    "rattle_offset": have_rattle[key],
                }
            )
    return needs


def create_derived_atoms_list(
    needs: list[dict],
    *,
    num_of_stretch_compress_per_target: int,
    max_lattice_deformation: float,
    rattle_standard_deviation: float | None,
    seed: int,
) -> list[Atoms]:
    """The stretch/compress and rattled structures *needs* (derived_needs)
    lists, built on each parent's stored (relaxed) geometry and linked to
    it by ``parent_dft_input_digest``. Rattled copy i of a parent uses
    seed + i, continuing after the copies already held."""
    out: list[Atoms] = []
    for need in needs:
        base = parent_geometry(need["parent"])
        parent_config_type = base.info.get("config_type")
        children: list[Atoms] = []
        if need["stretch"]:
            missing = set(need["stretch"])
            children.extend(
                frame
                for frame in create_stretch_compress_atoms_list(
                    atoms=base,
                    max_lattice_deformation=max_lattice_deformation,
                    num_structures=num_of_stretch_compress_per_target,
                )
                if _deformation_label(frame.info["deformation"]) in missing
            )
        children.extend(
            create_rattle_atoms_list(
                atoms=base,
                rattle_standard_deviation=rattle_standard_deviation,
                num_structures=need["rattle"],
                seed=seed + need["rattle_offset"],
            )
        )
        for child in children:
            child.info[PARENT_DIGEST_KEY] = need["key"]
            if parent_config_type is not None:
                child.info["parent_config_type"] = parent_config_type
        out.extend(children)
    n_stretch = sum(1 for a in out if a.info.get("config_type") == STRETCH_CONFIG_TYPE)
    logger.info(
        "Created %d stretch/compress and %d rattled structures from %d relaxed "
        "target structure(s).",
        n_stretch,
        len(out) - n_stretch,
        len(needs),
    )
    return out


def projected_derived_counts(
    parents: list[Atoms],
    *,
    num_of_stretch_compress_per_target: int,
    max_lattice_deformation: float,
    num_of_rattled_per_target: int,
) -> dict[str, int]:
    """How many derived structures the next stage will make from *parents*
    (structures about to go to DFT), by config_type, assuming every
    parent's DFT succeeds."""
    n_rattle = sum(rattle_count(p, num_of_rattled_per_target) for p in parents)
    n_stretch = len(
        stretch_deformations(
            num_of_stretch_compress_per_target, max_lattice_deformation
        )
    )
    counts = {
        STRETCH_CONFIG_TYPE: len(parents) * n_stretch,
        RATTLE_CONFIG_TYPE: n_rattle,
    }
    return {ct: n for ct, n in counts.items() if n}
