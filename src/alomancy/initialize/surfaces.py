"""Surface initialisation (`initialization.surface_kwargs`): slabs cut from
the run's DFT-relaxed bulk structures.

Two stages (initialize/stages.py):

- **Stage 1** relaxes the bulk structures, ions and cell: the Materials
  Project structures (`init_MP`, which relax their cell anyway) and, for
  `bulk_sources.config_types`, a copy of every database structure of those
  config_types (`init_surface_bulk`).
- **Stage 2** cuts slabs from the relaxed bulks (`surface_bulks`): every
  symmetrically distinct Miller index up to `max_miller_index`, every
  termination, in the smallest in-plane cell (`build_slabs`), and relaxes
  their ions with the central part of the slab frozen.

Slabs are `pbc` (True, True, False), with the surface normal along z and
`dipole_correction` set (high_accuracy_evaluation/slab.py).
"""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from alomancy.high_accuracy_evaluation.slab import DIPOLE_CORRECTION_KEY
from alomancy.initialize.stages import PARENT_DIGEST_KEY, parent_key
from alomancy.utils.dft_utils import RELAX_CELL_KEY

if TYPE_CHECKING:
    from alomancy.database.global_database import GlobalDatabase

logger = logging.getLogger(__name__)

SURFACE_CONFIG_TYPE = "init_surface"
SURFACE_BULK_CONFIG_TYPE = "init_surface_bulk"
MP_CONFIG_TYPE = "init_MP"

SURFACE_KWARGS_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "bulk_sources": {"materials_project": True, "config_types": []},
    "formulas": None,
    "max_miller_index": 1,
    "min_slab_thickness": 10.0,
    "vacuum": 15.0,
    "freeze_centre": True,
    "freeze_fraction": 0.333,
    "max_num_of_atoms": 750,
}

# Within this of a bulk's chemical system's hull (eV/atom), a Materials
# Project compound counts as on the hull.
_ON_HULL = 1e-6
# Atoms this close in z (Angstrom) are one layer when freezing the centre.
_LAYER_TOLERANCE = 0.3


def resolve_surface_kwargs(user: dict | None) -> dict:
    """surface_kwargs with its defaults; bulk_sources is merged key by key,
    so naming only config_types keeps materials_project's default."""
    user = dict(user or {})
    resolved = {**SURFACE_KWARGS_DEFAULTS, **user}
    resolved["bulk_sources"] = {
        **SURFACE_KWARGS_DEFAULTS["bulk_sources"],
        **(user.get("bulk_sources") or {}),
    }
    return resolved


def validate_surface_kwargs(
    kwargs: dict,
    *,
    mp_enabled: bool,
    where: str = "initialization.surface_kwargs",
    check_sources: bool = True,
) -> None:
    """Construction-time check of a resolved surface_kwargs (*where* names
    it in errors). Without *check_sources*, only the slab settings (the
    surface_energy validation's)."""
    if not isinstance(kwargs["enabled"], bool):
        raise ValueError(f"{where}.enabled must be true or false.")
    if not kwargs["enabled"]:
        return
    if check_sources:
        _validate_sources(kwargs, mp_enabled=mp_enabled, where=where)
    _validate_slab_settings(kwargs, where=where)


def _validate_sources(kwargs: dict, *, mp_enabled: bool, where: str) -> None:
    sources = kwargs["bulk_sources"]
    unknown = set(sources) - set(SURFACE_KWARGS_DEFAULTS["bulk_sources"])
    if unknown:
        raise ValueError(
            f"{where}.bulk_sources takes materials_project and config_types, "
            f"got {sorted(unknown)}."
        )
    if not isinstance(sources["materials_project"], bool):
        raise ValueError(
            f"{where}.bulk_sources.materials_project must be true or false."
        )
    config_types = sources["config_types"]
    if not (
        isinstance(config_types, list) and all(isinstance(c, str) for c in config_types)
    ):
        raise ValueError(
            f"{where}.bulk_sources.config_types must be a list of config_types, "
            f"got {config_types!r}."
        )
    if not sources["materials_project"] and not config_types:
        raise ValueError(
            f"{where} needs a bulk source: bulk_sources.materials_project true "
            "or bulk_sources.config_types naming database structures."
        )
    formulas = kwargs["formulas"]
    if formulas is not None:
        if not (
            isinstance(formulas, list)
            and formulas
            and all(isinstance(f, str) for f in formulas)
        ):
            raise ValueError(
                f"{where}.formulas must be a list of formulas, e.g. ['Pd'], or "
                f"null for every bulk; got {formulas!r}."
            )
        for formula in formulas:
            try:
                _reduced(formula)
            except ValueError:
                raise ValueError(
                    f"{where}.formulas: {formula!r} is not a chemical formula."
                ) from None
    if sources["materials_project"] and not mp_enabled:
        raise ValueError(
            f"{where}.bulk_sources.materials_project needs "
            "initialization.mp_kwargs enabled (its relaxed init_MP structures "
            "are the bulks). Enable mp_kwargs, or set materials_project false "
            "and name bulk_sources.config_types."
        )


def _validate_slab_settings(kwargs: dict, *, where: str) -> None:
    index = kwargs["max_miller_index"]
    if not (isinstance(index, int) and not isinstance(index, bool) and index > 0):
        raise ValueError(
            f"{where}.max_miller_index must be a positive integer, got {index!r}."
        )
    for key in ("min_slab_thickness", "vacuum"):
        value = kwargs[key]
        if not (
            isinstance(value, int | float) and not isinstance(value, bool) and value > 0
        ):
            raise ValueError(
                f"{where}.{key} must be a positive number (Å), got {value!r}."
            )
    if not isinstance(kwargs["freeze_centre"], bool):
        raise ValueError(f"{where}.freeze_centre must be true or false.")
    fraction = kwargs["freeze_fraction"]
    if not (
        isinstance(fraction, int | float)
        and not isinstance(fraction, bool)
        and 0 < fraction < 1
    ):
        raise ValueError(
            f"{where}.freeze_fraction must be between 0 and 1 (the frozen share "
            f"of the slab's thickness), got {fraction!r}."
        )
    cap = kwargs["max_num_of_atoms"]
    if cap is not None and not (
        isinstance(cap, int) and not isinstance(cap, bool) and cap > 0
    ):
        raise ValueError(
            f"{where}.max_num_of_atoms must be a positive integer or null (no "
            f"cap), got {cap!r}."
        )


def _reduced(formula: str) -> dict[str, int]:
    """Element -> count of *formula* reduced (NaCl and Na4Cl4 alike);
    ValueError if it doesn't parse."""
    from ase.formula import Formula

    reduced, _ = Formula(formula).reduce()
    return dict(reduced.count())


def _wanted(bulks: list[Atoms], kwargs: dict) -> list[Atoms]:
    """*bulks* whose reduced formula is in surface_kwargs.formulas (all of
    them when it is null)."""
    if kwargs.get("formulas") is None:
        return bulks
    wanted = [_reduced(f) for f in kwargs["formulas"]]
    return [a for a in bulks if _reduced(a.get_chemical_formula()) in wanted]


def _usable(atoms: Atoms) -> bool:
    """A stored DFT result that is not a GO starting frame or a duplicate."""
    return (
        "REF_energy" in atoms.info
        and not atoms.info.get("geometry_initial", False)
        and not atoms.info.get("is_duplicate", False)
    )


# --- stage 1: copies of the user's bulk structures --------------------------


def surface_bulk_needs(db: "GlobalDatabase", kwargs: dict) -> list[Atoms]:
    """The database structures of bulk_sources.config_types that have no
    `init_surface_bulk` copy yet. Raises when none of them is in the
    database, or one isn't periodic in all three directions."""
    config_types = kwargs["bulk_sources"]["config_types"]
    if not kwargs["enabled"] or not config_types:
        return []
    sources = [a for a in db.get_structures_by_config_type(config_types) if _usable(a)]
    if not sources:
        raise ValueError(
            "initialization.surface_kwargs.bulk_sources.config_types "
            f"{config_types} matches no labelled structure in the database. "
            "Import them through general.start_from, or fix the names."
        )
    flat = [a.info.get("config_type") for a in sources if not a.pbc.all()]
    if flat:
        raise ValueError(
            "initialization.surface_kwargs.bulk_sources.config_types must name "
            f"bulk structures (periodic in x, y and z); {len(flat)} of them are "
            f"not ({sorted(set(map(str, flat)))})."
        )
    copied = {
        str(a.info.get(PARENT_DIGEST_KEY))
        for a in db.get_structures_by_config_type([SURFACE_BULK_CONFIG_TYPE])
    }
    return [a for a in _wanted(sources, kwargs) if parent_key(a) not in copied]


def create_surface_bulk_atoms_list(sources: list[Atoms]) -> list[Atoms]:
    """One `init_surface_bulk` per source structure, to be relaxed with its
    cell, linked to the source by parent_dft_input_digest."""
    out = []
    for source in sources:
        atoms = Atoms(
            numbers=source.numbers,
            positions=source.positions,
            cell=source.cell,
            pbc=True,
        )
        atoms.info.update(
            {
                "config_type": SURFACE_BULK_CONFIG_TYPE,
                "domain": "bulk",
                "needs_relaxation": True,
                RELAX_CELL_KEY: True,
                PARENT_DIGEST_KEY: parent_key(source),
                "parent_config_type": str(source.info.get("config_type", "")),
            }
        )
        out.append(atoms)
    if out:
        logger.info("Created %d bulk structure(s) to cut surfaces from.", len(out))
    return out


# --- stage 2: slabs ---------------------------------------------------------


def surface_bulks(db: "GlobalDatabase", kwargs: dict) -> list[Atoms]:
    """The relaxed bulk structures to cut slabs from: per element the
    `init_MP` structure with the lowest DFT energy per atom, every on-hull
    `init_MP` compound (Materials Project energy above hull 0), and every
    `init_surface_bulk`."""
    if not kwargs["enabled"]:
        return []
    bulks: list[Atoms] = []
    if kwargs["bulk_sources"]["materials_project"]:
        elemental: dict[str, Atoms] = {}
        unknown_hull = 0
        for atoms in db.get_structures_by_config_type([MP_CONFIG_TYPE]):
            if not _usable(atoms):
                continue
            symbols = set(atoms.get_chemical_symbols())
            if len(symbols) == 1:
                (element,) = symbols
                best = elemental.get(element)
                per_atom = atoms.info["REF_energy"] / len(atoms)
                if best is None or per_atom < best.info["REF_energy"] / len(best):
                    elemental[element] = atoms
                continue
            e_hull = atoms.info.get("mp_energy_above_hull")
            if e_hull is None:
                unknown_hull += 1
            elif float(e_hull) <= _ON_HULL:
                bulks.append(atoms)
        bulks = [elemental[el] for el in sorted(elemental)] + bulks
        if unknown_hull:
            logger.warning(
                "%d Materials Project compound(s) in the database have no "
                "energy above hull (fetched before it was recorded): no "
                "surfaces are cut from them.",
                unknown_hull,
                extra={
                    "event": "surface_bulk_hull_unknown",
                    "data": {"n": unknown_hull},
                },
            )
    bulks.extend(
        a
        for a in db.get_structures_by_config_type([SURFACE_BULK_CONFIG_TYPE])
        if _usable(a)
    )
    return _wanted(bulks, kwargs)


def candidate_bulks(generated: list[Atoms], kwargs: dict) -> list[Atoms]:
    """The structures of *generated* (stage 1, before DFT) whose relaxed
    results surface_bulks will most likely pick: every init_surface_bulk;
    of init_MP, per element the lowest Materials Project energy above hull
    (DFT energies aren't known yet) and every on-hull compound. For the
    test-set projection before any DFT."""
    if not kwargs["enabled"]:
        return []
    out = [
        a for a in generated if a.info.get("config_type") == SURFACE_BULK_CONFIG_TYPE
    ]
    if not kwargs["bulk_sources"]["materials_project"]:
        return _wanted(out, kwargs)
    elemental: dict[str, Atoms] = {}
    for atoms in generated:
        if atoms.info.get("config_type") != MP_CONFIG_TYPE:
            continue
        e_hull = float(atoms.info.get("mp_energy_above_hull", np.inf))
        symbols = set(atoms.get_chemical_symbols())
        if len(symbols) > 1:
            if e_hull <= _ON_HULL:
                out.append(atoms)
            continue
        (element,) = symbols
        best = elemental.get(element)
        if best is None or e_hull < float(
            best.info.get("mp_energy_above_hull", np.inf)
        ):
            elemental[element] = atoms
    return _wanted(out + [elemental[el] for el in sorted(elemental)], kwargs)


def _miller_label(hkl: tuple[int, ...]) -> str:
    return " ".join(str(int(i)) for i in hkl)


def slab_key(miller_index: str, termination: str, shift: float) -> str:
    """What tells one slab of a bulk from another: Miller index, slab
    formula (the two symmetric terminations of a polar surface share a
    shift) and shift."""
    return f"{miller_index}|{termination}|{float(shift):.4f}"


def _freeze_centre(atoms: Atoms, fraction: float) -> list[int]:
    """Indices of the atoms in the central *fraction* of the slab's
    thickness; at least the layer nearest the centre."""
    z = atoms.positions[:, 2]
    low, high = float(z.min()), float(z.max())
    centre = 0.5 * (low + high)
    half = 0.5 * fraction * (high - low)
    frozen = np.flatnonzero(np.abs(z - centre) <= half + 1e-6)
    if len(frozen) == 0:
        nearest = float(np.min(np.abs(z - centre)))
        frozen = np.flatnonzero(np.abs(z - centre) <= nearest + _LAYER_TOLERANCE)
    return [int(i) for i in frozen]


def _extent(atoms: Atoms) -> float:
    z = atoms.positions[:, 2]
    return float(z.max() - z.min())


def _to_atoms(slab: Any, vacuum: float) -> Atoms:
    """A pymatgen slab as Atoms: c orthogonal to the surface and along z,
    a along x, exactly *vacuum* above the atoms, pbc (True, True, False).
    Geometry only: pymatgen's site properties (bulk_wyckoff, a string per
    atom, ...) would become per-atom arrays, and a string array breaks the
    extxyz file once atoms are added (they get empty strings)."""
    from pymatgen.io.ase import AseAtomsAdaptor

    converted = AseAtomsAdaptor.get_atoms(slab.get_orthogonal_c_slab(), msonable=False)
    atoms = Atoms(
        converted.get_chemical_symbols(),
        positions=converted.positions,
        cell=converted.cell,
    )
    cell, _ = atoms.cell.standard_form()
    atoms.set_cell(cell, scale_atoms=True)
    atoms.pbc = (True, True, False)
    atoms.wrap()
    cell = atoms.cell.array.copy()
    cell[2] = [0.0, 0.0, _extent(atoms) + vacuum]
    atoms.set_cell(cell, scale_atoms=False)
    atoms.center(axis=2)
    return atoms


def conventional_structure(bulk: Atoms) -> Any:
    """*bulk*'s conventional standard cell, as a pymatgen Structure: the
    cell Miller indices refer to (build_slabs, the Wulff shape)."""
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    structure: Any = AseAtomsAdaptor.get_structure(
        Atoms(numbers=bulk.numbers, positions=bulk.positions, cell=bulk.cell, pbc=True)
    )
    return SpacegroupAnalyzer(
        structure, symprec=0.01
    ).get_conventional_standard_structure()


def build_slabs(bulk: Atoms, kwargs: dict, *, warn: bool = True) -> list[Atoms]:
    """Every slab of *bulk*: each symmetrically distinct Miller index up to
    kwargs["max_miller_index"] (of the conventional standard cell), each
    termination, symmetric where pymatgen can make it so, in the smallest
    in-plane cell (primitive, LLL-reduced), at least min_slab_thickness
    thick with vacuum of at least kwargs["vacuum"], a along x and the
    surface normal along z, pbc (True, True, False). Slabs of more than
    kwargs["max_num_of_atoms"] atoms are left out, with a warning (event
    surface_slab_too_large) when *warn*."""
    from pymatgen.core.surface import (
        SlabGenerator,
        get_symmetrically_distinct_miller_indices,
    )

    conventional = conventional_structure(bulk)
    bulk_formula = conventional.composition.reduced_formula
    parent = parent_key(bulk)
    cap = kwargs.get("max_num_of_atoms")
    too_large: list[str] = []
    out: list[Atoms] = []
    for hkl in get_symmetrically_distinct_miller_indices(
        conventional, kwargs["max_miller_index"]
    ):
        # pymatgen measures thickness in layers x interplanar spacing, one
        # spacing more than the atoms span: ask for more until they span
        # min_slab_thickness.
        spacing = conventional.lattice.d_hkl(hkl)
        size = kwargs["min_slab_thickness"]
        for _ in range(4):
            generator = SlabGenerator(
                conventional,
                hkl,
                size,
                kwargs["vacuum"],
                center_slab=True,
                primitive=True,
                lll_reduce=True,
                max_normal_search=max(abs(int(i)) for i in hkl),
            )
            slabs = generator.get_slabs(symmetrize=True) or generator.get_slabs()
            built = [_to_atoms(slab, kwargs["vacuum"]) for slab in slabs]
            if all(_extent(a) >= kwargs["min_slab_thickness"] - 1e-6 for a in built):
                break
            size += spacing
        for slab, atoms in zip(slabs, built, strict=True):
            if cap is not None and len(atoms) > cap:
                too_large.append(f"({_miller_label(hkl)}) {len(atoms)} atoms")
                continue
            orthogonal = slab.get_orthogonal_c_slab()
            cell = atoms.cell.array
            miller = _miller_label(hkl)
            termination = str(atoms.get_chemical_formula(mode="metal"))
            area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
            atoms.info.update(
                {
                    "config_type": SURFACE_CONFIG_TYPE,
                    "domain": "surface",
                    "miller_index": miller,
                    "termination": termination,
                    "slab_shift": float(slab.shift),
                    "slab_key": slab_key(miller, termination, slab.shift),
                    "surface_area": area,
                    "symmetric_slab": bool(slab.is_symmetric()),
                    "stoichiometric": orthogonal.composition.reduced_formula
                    == bulk_formula,
                    "bulk_formula": bulk_formula,
                    PARENT_DIGEST_KEY: parent,
                    "parent_config_type": str(bulk.info.get("config_type", "")),
                    "needs_relaxation": True,
                    DIPOLE_CORRECTION_KEY: True,
                }
            )
            if "mp_id" in bulk.info:
                atoms.info["mp_id"] = bulk.info["mp_id"]
            if kwargs["freeze_centre"]:
                atoms.set_constraint(
                    FixAtoms(indices=_freeze_centre(atoms, kwargs["freeze_fraction"]))
                )
            out.append(atoms)
    if too_large and warn:
        logger.warning(
            "%d slab(s) of %s exceed initialization.surface_kwargs."
            "max_num_of_atoms (%d) and are left out: %s.",
            len(too_large),
            bulk_formula,
            cap,
            ", ".join(too_large),
            extra={
                "event": "surface_slab_too_large",
                "data": {"n": len(too_large), "bulk_formula": bulk_formula},
            },
        )
    return out


def slab_needs(db: "GlobalDatabase", kwargs: dict) -> list[Atoms]:
    """The slabs of the relaxed bulks (surface_bulks) the database doesn't
    hold yet, matched per bulk by `slab_key`."""
    bulks = surface_bulks(db, kwargs)
    if not bulks:
        return []
    held: dict[str, set[str]] = {}
    for slab in db.get_structures_by_config_type([SURFACE_CONFIG_TYPE]):
        if slab.info.get("geometry_initial", False):
            continue
        held.setdefault(str(slab.info.get(PARENT_DIGEST_KEY)), set()).add(
            str(slab.info.get("slab_key"))
        )
    missing: list[Atoms] = []
    for bulk in bulks:
        have = held.get(parent_key(bulk), set())
        missing.extend(
            s for s in build_slabs(bulk, kwargs) if s.info["slab_key"] not in have
        )
    return missing
