"""Validation structures: build each entry of validation.structures and
relax it with the model before any test."""

import logging
from pathlib import Path

from ase import Atoms
from ase.build import bulk
from ase.constraints import FixSymmetry
from ase.filters import UnitCellFilter
from ase.io import read, write
from ase.optimize import BFGS, FIRE, LBFGS

from alomancy.utils.clean_structures import drop_unwritable_info

# Keys of a structure entry that are not ase.build.bulk arguments.
_NOT_BULK_KWARGS = ("name", "bulk")
_OPTIMIZERS = {"BFGS": BFGS, "FIRE": FIRE, "LBFGS": LBFGS}
logger = logging.getLogger(__name__)


def build_structure(spec: dict, cache_dir: Path | None = None) -> Atoms:
    """One entry of validation.structures as Atoms. Exactly one source key
    (bulk / file / mp_id) is guaranteed by validate_validation_config.

    *cache_dir*: where an mp_id structure is saved the first time and read
    back afterwards (restarts don't need the network and every loop
    validates the identical cell)."""
    if "bulk" in spec:
        options = {k: v for k, v in spec.items() if k not in _NOT_BULK_KWARGS}
        if "cubic" in options:
            atoms = bulk(spec["bulk"], **options)
        else:
            try:
                atoms = bulk(spec["bulk"], cubic=True, **options)
            except RuntimeError:
                atoms = bulk(spec["bulk"], **options)
    elif "file" in spec:
        atoms = read(spec["file"], index=spec.get("index", 0))
    else:
        atoms = _from_materials_project(spec, cache_dir)
    atoms.info["validation_name"] = spec["name"]
    return atoms


def _from_materials_project(spec: dict, cache_dir: Path | None) -> Atoms:
    cached = cache_dir / f"{spec['name']}.extxyz" if cache_dir else None
    if cached is not None and cached.is_file():
        return read(cached)

    from mp_api.client import MPRester
    from pymatgen.io.ase import AseAtomsAdaptor

    with MPRester() as mpr:
        structure = mpr.get_structure_by_material_id(
            spec["mp_id"], conventional_unit_cell=True
        )
    atoms = AseAtomsAdaptor.get_atoms(structure)
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        drop_unwritable_info(atoms)
        write(cached, atoms, format="extxyz")
    return atoms


def relax_structure(
    atoms: Atoms, calc, relaxation: dict, *, cell: bool
) -> tuple[Atoms, bool]:
    relaxed = atoms.copy()
    relaxed.calc = calc
    relaxed.set_constraint(FixSymmetry(relaxed))
    ucf = UnitCellFilter(relaxed) if cell else relaxed
    opt = _OPTIMIZERS[relaxation["optimizer"]](ucf, logfile=None)
    # run() returns numpy.bool_: a plain bool so JSON summaries can store it.
    converged = bool(opt.run(fmax=relaxation["fmax"], steps=relaxation["steps"]))
    if not converged:
        logger.warning(
            "validation: %s did not relax to fmax=%g in %d steps",
            atoms.info.get("validation_name", atoms.get_chemical_formula()),
            relaxation["fmax"],
            relaxation["steps"],
            extra={
                "event": "validation_relax_not_converged",
                "data": {"name": atoms.info.get("validation_name")},
            },
        )

    relaxed.info["validation_relaxed_energy"] = relaxed.get_potential_energy()
    relaxed.arrays["validation_relaxed_forces"] = relaxed.get_forces()
    relaxed.info["validation_relaxed"] = converged
    relaxed.set_constraint()
    relaxed.calc = None
    return relaxed, converged
