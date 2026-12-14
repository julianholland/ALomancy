"""Relax a validation structure with the model before any QoI is computed."""

import logging
from typing import Any

from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS, FIRE, LBFGS
from ase.optimize.optimize import Optimizer

logger = logging.getLogger(__name__)

_OPTIMIZERS: dict[str, type[Optimizer]] = {"BFGS": BFGS, "FIRE": FIRE, "LBFGS": LBFGS}


def optimizer_class(name: str) -> type[Optimizer]:
    """The ASE optimizer called *name* (one of config.RELAX_OPTIMIZERS)."""
    return _OPTIMIZERS[name]


def relax_structure(
    atoms: Atoms, calc: Any, relaxation: dict, *, cell: bool
) -> tuple[Atoms, bool]:
    """A copy of *atoms* relaxed with *calc*, keeping its symmetry (and the
    cell too when *cell*), and whether it reached relaxation["fmax"] within
    relaxation["steps"]. The copy carries no calculator or constraint."""
    relaxed = atoms.copy()
    relaxed.calc = calc
    relaxed.set_constraint(FixSymmetry(relaxed))
    # A cell filter stands in for the Atoms (ASE duck-types it).
    target: Any = FrechetCellFilter(relaxed) if cell else relaxed
    opt = optimizer_class(relaxation["optimizer"])(target, logfile=None)
    # run() returns numpy.bool_: a plain bool so JSON summaries can store it.
    converged = bool(opt.run(fmax=relaxation["fmax"], steps=relaxation["steps"]))
    if not converged:
        logger.warning(
            "external property validation: %s did not relax to fmax=%g in %d steps",
            atoms.info.get("validation_name", atoms.get_chemical_formula()),
            relaxation["fmax"],
            relaxation["steps"],
            extra={
                "event": "external_property_validation_relax_not_converged",
                "data": {"name": atoms.info.get("validation_name")},
            },
        )
    relaxed.set_constraint()
    relaxed.calc = None
    return relaxed, converged
