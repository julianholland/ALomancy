"""Slabs: the dipole correction along the surface normal, shared by the
evaluators.

A slab with different top and bottom surfaces (or an adsorbate on one side)
carries a dipole across its vacuum. Under periodic boundary conditions that
dipole sets up an artificial field through the slab and its images. Surface
initialisation (initialize/surfaces.py) builds each slab with its surface
normal along z (the third cell vector perpendicular to the first two) and flags
it with ``atoms.info[DIPOLE_CORRECTION_KEY] = True``. Each evaluator then adds
its dipole correction along z, after any padding of the vacuum
(``create_*_calc_object``):

- VASP: ``LDIPOL = .TRUE.``, ``IDIPOL = 3``, ``DIPOL`` at the slab's centre
  (``IDIPOL = 4`` corrects all three directions and is meant for molecules);
- QE: ``tefield`` and ``dipfield`` with ``edir = 3`` and ``eamp = 0``, the
  sawtooth's drop (``emaxpos``, ``eopreg``) in the middle of the vacuum
  (``qe_dipole_window``);
- FHI-aims: ``use_dipole_correction``.

ORCA takes no periodic structures, so it never sees a slab
(``check_periodicity``). The orchestrator records the correction in the
slab's level of theory (``stamp_level_of_theory``), as a precision setting:
the level-of-theory id is the dataset's.
"""

import numpy as np
from ase import Atoms

#: atoms.info key, set by surface initialisation on each slab.
DIPOLE_CORRECTION_KEY = "dipole_correction"

#: The direction the correction is applied along, as recorded in the level of
#: theory (LevelOfTheory.numerical_settings["dipole_correction"]).
DIPOLE_DIRECTION = "z"

#: The least vacuum (Angstrom) the QE sawtooth can be placed in.
MIN_DIPOLE_VACUUM = 5.0


def needs_dipole_correction(atoms: Atoms) -> bool:
    """True for a structure flagged by surface initialisation."""
    return bool(atoms.info.get(DIPOLE_CORRECTION_KEY, False))


def slab_extent(atoms: Atoms) -> tuple[float, float]:
    """The slab's lowest and highest fractional coordinate along the third
    cell vector. The slab must not cross the cell boundary along it (surface
    initialisation centres it; VASP and FHI-aims padding re-centres it)."""
    frac = atoms.get_scaled_positions(wrap=True)[:, 2]
    return float(frac.min()), float(frac.max())


def slab_centre(atoms: Atoms) -> float:
    """The fractional coordinate of the slab's centre along the third cell
    vector."""
    low, high = slab_extent(atoms)
    return (low + high) / 2


def qe_dipole_window(atoms: Atoms) -> tuple[float, float]:
    """QE's (emaxpos, eopreg), in fractions of the third cell vector: the
    sawtooth's drop, a tenth of the vacuum or less, centred in the vacuum
    above the slab. Raises when the vacuum is thinner than MIN_DIPOLE_VACUUM:
    the drop would then fall on the atoms."""
    low, high = slab_extent(atoms)
    c = float(np.linalg.norm(atoms.cell[2]))
    vacuum = 1.0 - (high - low)
    if vacuum * c < MIN_DIPOLE_VACUUM:
        raise ValueError(
            f"The slab {atoms.get_chemical_formula()} has {vacuum * c:.1f} "
            f"Angstrom of vacuum along z; its dipole correction needs at least "
            f"{MIN_DIPOLE_VACUUM:g}."
        )
    eopreg = min(0.1, vacuum / 3)
    middle = high + vacuum / 2
    return float((middle - eopreg / 2) % 1.0), float(eopreg)
