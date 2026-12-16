"""The symmetry-broken isolated atom, shared by the evaluators.

A DFT atom computed with its symmetry imposed and its orbitals smeared comes
out spherical: the degenerate p (or d) orbitals of an open shell (C, O, Si,
transition metals) share their electrons fractionally. The DFT ground state
of such an atom is not spherical, and lies lower. The isolated-atom energies
are the per-element reference energies (isolated_atom_reference_energies), so
initialisation builds each IsolatedAtom in an asymmetric box and flags it with
``atoms.info[BREAK_SYMMETRY_KEY] = True``
(``initialization.isolated_atom_kwargs.break_symmetry``, default true;
initialize/singles_dimers_trimers.py).

Each evaluator then computes a flagged atom (``breaks_symmetry``):

- without symmetry (QE ``nosym``, VASP ``ISYM = 0``), in its own box (VASP no
  longer pads it to a cube);
- with Gaussian smearing of ``SMEARING_EV``, small enough for integer
  occupations of the split orbitals;
- an evaluator with no symmetry or smearing to turn off (FHI-aims' free atom
  uses no symmetry; ORCA, a molecular code, uses integer occupations) only
  applies the smearing it has.

The orchestrator records that smearing in the atom's level of theory
(``stamp_level_of_theory``). Smearing is a precision field, so the atom's
level-of-theory id still matches the rest of the dataset.
"""

from ase import Atoms

from alomancy.high_accuracy_evaluation.spin import is_isolated_atom

#: atoms.info key, set by initialisation on each IsolatedAtom.
BREAK_SYMMETRY_KEY = "break_symmetry"

#: Gaussian smearing of a flagged atom (eV).
SMEARING_EV = 0.01


def breaks_symmetry(atoms: Atoms) -> bool:
    """True for an IsolatedAtom flagged by initialisation."""
    return is_isolated_atom(atoms) and bool(atoms.info.get(BREAK_SYMMETRY_KEY, False))


def smearing_record() -> dict:
    """The flagged atom's smearing, as LevelOfTheory.smearing records it."""
    return {"scheme": "gaussian", "width_eV": SMEARING_EV}
