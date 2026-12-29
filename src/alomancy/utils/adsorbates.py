"""Put a molecule on top of a slab (ASE Atoms in, Atoms out).

The surface normal is the normal of the slab's first two cell vectors, the
periodic plane (surfaces from initialize/surfaces.py have it along z); the
top of the slab is the side the third cell vector points to. A placement
is: a random orientation (or, with ``orientation="flat"``, the molecule's
plane parallel to the surface), a random point of the surface plane, then
a lift along the normal so that every atom of the molecule is at least
*height* above every slab atom within ``_LATERAL_REACH`` of it in the
plane. It is kept if no atom of the molecule is within
*collision_tolerance* of any other atom, periodic images included. The
EZGA mutation built on this is
structure_generation/ezga/generate_structures.py mutation_add_adsorbate.
"""

from collections import Counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

# Slab atoms within this distance in the surface plane of a molecule atom
# are "under" it when lifting the molecule (Angstrom). Wide enough to
# catch the nearest atoms of a hollow site on close-packed metals.
_LATERAL_REACH = 3.0
# With a surface top given, a first-layer molecule's lowest atom is at
# most this far above height (Angstrom): on the surface, not on another
# molecule.
_FIRST_LAYER_SLACK = 0.5
# A structure with less vacuum than this along the normal is no slab: the
# molecule would go into the bulk's periodic image (Angstrom).
MIN_SLAB_GAP = 5.0
ORIENTATIONS = ("random", "flat")


def surface_normal(cell: np.ndarray) -> np.ndarray:
    """Unit normal of the plane of cell vectors a and b, on the side c
    points to."""
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    return normal if float(np.dot(normal, cell[2])) > 0 else -normal


def vacuum_gap(atoms: Atoms) -> float:
    """Empty space along the surface normal between the top of the
    structure and the bottom of its periodic image (Angstrom)."""
    cell = np.asarray(atoms.cell)
    normal = surface_normal(cell)
    heights = atoms.positions @ normal
    return float(np.dot(cell[2], normal) - (heights.max() - heights.min()))


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniformly random rotation matrix (QR of a Gaussian matrix)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by *angle* about the unit vector *axis* (Rodrigues)."""
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    rotation: np.ndarray = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return rotation


def _orient(
    relative: np.ndarray,
    normal: np.ndarray,
    orientation: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """The molecule's positions about its centroid, rotated."""
    if orientation == "random":
        rotated: np.ndarray = relative @ _rotation(rng).T
        return rotated
    # flat: the direction of least spread (the normal of a planar
    # molecule's plane) onto the surface normal, then a random turn about
    # it and a random side down.
    _, vectors = np.linalg.eigh(relative.T @ relative)
    least = vectors[:, 0]
    axis = np.cross(least, normal)
    if np.linalg.norm(axis) < 1e-8:
        align = np.eye(3) if np.dot(least, normal) > 0 else -np.eye(3)
    else:
        axis /= np.linalg.norm(axis)
        angle = float(np.arccos(np.clip(np.dot(least, normal), -1.0, 1.0)))
        align = _about(axis, angle)
    turn = _about(normal, float(rng.uniform(0, 2 * np.pi)))
    flip = np.eye(3) if rng.random() < 0.5 else _about(_in_plane(normal), np.pi)
    turned: np.ndarray = relative @ (flip @ turn @ align).T
    return turned


def _in_plane(normal: np.ndarray) -> np.ndarray:
    trial = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(trial, normal)) > 0.9:
        trial = np.array([0.0, 1.0, 0.0])
    vector = trial - np.dot(trial, normal) * normal
    unit: np.ndarray = vector / np.linalg.norm(vector)
    return unit


def _in_plane_distances(
    a: np.ndarray, b: np.ndarray, cell: np.ndarray, normal: np.ndarray
) -> np.ndarray:
    """Minimum-image distances between *a* and *b* projected onto the
    surface plane (periodic along a and b only)."""
    flat = np.eye(3) - np.outer(normal, normal)
    distances: np.ndarray = get_distances(
        a @ flat, b @ flat, cell=cell, pbc=[True, True, False]
    )[1]
    return distances


def place_adsorbate(
    slab: Atoms,
    molecule: Atoms,
    rng: np.random.Generator,
    *,
    height: float = 2.0,
    orientation: str = "random",
    collision_tolerance: float = 1.6,
    min_vacuum: float = 10.0,
    max_tries: int = 50,
    surface_top: float | None = None,
) -> Atoms | None:
    """*slab* with one *molecule* added on top, or None if no placement
    within *max_tries* clears *collision_tolerance*, or if *slab* has less
    than MIN_SLAB_GAP of vacuum (a bulk cell). With *surface_top* (the
    height of the surface along the normal), only first-layer placements
    count: the molecule's lowest atom no more than height + 0.5 Å above
    it, so it lies on the surface rather than on a molecule already
    there. If the vacuum above the new
    top is under *min_vacuum*, the third cell vector is lengthened to give
    *min_vacuum* (the atoms don't move). The molecule's atoms are appended
    after the slab's; the slab's info, pbc and constraints are kept."""
    if orientation not in ORIENTATIONS:
        raise ValueError(
            f"orientation must be one of {list(ORIENTATIONS)}, got {orientation!r}."
        )
    if vacuum_gap(slab) < MIN_SLAB_GAP:
        return None
    cell = np.asarray(slab.cell)
    normal = surface_normal(cell)
    positions = slab.positions
    slab_heights = positions @ normal
    relative = molecule.positions - molecule.positions.mean(axis=0)
    pbc = [True, True, False]
    for _ in range(max_tries):
        oriented = _orient(relative, normal, orientation, rng)
        u, v = rng.random(2)
        point = u * cell[0] + v * cell[1]
        candidate = oriented + point - np.dot(point, normal) * normal
        under = _in_plane_distances(candidate, positions, cell, normal) < _LATERAL_REACH
        heights = candidate @ normal
        lifts = np.where(
            under, slab_heights[None, :] + height - heights[:, None], -np.inf
        )
        lift = float(lifts.max())
        if not np.isfinite(lift):
            lift = float(slab_heights.max() + height - heights.min())
        candidate = candidate + lift * normal
        if (
            surface_top is not None
            and float((candidate @ normal).min())
            > surface_top + height + _FIRST_LAYER_SLACK
        ):
            continue
        _, to_slab = get_distances(candidate, positions, cell=cell, pbc=pbc)
        if to_slab.min() < collision_tolerance:
            continue
        if _clashes_with_images(candidate, cell, collision_tolerance):
            continue
        return _attach(slab, molecule, candidate, normal, min_vacuum)
    return None


def _clashes_with_images(
    candidate: np.ndarray, cell: np.ndarray, tolerance: float
) -> bool:
    """Whether the molecule comes within *tolerance* of its own images
    one cell over in the surface plane."""
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == j == 0:
                continue
            shift = i * cell[0] + j * cell[1]
            _, distances = get_distances(candidate, candidate + shift)
            if distances.min() < tolerance:
                return True
    return False


def _attach(
    slab: Atoms,
    molecule: Atoms,
    candidate: np.ndarray,
    normal: np.ndarray,
    min_vacuum: float,
) -> Atoms:
    out: Atoms = slab.copy()
    added = Atoms(molecule.get_chemical_symbols(), positions=candidate)
    out.extend(added)
    gap = vacuum_gap(out)
    if gap < min_vacuum:
        cell = np.asarray(out.cell).copy()
        c_normal = float(np.dot(cell[2], normal))
        cell[2] *= (c_normal + min_vacuum - gap) / c_normal
        out.set_cell(cell, scale_atoms=False)
    return out


def add_adsorbates(
    slab: Atoms,
    molecule: Atoms,
    count: int,
    rng: np.random.Generator,
    *,
    first_layer: bool = True,
    surface_elements: list[str] | None = None,
    **kwargs: Any,
) -> Atoms | None:
    """*count* molecules placed one after another (place_adsorbate's
    keyword arguments), or None if one of them finds no place. With
    *first_layer*, each lies on *slab*'s surface, none on another molecule
    or adatom: the surface is the top full layer (utils/slab_layers.py) of
    *surface_elements*, or of all of *slab*'s atoms if None."""
    if first_layer:
        from alomancy.utils.slab_layers import surface_height

        kwargs["surface_top"] = surface_height(
            slab.get_chemical_symbols(),
            slab.positions,
            np.asarray(slab.cell),
            surface_elements,
        )
    out = slab
    for _ in range(count):
        placed = place_adsorbate(out, molecule, rng, **kwargs)
        if placed is None:
            return None
        out = placed
    return out


def copies(symbols: Any, molecule: Counter) -> int:
    """How many whole copies of *molecule* (element -> count) the atoms of
    its elements among *symbols* make up, whether they are still bonded
    or not: a molecule that dissociated on the surface still counts."""
    present = Counter(str(s) for s in symbols)
    return min(present[element] // n for element, n in molecule.items())


def is_fragment(group: Counter, molecule: Counter, fragments: bool) -> bool:
    """Is *group* (element -> count) a copy of *molecule*, or with
    *fragments* any non-empty part of one (C6H5 or Br of a bromobenzene
    whose C-Br bond broke)?"""
    if fragments:
        return bool(group) and all(group[e] <= molecule[e] for e in group)
    return group == molecule


def remove_adsorbate(
    atoms: Atoms,
    molecule: Atoms,
    rng: np.random.Generator,
    fragments: bool = False,
) -> Atoms | None:
    """*atoms* without one copy of *molecule*, picked at random: a
    connected group (ASE's natural cutoffs, x 1.2) of atoms of the molecule's
    elements with exactly its composition, or with *fragments* any part of
    it (is_fragment). None if there is none. The ASE counterpart of EZGA's
    bounded_mutation_remove_molecule."""
    from ase.neighborlist import natural_cutoffs, neighbor_list
    from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
    from scipy.sparse.csgraph import (  # type: ignore[import-untyped]
        connected_components,
    )

    target = Counter(molecule.get_chemical_symbols())
    symbols = np.array(atoms.get_chemical_symbols())
    own = np.flatnonzero(np.isin(symbols, list(target)))
    if own.size == 0:
        return None
    sub = atoms[own]
    # 1.2x: SAGE builds bromobenzene's C-Br at 2.00 Å, past the plain
    # natural cutoffs (1.96 Å).
    i, j = neighbor_list("ij", sub, natural_cutoffs(sub, mult=1.2))
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(sub), len(sub)))
    _, labels = connected_components(graph, directed=False)
    groups = [
        own[labels == label]
        for label in np.unique(labels)
        if is_fragment(Counter(symbols[own[labels == label]]), target, fragments)
    ]
    if not groups:
        return None
    out: Atoms = atoms.copy()
    del out[[int(k) for k in groups[rng.integers(len(groups))]]]
    return out
