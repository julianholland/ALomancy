"""EZGA constraints for slabs: which atoms a mutation may touch, or the
model relaxation freezes.

An EZGA constraint is a predicate ``(idx, structure) -> bool``; a mutation
considers only the atoms for which all its constraints hold (EZGA's
``validate``). EZGA's own z predicates don't suit a slab with molecules on
it: ``component_is_in_range`` takes absolute heights, which differ from
seed to seed, and ``component_is_in_top_layers`` groups every atom into
layers, so a molecule on top becomes the top layer. ``slab_layers``
groups only the slab's elements and counts only full layers
(utils/slab_layers.py).

In ``ezga_kwargs``::

    - type: alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove
      species: Pd
      constraints:
        - {type: alomancy.structure_generation.ezga.constraints.slab_layers,
           region: top, elements: [Pd]}
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from alomancy.utils.slab_layers import REGIONS, layer_mask


def slab_layers(
    region: str = "top",
    n: int = 1,
    elements: list[str] | None = None,
    tol: float = 0.5,
    min_fill: float = 0.5,
    invert: bool = False,
) -> Callable[[int, Any], bool]:
    """True for an atom of *elements* (all if None) in *region* of the
    slab: ``"top"`` (the top *n* full layers and any adatom above them),
    ``"bottom"``, ``"outer"`` (both) or ``"centre"`` (the rest). Layers are
    heights along the surface normal within *tol* Å of each other; a layer
    is full with at least *min_fill* of the atoms of the fullest. Once
    removals leave the top layer under *min_fill*, the layer below counts
    as the top one. With *invert*, True for every other atom, of any
    element: ``region: centre, invert: true`` is everything but the
    slab's middle, molecules included."""
    if region not in REGIONS:
        raise ValueError(
            f"slab_layers: region must be one of {list(REGIONS)}, got {region!r}."
        )
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
        raise ValueError(f"slab_layers: n must be a positive integer, got {n!r}.")
    cache: dict[str, Any] = {"key": None, "mask": None}

    def check(idx: int, structure: Any) -> bool:
        apm = structure.AtomPositionManager
        positions = np.asarray(apm.atomPositions, dtype=float)
        # EZGA asks atom by atom: compute the mask once per geometry.
        key = (id(structure), len(positions), float(positions.sum()))
        if cache["key"] != key:
            cache["mask"] = layer_mask(
                [str(label) for label in apm.atomLabelsList],
                positions,
                np.asarray(apm.latticeVectors, dtype=float),
                region=region,
                n=n,
                elements=elements,
                tol=tol,
                min_fill=min_fill,
            )
            cache["key"] = key
        return bool(cache["mask"][idx]) != invert

    return check
