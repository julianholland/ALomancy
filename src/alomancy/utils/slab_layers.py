"""The atomic layers of a slab, along its surface normal.

Heights along the normal of the a-b plane (utils/adsorbates.py
surface_normal) of the atoms of the slab's own elements are grouped into
layers: sorted, a gap above *tol* starts a new layer. Only full layers
count, those with at least *min_fill* of the atoms of the fullest one, so
adatoms and a half-empty top layer don't shift which layer is "first",
and molecules on top are left out by naming the slab's elements.

A region is then:

- ``"top"`` / ``"bottom"``: the outermost *n* full layers on that side
  and everything of those elements beyond them (adatoms);
- ``"outer"``: both;
- ``"centre"``: the rest, the slab's middle.

Used by the EZGA constraint slab_layers
(structure_generation/ezga/constraints.py) and by
examples/surface_adsorbates/pd_bromobenzene.py.
"""

import numpy as np

from alomancy.utils.adsorbates import surface_normal

REGIONS = ("top", "bottom", "outer", "centre")


def full_layers(
    heights: np.ndarray, tol: float = 0.5, min_fill: float = 0.5
) -> np.ndarray:
    """Mean height of each full layer of *heights*, ascending."""
    values = np.sort(np.asarray(heights, dtype=float))
    if values.size == 0:
        return values
    groups: list[list[float]] = [[float(values[0])]]
    for value in values[1:]:
        if value - groups[-1][-1] > tol:
            groups.append([])
        groups[-1].append(float(value))
    largest = max(len(g) for g in groups)
    return np.array([np.mean(g) for g in groups if len(g) >= min_fill * largest])


def layer_mask(
    symbols: list[str],
    positions: np.ndarray,
    cell: np.ndarray,
    *,
    region: str = "top",
    n: int = 1,
    elements: list[str] | None = None,
    tol: float = 0.5,
    min_fill: float = 0.5,
) -> np.ndarray:
    """Boolean per atom: in *region* of the slab made of *elements* (all
    atoms if None). Atoms of other elements are never in it."""
    if region not in REGIONS:
        raise ValueError(f"region must be one of {list(REGIONS)}, got {region!r}.")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n!r}.")
    own = (
        np.ones(len(symbols), dtype=bool)
        if elements is None
        else np.isin(np.asarray(symbols), elements)
    )
    heights = np.asarray(positions, dtype=float) @ surface_normal(np.asarray(cell))
    layers = full_layers(heights[own], tol, min_fill)
    if layers.size == 0:
        return np.zeros(len(symbols), dtype=bool)
    k = min(n, layers.size)
    top = heights >= layers[-k] - tol
    bottom = heights <= layers[k - 1] + tol
    selected = {
        "top": top,
        "bottom": bottom,
        "outer": top | bottom,
        "centre": ~(top | bottom),
    }[region]
    return np.asarray(own & selected)


def surface_height(
    symbols: list[str],
    positions: np.ndarray,
    cell: np.ndarray,
    elements: list[str] | None = None,
    tol: float = 0.5,
    min_fill: float = 0.5,
) -> float | None:
    """Height of the top full layer of *elements* (None without any)."""
    own = (
        np.ones(len(symbols), dtype=bool)
        if elements is None
        else np.isin(np.asarray(symbols), elements)
    )
    heights = np.asarray(positions, dtype=float) @ surface_normal(np.asarray(cell))
    layers = full_layers(heights[own], tol, min_fill)
    return float(layers[-1]) if layers.size else None
