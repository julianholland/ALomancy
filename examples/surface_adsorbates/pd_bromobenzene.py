"""Cut Pd surfaces and put bromobenzene molecules on top, locally.

The same steps an active-learning run takes with
examples/configs/committee_mace_ezga_surface_adsorbates.yaml, without DFT
or a model:

1. Cut slabs from fcc Pd, as the surface initialisation does
   (initialization.surface_kwargs): every Miller index up to 1, each slab
   at least 10 Å thick with 15 Å of vacuum, in its smallest cell, the
   central third frozen.
2. Repeat each slab until it is at least 11 Å across, as EZGA does with
   its seeds (ezga_kwargs.structure_selection_kwargs.min_cell_width).
3. Add one or two bromobenzenes on top, as EZGA's adsorbate mutation
   (mutation_add_adsorbate) does: lying flat or in a random orientation,
   2 Å above the surface atoms beneath them, each on the surface (none
   on another molecule).
4. Take a bromobenzene off again (bounded_mutation_remove_molecule).
5. Change the top layer of Pd(111) only, as EZGA does with the slab_layers
   constraint: remove two top-layer atoms and add a Pd adatom, leaving
   the central layers alone.

Writes pd_bromobenzene.xyz (open it with `ase gui pd_bromobenzene.xyz`)
and pd_bromobenzene.png (top and side views). Run from this directory:

    python pd_bromobenzene.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write
from ase.visualize.plot import plot_atoms

from alomancy.initialize.surfaces import build_slabs, resolve_surface_kwargs
from alomancy.structure_generation.ezga.generate_structures import repeat_to_width
from alomancy.utils.adsorbates import (
    add_adsorbates,
    place_adsorbate,
    remove_adsorbate,
)
from alomancy.utils.molecules import build_molecule
from alomancy.utils.slab_layers import layer_mask, surface_height

# In a run the bulk is the DFT-relaxed Materials Project structure; here
# ASE's fcc Pd with the experimental lattice constant.
pd = bulk("Pd", "fcc", a=3.89)
pd.info["dft_input_digest"] = "example"  # links each slab to its bulk

slabs = build_slabs(pd, resolve_surface_kwargs({"enabled": True}))
bromobenzene = build_molecule("smiles-c1ccc(Br)cc1")
rng = np.random.default_rng(803)

structures = []
for slab in slabs:
    wide = repeat_to_width(slab, 11.0)
    print(
        f"Pd({slab.info['miller_index'].replace(' ', '')}): {len(slab)} atoms "
        f"in the smallest cell, {len(wide)} at least 11 Å across"
    )
    for count, orientation in ((1, "flat"), (2, "random"), (2, "flat")):
        # Placed one after another, a first molecule in the middle can
        # leave no room for a second: start again (at most 5 times).
        for _ in range(5):
            covered = add_adsorbates(
                wide, bromobenzene, count, rng, orientation=orientation
            )
            if covered is not None:
                break
        if covered is None:
            print(f"  no room for {count} bromobenzene(s)")
            continue
        covered.info["adsorbates"] = f"{count} bromobenzene, {orientation}"
        structures.append(covered)

# Take one of the two flat bromobenzenes off Pd(100) again.
two = next(
    a
    for a in structures
    if (a.info["miller_index"], a.info["adsorbates"])
    == ("1 0 0", "2 bromobenzene, flat")
)
one_left = remove_adsorbate(two, bromobenzene, rng)
one_left.info["adsorbates"] = "2 bromobenzene, flat, then 1 removed"
structures.append(one_left)

# Pd(111): two vacancies in the top layer, a Pd adatom, a bromobenzene.
# Only the top full layer is touched; the frozen centre and the bottom
# layer stay as they are.
pd111 = repeat_to_width(
    next(s for s in slabs if s.info["miller_index"] == "1 1 1"), 11.0
)
symbols = pd111.get_chemical_symbols()
top_layer = np.flatnonzero(
    layer_mask(symbols, pd111.positions, pd111.cell.array, region="top")
)
centre_before = layer_mask(symbols, pd111.positions, pd111.cell.array, region="centre")
edited = pd111.copy()
del edited[[int(i) for i in rng.choice(top_layer, 2, replace=False)]]
top = surface_height(edited.get_chemical_symbols(), edited.positions, edited.cell.array)
edited = place_adsorbate(edited, Atoms("Pd"), rng, surface_top=top)
for _ in range(5):
    with_molecule = add_adsorbates(
        edited, bromobenzene, 1, rng, orientation="flat", surface_elements=["Pd"]
    )
    if with_molecule is not None:
        break
with_molecule.info["adsorbates"] = "2 vacancies, 1 adatom, 1 bromobenzene"
structures.append(with_molecule)
centre_after = layer_mask(
    with_molecule.get_chemical_symbols(),
    with_molecule.positions,
    with_molecule.cell.array,
    region="centre",
    elements=["Pd"],
)
print(
    f"Pd(111) with a changed top layer: {centre_after.sum()} central Pd atoms, "
    f"as before ({centre_before.sum()})"
)

write("pd_bromobenzene.xyz", structures, format="extxyz")

wanted = [
    ("1 1 1", "1 bromobenzene, flat"),
    ("1 1 0", "2 bromobenzene, random"),
    ("1 0 0", "2 bromobenzene, flat, then 1 removed"),
    ("1 1 1", "2 vacancies, 1 adatom, 1 bromobenzene"),
]
shown = [
    a
    for facet, label in wanted
    for a in structures
    if (a.info["miller_index"], a.info["adsorbates"]) == (facet, label)
]
fig, axes = plt.subplots(2, len(shown), figsize=(4.5 * len(shown), 8.5))
for column, atoms in zip(np.atleast_2d(axes).T, shown, strict=True):
    plot_atoms(atoms, column[0], radii=0.7)
    plot_atoms(atoms, column[1], rotation="-90x", radii=0.7)
    column[0].set_title(
        f"Pd({atoms.info['miller_index'].replace(' ', '')}) + "
        f"{atoms.info['adsorbates']}".replace(", then", ",\nthen").replace(
            "vacancies, ", "vacancies,\n"
        ),
        fontsize=10,
    )
    for ax in column:
        ax.set_axis_off()
fig.tight_layout()
fig.savefig("pd_bromobenzene.png", dpi=100)
plt.close(fig)
print(
    f"Wrote {len(structures)} structures to pd_bromobenzene.xyz and pd_bromobenzene.png"
)
