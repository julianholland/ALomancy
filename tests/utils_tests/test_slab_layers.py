"""The layers of a slab (utils/slab_layers.py) and the EZGA constraint on
them (structure_generation/ezga/constraints.py): molecules and adatoms
never shift which layer is the top one."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from alomancy.structure_generation.ezga.constraints import slab_layers
from alomancy.utils.adsorbates import add_adsorbates, place_adsorbate
from alomancy.utils.molecules import build_molecule
from alomancy.utils.slab_layers import full_layers, layer_mask, surface_height


def _covered_slab():
    """5-layer 4x4 Pd(111) (80 atoms), a bromobenzene and a Pd adatom on
    top."""
    slab = fcc111("Pd", (4, 4, 5), vacuum=7.5, a=3.89)
    slab.pbc = (True, True, False)
    rng = np.random.default_rng(0)
    top = slab.positions[:, 2].max()
    slab = add_adsorbates(slab, build_molecule("smiles-c1ccc(Br)cc1"), 1, rng)
    return place_adsorbate(slab, Atoms("Pd"), rng, surface_top=top), top


def _mask(atoms, region, **kwargs):
    return layer_mask(
        atoms.get_chemical_symbols(),
        atoms.positions,
        atoms.cell.array,
        region=region,
        elements=["Pd"],
        **kwargs,
    )


@pytest.mark.unit
def test_full_layers_leave_out_sparse_ones():
    heights = [0.0] * 16 + [2.2] * 16 + [4.4] * 3
    np.testing.assert_allclose(full_layers(np.array(heights)), [0.0, 2.2])


@pytest.mark.unit
def test_regions_of_a_covered_slab():
    atoms, top = _covered_slab()
    z = atoms.positions[:, 2]
    symbols = np.array(atoms.get_chemical_symbols())
    top_mask = _mask(atoms, "top")
    # the 16 atoms of the top layer and the adatom; never the molecule
    assert top_mask.sum() == 17
    assert set(symbols[top_mask]) == {"Pd"}
    assert z[top_mask].min() == pytest.approx(top)
    assert _mask(atoms, "bottom").sum() == 16
    assert _mask(atoms, "outer").sum() == 33
    assert _mask(atoms, "centre").sum() == 48
    assert _mask(atoms, "top", n=2).sum() == 33
    assert surface_height(
        atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array, ["Pd"]
    ) == pytest.approx(top)


@pytest.mark.unit
def test_a_mostly_removed_top_layer_hands_over_to_the_one_below():
    slab = fcc111("Pd", (4, 4, 5), vacuum=7.5, a=3.89)
    top = slab.positions[:, 2].max()
    del slab[[i for i, z in enumerate(slab.positions[:, 2]) if z > top - 0.1][:10]]
    # 6 of 16 atoms left on top: below half the fullest layer
    mask = _mask(slab, "top")
    assert mask.sum() == 6 + 16


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "match"), [({"region": "middle"}, "region"), ({"n": 0}, "n must")]
)
def test_bad_settings_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        slab_layers(**kwargs)


@pytest.mark.unit
def test_the_ezga_constraint_follows_the_structure_it_is_asked_about():
    from sage_lib.partition.Partition import Partition

    atoms, _ = _covered_slab()
    partition = Partition()
    partition.add_ase(atoms)
    [container] = partition.containers
    n = container.AtomPositionManager.atomCount
    centre = slab_layers("centre", elements=["Pd"])
    not_centre = slab_layers("centre", elements=["Pd"], invert=True)
    selected = [i for i in range(n) if centre(i, container)]
    assert len(selected) == 48
    assert all(not_centre(i, container) != (i in selected) for i in range(n))
    # a changed geometry is measured again, not read from the cache
    container.AtomPositionManager.remove_atom(selected[:16])
    assert sum(centre(i, container) for i in range(n - 16)) == 32
