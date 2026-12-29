"""place_adsorbate: a molecule on top of a slab, clear of every atom and of
its own periodic images, the vacuum kept; None when it can't be placed."""

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.constraints import FixAtoms
from ase.geometry import get_distances

from alomancy.utils.adsorbates import (
    add_adsorbates,
    place_adsorbate,
    surface_normal,
    vacuum_gap,
)
from alomancy.utils.molecules import build_molecule

_BROMOBENZENE = "smiles-c1ccc(Br)cc1"


def _pd_slab(size=4):
    slab = fcc111("Pd", (size, size, 4), vacuum=7.5, a=3.89)
    slab.pbc = (True, True, False)
    slab.set_constraint(FixAtoms(indices=range(size * size)))
    slab.info["domain"] = "surface"
    return slab


def _split(atoms, n_slab):
    return atoms.positions[:n_slab], atoms.positions[n_slab:]


@pytest.mark.unit
@pytest.mark.parametrize("orientation", ["random", "flat"])
def test_bromobenzene_goes_on_top_clear_of_the_slab(orientation):
    slab = _pd_slab()
    molecule = build_molecule(_BROMOBENZENE)
    rng = np.random.default_rng(0)
    for _ in range(10):
        out = place_adsorbate(slab, molecule, rng, orientation=orientation)
        assert out is not None
        assert len(out) == len(slab) + 12
        assert out.get_chemical_symbols()[: len(slab)] == slab.get_chemical_symbols()
        pd, added = _split(out, len(slab))
        np.testing.assert_allclose(pd, slab.positions)
        assert added[:, 2].min() >= slab.positions[:, 2].max() + 2.0 - 1e-6
        _, d = get_distances(added, pd, cell=out.cell, pbc=out.pbc)
        assert d.min() >= 1.6
        # the slab's own settings are kept
        assert list(out.pbc) == [True, True, False]
        assert out.constraints[0].index.tolist() == list(range(16))
        assert out.info["domain"] == "surface"


@pytest.mark.unit
def test_flat_puts_a_planar_molecule_parallel_to_the_surface():
    slab = _pd_slab()
    out = place_adsorbate(
        slab,
        build_molecule("smiles-c1ccccc1"),
        np.random.default_rng(1),
        orientation="flat",
    )
    _, benzene = _split(out, len(slab))
    carbons = benzene[np.array(out.get_chemical_symbols()[len(slab) :]) == "C"]
    assert np.ptp(carbons[:, 2]) < 0.1


@pytest.mark.unit
def test_the_same_rng_seed_places_the_same_way():
    slab, molecule = _pd_slab(), build_molecule(_BROMOBENZENE)
    a = place_adsorbate(slab, molecule, np.random.default_rng(7))
    b = place_adsorbate(slab, molecule, np.random.default_rng(7))
    np.testing.assert_allclose(a.positions, b.positions)


@pytest.mark.unit
def test_the_cell_grows_to_keep_the_vacuum_and_the_atoms_stay():
    slab = _pd_slab()
    # stacked: three don't fit side by side in this cell
    out = add_adsorbates(
        slab,
        build_molecule(_BROMOBENZENE),
        3,
        np.random.default_rng(3),
        first_layer=False,
        min_vacuum=12.0,
    )
    assert out is not None
    assert out.get_chemical_formula() == "C18H15Br3Pd64"
    assert vacuum_gap(out) >= 12.0 - 1e-6
    np.testing.assert_allclose(out.positions[: len(slab)], slab.positions)
    np.testing.assert_allclose(out.cell[:2], slab.cell[:2])


@pytest.mark.unit
def test_a_cell_too_small_for_the_molecule_gives_none():
    """A 1x1 Pd(111) cell is 2.75 Å across: bromobenzene would overlap its
    own periodic images."""
    slab = fcc111("Pd", (1, 1, 4), vacuum=7.5, a=3.89)
    slab.pbc = (True, True, False)
    assert (
        place_adsorbate(slab, build_molecule(_BROMOBENZENE), np.random.default_rng(0))
        is None
    )


@pytest.mark.unit
def test_a_bulk_cell_gets_no_molecule():
    pd = bulk("Pd", "fcc", a=3.89, cubic=True).repeat((3, 3, 3))
    assert (
        place_adsorbate(pd, build_molecule("smiles-C"), np.random.default_rng(0))
        is None
    )


@pytest.mark.unit
def test_an_unknown_orientation_raises():
    with pytest.raises(ValueError, match="orientation"):
        place_adsorbate(
            _pd_slab(),
            build_molecule("smiles-C"),
            np.random.default_rng(0),
            orientation="up",
        )


@pytest.mark.unit
def test_the_normal_points_to_the_vacuum_side():
    slab = _pd_slab()
    np.testing.assert_allclose(surface_normal(np.asarray(slab.cell)), [0, 0, 1])
    assert vacuum_gap(slab) == pytest.approx(15.0)


@pytest.mark.unit
def test_first_layer_molecules_lie_on_the_surface_not_on_each_other():
    slab = _pd_slab()
    top = slab.positions[:, 2].max()
    out = add_adsorbates(
        slab,
        build_molecule("smiles-c1ccccc1"),
        2,
        np.random.default_rng(5),
        max_tries=200,
    )
    assert out is not None
    added = out.positions[len(slab) :].reshape(2, 12, 3)
    for molecule in added:
        assert molecule[:, 2].min() <= top + 2.0 + 0.5 + 1e-6


@pytest.mark.unit
def test_remove_adsorbate_takes_one_whole_molecule_off():
    from alomancy.utils.adsorbates import remove_adsorbate

    slab = _pd_slab()
    bromobenzene = build_molecule(_BROMOBENZENE)
    covered = add_adsorbates(
        slab, bromobenzene, 2, np.random.default_rng(1), first_layer=False
    )
    out = remove_adsorbate(covered, bromobenzene, np.random.default_rng(0))
    assert out.get_chemical_formula() == "C6H5BrPd64"
    np.testing.assert_allclose(out.positions[:64], slab.positions)
    assert remove_adsorbate(slab, bromobenzene, np.random.default_rng(0)) is None
    assert (
        remove_adsorbate(covered, build_molecule("smiles-C"), np.random.default_rng(0))
        is None
    )


def _broken_and_intact_bromobenzene():
    """5x5 Pd(111) with two flat bromobenzenes, the C-Br bond of the first
    stretched to 3.5 Å along the surface, as MACE-MP relaxes one of them
    (C6H5 and Br left apart)."""
    slab = _pd_slab(5)
    covered = next(
        a
        for seed in range(20)
        if (
            a := add_adsorbates(
                slab,
                build_molecule(_BROMOBENZENE),
                2,
                np.random.default_rng(seed),
                orientation="flat",
            )
        )
        is not None
    )
    symbols = np.array(covered.get_chemical_symbols())
    br = int(np.flatnonzero(symbols == "Br")[0])
    first_c = np.flatnonzero(symbols == "C")[:6]
    c = first_c[np.argmin(covered.get_distances(br, first_c, mic=True))]
    bond = covered.get_distance(c, br, mic=True, vector=True)
    bond[2] = 0.0
    covered.positions[br] = covered.positions[c] + 3.5 * bond / np.linalg.norm(bond)
    return covered, len(slab)


@pytest.mark.unit
def test_a_dissociated_molecule_still_counts_as_a_copy():
    from alomancy.utils.adsorbates import copies
    from alomancy.utils.molecules import molecule_symbols

    covered, _ = _broken_and_intact_bromobenzene()
    bromobenzene = molecule_symbols(_BROMOBENZENE)
    assert copies(covered.get_chemical_symbols(), bromobenzene) == 2
    assert copies(covered.get_chemical_symbols()[:-1], bromobenzene) == 1
    assert copies(["Pd"] * 10, bromobenzene) == 0


@pytest.mark.unit
def test_only_fragments_mode_removes_the_pieces_of_a_dissociated_molecule():
    from alomancy.utils.adsorbates import remove_adsorbate

    covered, _ = _broken_and_intact_bromobenzene()
    bromobenzene = build_molecule(_BROMOBENZENE)
    whole = {
        remove_adsorbate(
            covered, bromobenzene, np.random.default_rng(k)
        ).get_chemical_formula()
        for k in range(10)
    }
    assert whole == {"C6H5BrPd100"}  # only the intact one
    pieces = {
        remove_adsorbate(
            covered, bromobenzene, np.random.default_rng(k), fragments=True
        ).get_chemical_formula()
        for k in range(30)
    }
    # the intact molecule, the phenyl or the Br
    assert pieces == {"C6H5BrPd100", "C6H5Br2Pd100", "C12H10BrPd100"}
