"""Tests for singles_dimers_trimers initialization functions."""

import numpy as np
import pytest
from ase.data import atomic_numbers, chemical_symbols, covalent_radii, vdw_radii

# Elements up to Rn that ASE has no van der Waals radius for (NaN).
NO_VDW_RADIUS = [
    chemical_symbols[z] for z in range(1, 87) if not np.isfinite(vdw_radii[z])
]


@pytest.mark.unit
class TestCreateSingleAtomsList:
    @pytest.mark.unit
    def test_returns_list_of_one(self):
        from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

        result = create_single_atoms_list("H")
        assert len(result) == 1

    @pytest.mark.unit
    def test_config_type_is_isolated_atom(self):
        from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

        result = create_single_atoms_list("H")
        assert result[0].info["config_type"] == "IsolatedAtom"

    @pytest.mark.unit
    def test_correct_element(self):
        from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

        result = create_single_atoms_list("O")
        assert result[0].get_chemical_symbols() == ["O"]

    @pytest.mark.unit
    def test_cell_is_large_enough_to_isolate_the_atom(self):
        """At least 15 Angstrom: 3 x the vdW radius alone (about 5 Angstrom)
        left a QE atom interacting with its periodic images."""
        from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

        assert create_single_atoms_list("H")[0].cell[0][0] == pytest.approx(15.0)
        # Larger atoms keep 3 x their vdW radius when that is bigger.
        big = vdw_radii[atomic_numbers["Cs"]] * 3
        expected = max(big, 15.0)
        assert create_single_atoms_list("Cs")[0].cell[0][0] == pytest.approx(expected)

    @pytest.mark.unit
    @pytest.mark.parametrize("break_symmetry", [True, False])
    @pytest.mark.parametrize("element", NO_VDW_RADIUS)
    def test_box_is_finite_for_elements_without_a_vdw_radius(
        self, element, break_symmetry
    ):
        """ASE's vdW radius is NaN for these elements, and max(nan, 15.0) is
        nan: the isolated atom went to DFT with a NaN cell (found preparing
        a Rh run)."""
        from alomancy.initialize.singles_dimers_trimers import (
            MIN_ISOLATED_ATOM_BOX,
            create_single_atoms_list,
        )

        lengths = create_single_atoms_list(element, break_symmetry)[0].cell.lengths()
        assert np.all(np.isfinite(lengths))
        assert np.all(lengths >= MIN_ISOLATED_ATOM_BOX)

    @pytest.mark.unit
    def test_the_missing_radii_cover_the_elements_seen_failing(self):
        """The parametrised list above is not empty by accident."""
        assert {"Rh", "Fe", "W", "Ir", "La"} <= set(NO_VDW_RADIUS)

    @pytest.mark.unit
    @pytest.mark.parametrize("element", ["C", "O"])
    def test_elements_with_a_vdw_radius_keep_their_box(self, element):
        """The fallback changes nothing where ASE has a radius."""
        from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

        broken = create_single_atoms_list(element, break_symmetry=True)[0]
        cube = create_single_atoms_list(element, break_symmetry=False)[0]
        assert broken.cell.lengths() == pytest.approx([15.0, 16.0, 17.0])
        assert cube.cell.lengths() == pytest.approx([15.0, 15.0, 15.0])

    @pytest.mark.unit
    def test_vdw_radii_with_fallback(self):
        """ASE's radius where it has one, 1.5 x the covalent radius where
        it is NaN."""
        from alomancy.utils.clean_structures import vdw_radii_with_fallback

        c, rh = atomic_numbers["C"], atomic_numbers["Rh"]
        radii = vdw_radii_with_fallback([c, rh])
        assert radii[0] == pytest.approx(vdw_radii[c])
        assert radii[1] == pytest.approx(1.5 * covalent_radii[rh])

    @pytest.mark.unit
    def test_needs_relaxation_false(self):
        from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

        result = create_single_atoms_list("H")
        assert result[0].info["needs_relaxation"] is False

    @pytest.mark.unit
    def test_different_elements(self):
        from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

        for elem in ["C", "N", "O", "Na"]:
            result = create_single_atoms_list(elem)
            assert result[0].get_chemical_symbols() == [elem]


@pytest.mark.unit
class TestCreateDimerAtomsList:
    @pytest.mark.unit
    def test_returns_correct_count(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "O", 5)
        assert len(result) == 5

    @pytest.mark.unit
    def test_zero_dimers_returns_empty(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "O", 0)
        assert result == []

    @pytest.mark.unit
    def test_config_type(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "H", 3)
        assert all(a.info["config_type"] == "init_dimer" for a in result)

    @pytest.mark.unit
    def test_two_atoms_per_dimer(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "O", 4)
        assert all(len(a) == 2 for a in result)

    @pytest.mark.unit
    def test_correct_element_symbols(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "O", 4)
        for a in result:
            syms = sorted(a.get_chemical_symbols())
            assert syms == ["H", "O"]

    @pytest.mark.unit
    def test_distances_span_range(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "H", 10)
        distances = [a.get_distance(0, 1) for a in result]
        assert min(distances) < max(distances)

    @pytest.mark.unit
    def test_distance_stored_in_info(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "O", 3)
        assert all("distance" in a.info for a in result)

    @pytest.mark.unit
    def test_homonuclear_dimer(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("C", "C", 5)
        assert len(result) == 5
        for a in result:
            assert all(s == "C" for s in a.get_chemical_symbols())

    @pytest.mark.unit
    def test_needs_relaxation_false(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("H", "H", 3)
        assert all(a.info["needs_relaxation"] is False for a in result)

    @pytest.mark.unit
    def test_single_dimer(self):
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        result = create_dimer_atoms_list("N", "O", 1)
        assert len(result) == 1
        assert result[0].get_chemical_symbols() in [["N", "O"], ["O", "N"]]

    @pytest.mark.unit
    def test_distances_follow_the_covalent_radii(self):
        """0.5-2.0 x the covalent radii sum by default: Pt-Pt starts at 1.36
        Angstrom, not the 0.70 of the former 0.2 x vdW (overlapping PAW
        spheres, forces above 100 eV/Angstrom, failed SCFs)."""
        from alomancy.initialize.singles_dimers_trimers import create_dimer_atoms_list

        pair = 2 * covalent_radii[atomic_numbers["Pt"]]
        result = create_dimer_atoms_list("Pt", "Pt", 10)
        distances = [a.get_distance(0, 1) for a in result]
        assert min(distances) == pytest.approx(0.5 * pair)
        assert max(distances) == pytest.approx(2.0 * pair)
        assert min(distances) > 1.3

    @pytest.mark.unit
    def test_distance_range_override(self):
        from alomancy.initialize.singles_dimers_trimers import (
            create_dimer_atoms_list,
            create_trimer_atoms_list,
        )

        pair = 2 * covalent_radii[atomic_numbers["Pt"]]
        result = create_dimer_atoms_list("Pt", "Pt", 3, distance_range=[0.8, 1.5])
        distances = [a.get_distance(0, 1) for a in result]
        assert min(distances) == pytest.approx(0.8 * pair)
        assert max(distances) == pytest.approx(1.5 * pair)
        trimers = create_trimer_atoms_list(
            "Pt", "Pt", "Pt", 5, distance_range=[0.8, 1.5]
        )
        shortest = min(
            min(t.get_distance(i, j) for i in range(3) for j in range(i + 1, 3))
            for t in trimers
        )
        assert shortest >= 0.8 * pair - 1e-9


@pytest.mark.unit
class TestCreateTrimerAtomsList:
    @pytest.mark.unit
    def test_returns_atoms_with_three_per_trimer(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("H", "O", "H", 10)
        assert all(len(a) == 3 for a in result)

    @pytest.mark.unit
    def test_zero_trimers_returns_empty(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("H", "O", "H", 0)
        assert result == []

    @pytest.mark.unit
    def test_one_trimer_returns_empty(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("H", "O", "H", 1)
        assert result == []

    @pytest.mark.unit
    def test_config_type(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("H", "O", "H", 10)
        assert all(a.info["config_type"] == "init_trimer" for a in result)

    @pytest.mark.unit
    def test_needs_relaxation_false(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("H", "O", "H", 10)
        assert all(a.info["needs_relaxation"] is False for a in result)

    @pytest.mark.unit
    def test_deformation_info_stored(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("H", "O", "H", 10)
        assert all("deformation" in a.info for a in result)

    @pytest.mark.unit
    def test_exact_count(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        for n in [5, 10, 20, 50]:
            result = create_trimer_atoms_list("H", "O", "O", n)
            assert len(result) == n, f"Expected {n}, got {len(result)}"

    @pytest.mark.unit
    def test_two_atom_count(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("H", "H", "H", 2)
        assert len(result) == 2

    @pytest.mark.unit
    def test_homonuclear_trimer(self):
        from alomancy.initialize.singles_dimers_trimers import create_trimer_atoms_list

        result = create_trimer_atoms_list("C", "C", "C", 5)
        for a in result:
            assert all(s == "C" for s in a.get_chemical_symbols())
