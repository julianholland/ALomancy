"""Tests for GlobalDatabase class."""

import numpy as np
import pytest
from ase import Atoms

from alomancy.database.global_database import GlobalDatabase

# ---------------------------------------------------------------------------
# Helper function (copied from conftest for use in this test module)
# ---------------------------------------------------------------------------


def make_atoms(
    symbols: list,
    config_type=None,
    ref_energy=None,
    ref_forces=None,
    ref_stresses=None,
    needs_relaxation=False,
    cell=10.0,
):
    """Create a test Atoms object with optional metadata."""
    n = len(symbols)
    positions = np.eye(n, 3) * 2.0
    atoms = Atoms(symbols=symbols, positions=positions, cell=[cell] * 3, pbc=True)
    if config_type is not None:
        atoms.info["config_type"] = config_type
    if ref_energy is not None:
        atoms.info["REF_energy"] = ref_energy
    if ref_forces is not None:
        atoms.arrays["REF_forces"] = np.array(ref_forces)
    if ref_stresses is not None:
        atoms.info["REF_stresses"] = np.array(ref_stresses)
    if needs_relaxation:
        atoms.info["needs_relaxation"] = True
    return atoms


# ---------------------------------------------------------------------------
# Test Classes
# ---------------------------------------------------------------------------


class TestAddStructures:
    """Tests for add_structures method with deduplication logic."""

    @pytest.mark.unit
    def test_dedup_isolated_atom(self, tmp_path):
        """Add same IsolatedAtom H twice, assert db.size == 1."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, h_atom.copy()])
        assert db.size == 1

    @pytest.mark.unit
    def test_dedup_init_mp(self, tmp_path):
        """Add same formula init_MP twice, assert size == 1."""
        a1 = make_atoms(["Na", "Cl"], config_type="init_MP", ref_energy=-5.0)
        a2 = make_atoms(["Na", "Cl"], config_type="init_MP", ref_energy=-5.1)
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a1, a2])
        assert db.size == 1

    @pytest.mark.unit
    def test_no_dedup_init_dimer(self, tmp_path):
        """Two dimers with same formula are both added (count-based, not exact dedup)."""
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2_dimer, h2_dimer.copy()])
        assert db.size == 2

    @pytest.mark.unit
    def test_no_dedup_al_loop(self, tmp_path):
        """al_loop_0 structures always added."""
        h2o_mol = Atoms(
            symbols=["O", "H", "H"],
            positions=[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        h2o_mol.info["config_type"] = "al_loop_0"
        h2o_mol.info["REF_energy"] = -76.0
        h2o_mol.arrays["REF_forces"] = np.zeros((3, 3))

        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2o_mol, h2o_mol.copy()])
        assert db.size == 2

    @pytest.mark.unit
    def test_skip_duplicates_false_adds_all(self, tmp_path):
        """Even IsolatedAtom added twice when skip_duplicates=False."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, h_atom.copy()], skip_duplicates=False)
        assert db.size == 2

    @pytest.mark.unit
    def test_returns_added_count(self, tmp_path):
        """3 structures, 1 IsolatedAtom duplicate -> should add 2."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        o_atom = make_atoms(
            ["O"],
            config_type="IsolatedAtom",
            ref_energy=-432.0,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        count = db.add_structures([h_atom, o_atom, h_atom.copy()])
        assert count == 2

    @pytest.mark.unit
    def test_ref_forces_round_trip(self, tmp_path):
        """REF_forces survive storage and retrieval."""
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2_dimer])
        retrieved = db.get_all_as_atoms()
        assert len(retrieved) == 1
        assert "REF_forces" in retrieved[0].arrays
        np.testing.assert_allclose(
            retrieved[0].arrays["REF_forces"], h2_dimer.arrays["REF_forces"], atol=1e-6
        )

    @pytest.mark.unit
    def test_ref_stresses_round_trip(self, tmp_path):
        """REF_stresses survive storage and retrieval (manual _REF_stresses
        info-key workaround, since AtomPositionManager has no native stress
        slot -- unlike REF_forces, which round-trips via total_force)."""
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
            ref_stresses=[0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2_dimer])
        retrieved = db.get_all_as_atoms()
        assert len(retrieved) == 1
        assert "REF_stresses" in retrieved[0].info
        np.testing.assert_allclose(
            retrieved[0].info["REF_stresses"], h2_dimer.info["REF_stresses"], atol=1e-6
        )

    @pytest.mark.unit
    def test_no_ref_stresses_key_when_absent(self, tmp_path):
        """A structure stored without REF_stresses round-trips with no
        REF_stresses key at all -- not None, not a zero array."""
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2_dimer])
        retrieved = db.get_all_as_atoms()
        assert "REF_stresses" not in retrieved[0].info

    @pytest.mark.unit
    def test_custom_dedup_list(self, tmp_path):
        """When config_types_to_dedup=["init_dimer"], dimers are deduped."""
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures(
            [h2_dimer, h2_dimer.copy()], config_types_to_dedup=["init_dimer"]
        )
        assert db.size == 1


class TestCounting:
    """Tests for counting methods."""

    @pytest.mark.unit
    def test_count_all_by_config_type_and_formula(self, tmp_path):
        """Test detailed counting by config_type and formula."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, h2_dimer, h2_dimer.copy()], skip_duplicates=False)
        counts = db.count_all_by_config_type_and_formula()
        assert counts["IsolatedAtom"]["H"] == 1
        assert counts["init_dimer"]["H2"] == 2

    @pytest.mark.unit
    def test_count_by_config_type(self, tmp_path):
        """Test counting aggregated by config_type only."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        o_atom = make_atoms(
            ["O"],
            config_type="IsolatedAtom",
            ref_energy=-432.0,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, o_atom, h2_dimer], skip_duplicates=False)
        counts = db.count_by_config_type()
        assert counts["IsolatedAtom"] == 2
        assert counts["init_dimer"] == 1

    @pytest.mark.unit
    def test_count_empty_db(self, tmp_path):
        """Test counting on an empty database."""
        db = GlobalDatabase(str(tmp_path / "db"))
        assert db.count_all_by_config_type_and_formula() == {}
        assert db.count_by_config_type() == {}


class TestRetrieval:
    """Tests for retrieval methods."""

    @pytest.mark.unit
    def test_get_structures_by_config_type(self, tmp_path):
        """Test filtering structures by config_type."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        o_atom = make_atoms(
            ["O"],
            config_type="IsolatedAtom",
            ref_energy=-432.0,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, o_atom, h2_dimer], skip_duplicates=False)
        isolated = db.get_structures_by_config_type(["IsolatedAtom"])
        assert len(isolated) == 2
        assert all(a.info.get("config_type") == "IsolatedAtom" for a in isolated)

    @pytest.mark.unit
    def test_get_all_as_atoms(self, tmp_path):
        """Test retrieving all structures as Atoms objects."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, h2_dimer], skip_duplicates=False)
        all_atoms = db.get_all_as_atoms()
        assert len(all_atoms) == 2
        assert all(isinstance(a, Atoms) for a in all_atoms)

    @pytest.mark.unit
    def test_size_property(self, tmp_path):
        """Test the size property increases correctly."""
        h_atom = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        h2o_mol = Atoms(
            symbols=["O", "H", "H"],
            positions=[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        h2o_mol.info["config_type"] = "al_loop_0"
        h2o_mol.info["REF_energy"] = -76.0
        h2o_mol.arrays["REF_forces"] = np.zeros((3, 3))

        db = GlobalDatabase(str(tmp_path / "db"))
        assert db.size == 0
        db.add_structures([h_atom], skip_duplicates=False)
        assert db.size == 1
        db.add_structures([h2_dimer, h2o_mol], skip_duplicates=False)
        assert db.size == 3


class TestIsolatedAtomEnergies:
    """Tests for get_isolated_atom_energies (E0 dict for formation-energy plots)."""

    @pytest.mark.unit
    def test_basic(self, tmp_path):
        h_atom = make_atoms(["H"], config_type="IsolatedAtom", ref_energy=-13.6)
        o_atom = make_atoms(["O"], config_type="IsolatedAtom", ref_energy=-432.1)
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, o_atom], skip_duplicates=False)
        e0 = db.get_isolated_atom_energies()
        assert e0 == {"H": pytest.approx(-13.6), "O": pytest.approx(-432.1)}

    @pytest.mark.unit
    def test_empty_db_returns_empty_dict(self, tmp_path):
        db = GlobalDatabase(str(tmp_path / "db"))
        assert db.get_isolated_atom_energies() == {}

    @pytest.mark.unit
    def test_ignores_non_isolated_atom_config_types(self, tmp_path):
        h_atom = make_atoms(["H"], config_type="IsolatedAtom", ref_energy=-13.6)
        h2_dimer = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, h2_dimer], skip_duplicates=False)
        assert db.get_isolated_atom_energies() == {"H": pytest.approx(-13.6)}


class TestCountByConfigTypeAndFormula:
    """Tests for count_by_config_type_and_formula (single config_type lookup)."""

    @pytest.mark.unit
    def test_returns_per_formula_count(self, tmp_path):
        h2 = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        o2 = make_atoms(
            ["O", "O"],
            config_type="init_dimer",
            ref_energy=-50.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2, h2.copy(), o2], skip_duplicates=False)
        counts = db.count_by_config_type_and_formula("init_dimer")
        assert counts["H2"] == 2
        assert counts["O2"] == 1

    @pytest.mark.unit
    def test_empty_for_missing_config_type(self, tmp_path):
        db = GlobalDatabase(str(tmp_path / "db"))
        assert db.count_by_config_type_and_formula("nonexistent") == {}

    @pytest.mark.unit
    def test_ignores_other_config_types(self, tmp_path):
        h_atom = make_atoms(["H"], config_type="IsolatedAtom", ref_energy=-13.6)
        h2 = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h_atom, h2], skip_duplicates=False)
        counts = db.count_by_config_type_and_formula("IsolatedAtom")
        assert "H2" not in counts
        assert counts.get("H") == 1


class TestPrepareForStorageEdgeCases:
    @pytest.mark.unit
    def test_returns_none_when_no_energy_source(self, tmp_path):
        """Atoms with no REF_energy and no calculator → _prepare_for_storage returns None."""
        atoms = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
        atoms.info["config_type"] = "test"
        assert GlobalDatabase._prepare_for_storage(atoms) is None

    @pytest.mark.unit
    def test_stored_without_forces(self, tmp_path):
        """Atoms with energy but no forces are stored; no crash on retrieval."""
        atoms = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
        atoms.info["config_type"] = "test"
        atoms.info["REF_energy"] = -13.6
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([atoms])
        assert db.size == 1
        retrieved = db.get_all_as_atoms()
        assert retrieved[0].info["REF_energy"] == pytest.approx(-13.6)


class TestSplitTagging:
    """Tests for add_structures(split=...) and get_train/test_atoms."""

    @pytest.mark.unit
    def test_add_with_train_split_tag(self, tmp_path):
        a = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a], split="train", skip_duplicates=False)
        train = db.get_train_atoms()
        assert len(train) == 1
        assert train[0].info.get("split") == "train"

    @pytest.mark.unit
    def test_get_train_excludes_test_split(self, tmp_path):
        h2 = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        o2 = make_atoms(
            ["O", "O"],
            config_type="init_dimer",
            ref_energy=-50.0,
            ref_forces=[[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2], split="train", skip_duplicates=False)
        db.add_structures([o2], split="test", skip_duplicates=False)
        assert len(db.get_train_atoms()) == 1
        assert len(db.get_test_atoms()) == 1

    @pytest.mark.unit
    def test_get_test_atoms_filters_correctly(self, tmp_path):
        a = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        b = make_atoms(
            ["O"],
            config_type="IsolatedAtom",
            ref_energy=-432.0,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a], split="train", skip_duplicates=False)
        db.add_structures([b], split="test", skip_duplicates=False)
        test = db.get_test_atoms()
        assert len(test) == 1
        assert test[0].get_chemical_formula() == "O"

    @pytest.mark.unit
    def test_get_train_atoms_excludes_duplicates_by_default(self, tmp_path):
        a = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        b = make_atoms(
            ["O", "O"],
            config_type="init_dimer",
            ref_energy=-50.0,
            ref_forces=[[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a, b], split="train", skip_duplicates=False)
        # Flag first structure as duplicate
        db.flag_as_duplicates([0])
        assert len(db.get_train_atoms()) == 1
        assert len(db.get_train_atoms(exclude_duplicates=False)) == 2

    @pytest.mark.unit
    def test_untagged_structures_absent_from_split_queries(self, tmp_path):
        a = make_atoms(
            ["H"],
            config_type="IsolatedAtom",
            ref_energy=-13.6,
            ref_forces=[[0.0, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        # Add without split tag
        db.add_structures([a], skip_duplicates=False)
        assert len(db.get_train_atoms()) == 0
        assert len(db.get_test_atoms()) == 0
        assert db.size == 1


class TestGetSplitPartition:
    """Tests for get_split_partition."""

    @pytest.mark.unit
    def test_returns_only_train_split(self, tmp_path):
        h2 = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        o2 = make_atoms(
            ["O", "O"],
            config_type="init_dimer",
            ref_energy=-50.0,
            ref_forces=[[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([h2], split="train", skip_duplicates=False)
        db.add_structures([o2], split="test", skip_duplicates=False)
        train_p = db.get_split_partition("train")
        assert len(train_p) == 1

    @pytest.mark.unit
    def test_empty_when_no_train_structures(self, tmp_path):
        a = make_atoms(["H"], config_type="IsolatedAtom", ref_energy=-13.6)
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a], split="test", skip_duplicates=False)
        train_p = db.get_split_partition("train")
        assert len(train_p) == 0


class TestFlagAsDuplicates:
    """Tests for flag_as_duplicates and the is_duplicate metadata field."""

    @pytest.mark.unit
    def test_flags_specific_container(self, tmp_path):
        a = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        b = make_atoms(
            ["O", "O"],
            config_type="init_dimer",
            ref_energy=-50.0,
            ref_forces=[[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a, b], split="train", skip_duplicates=False)
        db.flag_as_duplicates([0])
        containers = list(db.partition.list_containers())
        assert containers[0].AtomPositionManager.metadata.get("is_duplicate") is True
        assert not containers[1].AtomPositionManager.metadata.get("is_duplicate", False)

    @pytest.mark.unit
    def test_flagged_excluded_from_get_train(self, tmp_path):
        a = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a], split="train", skip_duplicates=False)
        db.flag_as_duplicates([0])
        assert len(db.get_train_atoms()) == 0
        assert len(db.get_train_atoms(exclude_duplicates=False)) == 1


class TestUpdateSplitsPostHoc:
    """Tests for update_splits_post_hoc."""

    @pytest.mark.unit
    def test_tags_matching_structures(self, tmp_path):
        a = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        b = make_atoms(
            ["O", "O"],
            config_type="init_dimer",
            ref_energy=-50.0,
            ref_forces=[[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        # Add without split tags (simulates DB path from initialize_training_set)
        db.add_structures([a, b], skip_duplicates=False)
        n = db.update_splits_post_hoc(train_atoms=[a], test_atoms=[b])
        assert n == 2
        assert len(db.get_train_atoms()) == 1
        assert len(db.get_test_atoms()) == 1

    @pytest.mark.unit
    def test_skips_already_tagged_structures(self, tmp_path):
        a = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a], split="train", skip_duplicates=False)
        # Call again — already tagged, should return 0 updates
        n = db.update_splits_post_hoc(train_atoms=[a], test_atoms=[])
        assert n == 0

    @pytest.mark.unit
    def test_returns_zero_when_no_match(self, tmp_path):
        a = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-31.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        b = make_atoms(
            ["O", "O"],
            config_type="init_dimer",
            ref_energy=-50.0,
            ref_forces=[[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([a], skip_duplicates=False)
        # b not in DB — no match possible
        n = db.update_splits_post_hoc(train_atoms=[b], test_atoms=[])
        assert n == 0


class TestApplyTrainTestSplit:
    """Tests for apply_train_test_split — migrating a DB without split tags."""

    def _make_db(self, tmp_path, n: int) -> GlobalDatabase:
        db = GlobalDatabase(str(tmp_path / "db"))
        for k in range(n):
            a = make_atoms(
                ["H", "H"],
                config_type="high_sd",
                ref_energy=-float(k),
                ref_forces=[[0.0, 0.0, float(k)], [0.0, 0.0, -float(k)]],
            )
            db.add_structures([a], skip_duplicates=False)
        return db

    @pytest.mark.unit
    def test_all_structures_tagged(self, tmp_path):
        """Every container gets a split tag; total equals DB size."""
        db = self._make_db(tmp_path, 10)
        n_train, n_test = db.apply_train_test_split(test_fraction=0.2, seed=42)
        assert n_train + n_test == 10

    @pytest.mark.unit
    def test_test_fraction_honoured(self, tmp_path):
        """Approximately test_fraction of structures end up as test."""
        db = self._make_db(tmp_path, 20)
        n_train, n_test = db.apply_train_test_split(test_fraction=0.1, seed=1)
        # 10% of 20 = 2 → at least 1 test (min=1)
        assert n_test == 2
        assert n_train == 18

    @pytest.mark.unit
    def test_at_least_one_test_structure(self, tmp_path):
        """Even with a tiny fraction the result always has ≥1 test structure."""
        db = self._make_db(tmp_path, 5)
        _, n_test = db.apply_train_test_split(test_fraction=0.01, seed=0)
        assert n_test >= 1

    @pytest.mark.unit
    def test_already_tagged_containers_skipped(self, tmp_path):
        """Containers with an existing split tag are left untouched."""
        db = GlobalDatabase(str(tmp_path / "db"))
        a = make_atoms(
            ["H", "H"],
            config_type="high_sd",
            ref_energy=-1.0,
            ref_forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )
        b = make_atoms(
            ["O", "O"],
            config_type="high_sd",
            ref_energy=-2.0,
            ref_forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )
        db.add_structures([a], split="train", skip_duplicates=False)  # already tagged
        db.add_structures([b], skip_duplicates=False)  # untagged

        n_train, n_test = db.apply_train_test_split(test_fraction=0.5, seed=0)
        # only the untagged b was processed
        assert n_train + n_test == 1

    @pytest.mark.unit
    def test_returns_zero_when_all_already_tagged(self, tmp_path):
        """Returns (0, 0) when every container already has a split tag."""
        db = self._make_db(tmp_path, 3)
        db.apply_train_test_split(test_fraction=0.3, seed=0)
        n_train, n_test = db.apply_train_test_split(test_fraction=0.3, seed=0)
        assert (n_train, n_test) == (0, 0)

    @pytest.mark.unit
    def test_split_is_persistent(self, tmp_path):
        """Tags survive a fresh GlobalDatabase handle (on-disk persistence)."""
        db = GlobalDatabase(str(tmp_path / "db"))
        a = make_atoms(
            ["H", "H"],
            config_type="high_sd",
            ref_energy=-1.0,
            ref_forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )
        db.add_structures([a], skip_duplicates=False)
        db.apply_train_test_split(
            test_fraction=0.0, seed=0
        )  # 0% → all train (min 1 test)

        db2 = GlobalDatabase(str(tmp_path / "db"))
        all_splits = [
            c.AtomPositionManager.metadata.get("split")
            for c in db2.partition.list_containers()
        ]
        assert all(s in ("train", "test") for s in all_splits)

    @pytest.mark.unit
    def test_seeded_split_is_reproducible(self, tmp_path):
        """Same seed produces the same train/test assignment."""
        db1 = self._make_db(tmp_path / "a", 10)
        db2 = self._make_db(tmp_path / "b", 10)
        db1.apply_train_test_split(test_fraction=0.3, seed=99)
        db2.apply_train_test_split(test_fraction=0.3, seed=99)

        splits1 = [
            c.AtomPositionManager.metadata.get("split")
            for c in db1.partition.list_containers()
        ]
        splits2 = [
            c.AtomPositionManager.metadata.get("split")
            for c in db2.partition.list_containers()
        ]
        assert splits1 == splits2

    @pytest.mark.unit
    def test_eligible_config_types_restricts_test_set(self, tmp_path):
        """Structures not in eligible_config_types always go to train; only eligible ones can be test."""
        db = GlobalDatabase(str(tmp_path / "db"))
        # 3 eligible, 2 ineligible (IsolatedAtom)
        for ct in ["high_sd", "high_sd", "init_amorphous"]:
            a = make_atoms(
                ["H", "H"],
                config_type=ct,
                ref_energy=-1.0,
                ref_forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            )
            db.add_structures([a], skip_duplicates=False)
        for _ in range(2):
            a = make_atoms(
                ["H"],
                config_type="IsolatedAtom",
                ref_energy=-0.5,
                ref_forces=[[0.0, 0.0, 0.0]],
            )
            db.add_structures([a], skip_duplicates=False)

        db.apply_train_test_split(
            test_fraction=0.33,
            seed=0,
            eligible_config_types=["high_sd", "init_amorphous"],
        )

        test_atoms = db.get_test_atoms()
        test_config_types = {a.info.get("config_type") for a in test_atoms}
        # IsolatedAtom must never appear in the test set
        assert "IsolatedAtom" not in test_config_types

    @pytest.mark.unit
    def test_ineligible_structures_always_train(self, tmp_path):
        """Every structure whose config_type is not in eligible_config_types is tagged train."""
        db = GlobalDatabase(str(tmp_path / "db"))
        for ct in ["IsolatedAtom", "init_MP", "high_sd"]:
            a = make_atoms(
                ["H", "H"],
                config_type=ct,
                ref_energy=-1.0,
                ref_forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            )
            db.add_structures([a], skip_duplicates=False)

        db.apply_train_test_split(
            test_fraction=0.5,
            seed=0,
            eligible_config_types=["high_sd", "init_amorphous"],
        )

        all_containers = list(db.partition.list_containers())
        for c in all_containers:
            ct = c.AtomPositionManager.metadata.get("config_type")
            split = c.AtomPositionManager.metadata.get("split")
            if ct not in ("high_sd", "init_amorphous"):
                assert split == "train", f"{ct} should be train-only, got {split}"

    @pytest.mark.unit
    def test_no_eligible_structures_all_go_to_train(self, tmp_path):
        """When no untagged structures match eligible_config_types, all go to train, n_test=0."""
        db = GlobalDatabase(str(tmp_path / "db"))
        for _ in range(3):
            a = make_atoms(
                ["H"],
                config_type="IsolatedAtom",
                ref_energy=-0.5,
                ref_forces=[[0.0, 0.0, 0.0]],
            )
            db.add_structures([a], skip_duplicates=False)

        n_train, n_test = db.apply_train_test_split(
            test_fraction=0.3,
            seed=0,
            eligible_config_types=["high_sd"],
        )
        assert n_test == 0
        assert n_train == 3


class TestGlobalDbId:
    """Tests for global_db_id tagging on add_structures and assign_global_db_ids."""

    def _make_atoms(self, energy: float = -1.0) -> "Atoms":
        return make_atoms(
            ["H", "H"],
            config_type="high_sd",
            ref_energy=energy,
            ref_forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )

    @pytest.mark.unit
    def test_id_in_atoms_info(self, tmp_path):
        """global_db_id appears in atoms.info after a round-trip through the DB."""
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([self._make_atoms()], skip_duplicates=False)
        atoms = db.get_all_as_atoms()
        assert "global_db_id" in atoms[0].info
        assert isinstance(atoms[0].info["global_db_id"], int)

    @pytest.mark.unit
    def test_ids_are_sequential_from_zero(self, tmp_path):
        """N structures added in one batch get IDs 0 … N-1."""
        db = GlobalDatabase(str(tmp_path / "db"))
        n = 5
        db.add_structures(
            [self._make_atoms(float(k)) for k in range(n)], skip_duplicates=False
        )
        ids = {a.info["global_db_id"] for a in db.get_all_as_atoms()}
        assert ids == set(range(n))

    @pytest.mark.unit
    def test_ids_unique_across_batches(self, tmp_path):
        """Two separate add_structures calls produce non-overlapping sequential IDs."""
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures(
            [self._make_atoms(0.0), self._make_atoms(1.0)], skip_duplicates=False
        )
        db.add_structures(
            [self._make_atoms(2.0), self._make_atoms(3.0)], skip_duplicates=False
        )
        ids = [a.info["global_db_id"] for a in db.get_all_as_atoms()]
        assert sorted(ids) == [0, 1, 2, 3]

    @pytest.mark.unit
    def test_id_survives_reload(self, tmp_path):
        """IDs persist after reopening the DB from disk."""
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures(
            [self._make_atoms(0.0), self._make_atoms(1.0)], skip_duplicates=False
        )

        db2 = GlobalDatabase(str(tmp_path / "db"))
        ids = {a.info["global_db_id"] for a in db2.get_all_as_atoms()}
        assert ids == {0, 1}

    @pytest.mark.unit
    def test_assign_global_db_ids_backfills(self, tmp_path):
        """assign_global_db_ids tags containers that have no global_db_id."""
        db = GlobalDatabase(str(tmp_path / "db"))
        # Bypass add_structures to simulate a pre-existing DB without IDs

        for k in range(3):
            sr = GlobalDatabase._prepare_for_storage(self._make_atoms(float(k)))
            db.partition.add([sr])

        n = db.assign_global_db_ids()
        assert n == 3
        ids = {a.info["global_db_id"] for a in db.get_all_as_atoms()}
        assert ids == {0, 1, 2}

    @pytest.mark.unit
    def test_assign_global_db_ids_skips_already_tagged(self, tmp_path):
        """Containers that already have global_db_id are left untouched."""
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures(
            [self._make_atoms(0.0), self._make_atoms(1.0)], skip_duplicates=False
        )
        # All containers already tagged by add_structures
        n = db.assign_global_db_ids()
        assert n == 0

    @pytest.mark.unit
    def test_assign_global_db_ids_idempotent(self, tmp_path):
        """Calling assign_global_db_ids twice leaves IDs unchanged on the second call."""
        db = GlobalDatabase(str(tmp_path / "db"))

        for k in range(2):
            sr = GlobalDatabase._prepare_for_storage(self._make_atoms(float(k)))
            db.partition.add([sr])

        db.assign_global_db_ids()
        ids_after_first = [a.info["global_db_id"] for a in db.get_all_as_atoms()]

        n = db.assign_global_db_ids()
        ids_after_second = [a.info["global_db_id"] for a in db.get_all_as_atoms()]

        assert n == 0
        assert ids_after_first == ids_after_second


class TestImportedSources:
    """import_from_database records each source it has read, so a source
    whose structures were all excluded is not re-read on every start."""

    @staticmethod
    def _source(tmp_path, symbols):
        source = GlobalDatabase(str(tmp_path / "old_run"))
        source.add_structures(
            [
                make_atoms(
                    symbols,
                    config_type="init_amorphous",
                    ref_energy=-1.0,
                    ref_forces=np.zeros((len(symbols), 3)),
                )
            ],
            split="train",
            skip_duplicates=False,
        )
        return tmp_path / "old_run"

    @pytest.mark.unit
    def test_fully_excluded_database_is_not_reread(self, tmp_path, monkeypatch):
        import alomancy.database.global_database as gdb

        source = self._source(tmp_path, ["Cu", "Cu"])
        db = GlobalDatabase(str(tmp_path / "db"))
        reads = []
        original = gdb.read_storage

        def counting(path):
            reads.append(path)
            return original(path)

        monkeypatch.setattr(gdb, "read_storage", counting)

        assert db.import_from_database(source, elements=["H"]) == 0
        assert db.import_from_database(source, elements=["H"]) == 0

        assert len(reads) == 1
        assert db.imported_sources[str(source.resolve())]["n_added"] == 0

    @pytest.mark.unit
    def test_structure_markers_from_older_databases_still_count(self, tmp_path):
        """Databases imported before imported_sources.json existed only have
        the per-structure source_database marker."""
        source = self._source(tmp_path, ["H", "H"])
        db = GlobalDatabase(str(tmp_path / "db"))
        assert db.import_from_database(source) == 1
        db._imported_sources_path.unlink()

        assert db.is_imported(str(source.resolve()), "source_database")
        assert db.import_from_database(source) == 0
        assert db.size == 1

    @pytest.mark.unit
    def test_empty_source_raises_and_is_not_recorded(self, tmp_path):
        """A 0-of-0 import (wrong path, or a source whose files were moved
        aside) must stop the run, not be recorded as done and train on
        nothing."""
        GlobalDatabase(str(tmp_path / "old_run"))
        db = GlobalDatabase(str(tmp_path / "db"))
        with pytest.raises(ValueError, match="holds no structures"):
            db.import_from_database(tmp_path / "old_run")
        assert db.imported_sources == {}

    @pytest.mark.unit
    @pytest.mark.slow
    def test_source_open_in_another_process_is_left_untouched(self, tmp_path):
        """Importing from a DB another process holds open (its run still
        going) must not let sage_lib rename that process's live files to
        *.corrupted_*: it raises instead, and the holder's files stay put."""
        import subprocess
        import sys

        source = self._source(tmp_path, ["H", "H"])
        store = source / "hybrid_local"
        before = {p.name: p.stat().st_ino for p in store.iterdir()}
        holder = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "from alomancy.database.global_database import GlobalDatabase\n"
                f"db = GlobalDatabase({str(source)!r})\n"
                "print('open', flush=True)\n"
                "sys.stdin.read()\n",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "open"
            db = GlobalDatabase(str(tmp_path / "db"))
            with pytest.raises(ValueError, match="open in another process"):
                db.import_from_database(source)
            after = {p.name: p.stat().st_ino for p in store.iterdir()}
            assert not [n for n in after if ".corrupted_" in n]
            for name in ("db_index.sqlite", "db_objects.h5"):
                assert after[name] == before[name]
            assert db.imported_sources == {}
        finally:
            holder.communicate("", timeout=30)

    @pytest.mark.unit
    def test_clear_forgets_imported_sources(self, tmp_path):
        db = GlobalDatabase(str(tmp_path / "db"))
        db.record_import("some-source", 0)
        db.clear()
        assert db.imported_sources == {}


def _hold_database(db_path):
    """A subprocess holding the database at *db_path* open read-write, as a
    running run does; send it "" on stdin to close it."""
    import subprocess
    import sys

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from alomancy.database.global_database import GlobalDatabase\n"
            f"db = GlobalDatabase({str(db_path)!r})\n"
            "print('open', flush=True)\n"
            "sys.stdin.read()\n",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "open"
    return holder


class TestReadOnlyOpen:
    """GlobalDatabase(read_only=True) is for readers of another process's
    run (replot, report, the migration's probe): it never changes the
    database on disk."""

    @staticmethod
    def _db_with_one(path):
        db = GlobalDatabase(str(path))
        db.add_structures([_c_atoms(-1.0)], split="train")
        db.partition.close()

    @pytest.mark.unit
    def test_reads_without_writing(self, tmp_path):
        self._db_with_one(tmp_path / "db")
        db = GlobalDatabase(str(tmp_path / "db"), read_only=True)
        assert len(db.get_train_atoms()) == 1
        with pytest.raises(RuntimeError, match="opened read-only"):
            db.add_structures([_c_atoms(-2.0)], split="train")
        assert _on_disk_count(tmp_path / "db") == 1

    @pytest.mark.unit
    def test_missing_database_is_not_created(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No ALomancy database"):
            GlobalDatabase(str(tmp_path / "nowhere"), read_only=True)
        assert not (tmp_path / "nowhere").exists()

    @pytest.mark.unit
    @pytest.mark.slow
    def test_held_database_raises_and_is_left_untouched(self, tmp_path):
        from alomancy.database.global_database import DatabaseInUseError

        self._db_with_one(tmp_path / "db")
        store = tmp_path / "db" / "hybrid_local"
        before = {p.name: p.stat().st_ino for p in store.iterdir()}
        holder = _hold_database(tmp_path / "db")
        try:
            with pytest.raises(DatabaseInUseError, match="open in another process"):
                GlobalDatabase(str(tmp_path / "db"), read_only=True)
            after = {p.name: p.stat().st_ino for p in store.iterdir()}
            assert not [n for n in after if ".corrupted_" in n]
            for name in ("db_index.sqlite", "db_objects.h5"):
                assert after[name] == before[name]
        finally:
            holder.communicate("", timeout=30)

    @pytest.mark.unit
    @pytest.mark.slow
    def test_migration_refuses_a_held_database(self, tmp_path):
        from alomancy.database.global_database import DatabaseInUseError
        from alomancy.database.migrate_mace_prediction_keys import migrate

        self._db_with_one(tmp_path / "db")
        store = tmp_path / "db" / "hybrid_local"
        before = {p.name: p.stat().st_ino for p in store.iterdir()}
        holder = _hold_database(tmp_path / "db")
        try:
            with pytest.raises(DatabaseInUseError):
                migrate(tmp_path / "results", tmp_path / "db")
            after = {p.name: p.stat().st_ino for p in store.iterdir()}
            assert not [n for n in after if ".corrupted_" in n]
            for name in ("db_index.sqlite", "db_objects.h5"):
                assert after[name] == before[name]
        finally:
            holder.communicate("", timeout=30)


class TestExportIsExtxyzSafe:
    """Structures leaving the DB never carry an empty info value: extxyz
    turns one into a bare "key=" on its second write, which swallows the
    next key (this emptied every test_pred.xyz's model_energy)."""

    @pytest.mark.unit
    def test_passing_quality_filter_reasons_is_not_exported(self, tmp_path):
        from alomancy.utils.split_filter import apply_split_filter

        db = GlobalDatabase(str(tmp_path / "db"))
        atoms = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-1.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db.add_structures([atoms], split="test", skip_duplicates=False)
        apply_split_filter(db, "test", {"max_force": 100.0})

        meta = next(iter(db.partition.list_containers())).AtomPositionManager.metadata
        assert meta["quality_filter_reasons"] == []  # kept in the DB itself
        (exported,) = db.get_test_atoms()
        assert "quality_filter_reasons" not in exported.info
        assert not any(
            (v.size == 0 if isinstance(v, np.ndarray) else len(v) == 0)
            for v in exported.info.values()
            if isinstance(v, list | tuple | str | np.ndarray)
        )


class TestMacePredictions:
    """Tests for store_model_predictions and get_model_predictions."""

    def _make_db_with_one_structure(self, tmp_path, split="train"):
        atoms = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-1.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([atoms], split=split, skip_duplicates=False)
        db.assign_global_db_ids()
        return db

    @pytest.mark.unit
    def test_store_writes_keys(self, tmp_path):
        db = self._make_db_with_one_structure(tmp_path)
        preds = {0: {"energy": -2.0, "forces": [[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]]}}
        db.store_model_predictions(0, 0, preds)
        container = next(iter(db.partition.list_containers()))
        meta = container.AtomPositionManager.metadata
        assert "model_energy_loop_0_fit_0" in meta
        assert meta["model_energy_loop_0_fit_0"] == pytest.approx(-2.0)
        assert meta["model_forces_loop_0_fit_0"][0] == pytest.approx([0.2, 0.0, 0.0])

    @pytest.mark.unit
    def test_inherited_energy_without_forces_is_skipped(self, tmp_path):
        """An MD frame whose seed came from the DB used to carry the
        seed's model_energy_loop_*_fit_* (an info scalar) but not its
        forces; reading parity data raised KeyError on the forces key."""
        db = self._make_db_with_one_structure(tmp_path)
        seed_child = make_atoms(
            ["H", "H"],
            config_type="high_sd",
            ref_energy=-1.5,
            ref_forces=[[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
        )
        seed_child.info["model_energy_loop_0_fit_0"] = -9.0
        db.add_structures([seed_child], split="train", skip_duplicates=False)
        db.assign_global_db_ids()
        assert db.get_model_predictions(0, 0) is None
        db.store_model_predictions(
            0, 0, {0: {"energy": -2.0, "forces": [[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]]}}
        )
        result = db.get_model_predictions(0, 0)
        assert result is not None
        # Only the structure the predictions were stored for.
        assert len(result["train"][0]) == 1

    @pytest.mark.unit
    def test_get_returns_none_when_missing(self, tmp_path):
        db = self._make_db_with_one_structure(tmp_path)
        assert db.get_model_predictions(0, 0) is None

    @pytest.mark.unit
    def test_round_trip_values(self, tmp_path):
        db = self._make_db_with_one_structure(tmp_path, split="train")
        forces = [[0.3, 0.1, 0.0], [-0.3, -0.1, 0.0]]
        db.store_model_predictions(1, 2, {0: {"energy": -3.0, "forces": forces}})
        result = db.get_model_predictions(1, 2)
        assert result is not None
        assert "train" in result
        e_dft, e_pred, f_dft, f_pred = result["train"][:4]
        # 2-atom structure: per-atom energy = -1.0/2 = -0.5 (dft) and -3.0/2 = -1.5 (pred)
        assert e_dft[0] == pytest.approx(-0.5)
        assert e_pred[0] == pytest.approx(-1.5)
        assert len(f_dft) == 6  # 2 atoms x 3 components
        assert len(f_pred) == 6

    @pytest.mark.unit
    def test_e0_computes_formation_energy(self, tmp_path):
        db = self._make_db_with_one_structure(tmp_path, split="train")
        db.store_model_predictions(
            1, 2, {0: {"energy": -3.0, "forces": [[0.0, 0.0, 0.0]] * 2}}
        )
        result = db.get_model_predictions(1, 2, e0={"H": -0.3})
        assert result is not None
        e_dft, e_pred, _, _ = result["train"][:4]
        # 2-atom H2: dft formation = (-1.0 - 2*(-0.3))/2 = -0.2
        # pred formation = (-3.0 - 2*(-0.3))/2 = -1.2
        assert e_dft[0] == pytest.approx(-0.2)
        assert e_pred[0] == pytest.approx(-1.2)

    @pytest.mark.unit
    def test_e0_missing_element_falls_back_to_raw_with_warning(self, tmp_path):
        import logging

        db = self._make_db_with_one_structure(tmp_path, split="train")
        db.store_model_predictions(
            1, 2, {0: {"energy": -3.0, "forces": [[0.0, 0.0, 0.0]] * 2}}
        )

        db_logger = logging.getLogger("alomancy")
        records: list[logging.LogRecord] = []

        class _Collector(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Collector()
        db_logger.addHandler(handler)
        try:
            result = db.get_model_predictions(1, 2, e0={"O": -1.0})
        finally:
            db_logger.removeHandler(handler)

        assert result is not None
        e_dft, e_pred, _, _ = result["train"][:4]
        # Falls back to raw per-atom energy (same as test_round_trip_values).
        assert e_dft[0] == pytest.approx(-0.5)
        assert e_pred[0] == pytest.approx(-1.5)
        messages = " ".join(r.getMessage() for r in records)
        assert "H" in messages
        assert any(r.levelno == logging.WARNING for r in records)

    @pytest.mark.unit
    def test_split_separation(self, tmp_path):
        """Structures split into train/test land in the correct bucket."""
        db = GlobalDatabase(str(tmp_path / "db"))
        train_a = make_atoms(["H"], config_type="init_dimer", ref_energy=-1.0)
        test_a = make_atoms(["H"], config_type="init_dimer", ref_energy=-2.0)
        db.add_structures([train_a], split="train", skip_duplicates=False)
        db.add_structures([test_a], split="test", skip_duplicates=False)
        db.assign_global_db_ids()
        db.store_model_predictions(
            0,
            0,
            {
                0: {"energy": -0.9, "forces": [[0.0, 0.0, 0.0]]},
                1: {"energy": -1.9, "forces": [[0.0, 0.0, 0.0]]},
            },
        )
        result = db.get_model_predictions(0, 0)
        assert result is not None
        assert "train" in result
        assert "test" in result


class TestMigrateMacePredictionKeys:
    """GlobalDatabase.migrate_mace_prediction_keys -- the mace_* -> model_*
    metadata-key rename (see database/migrate_mace_prediction_keys.py)."""

    def _make_db_with_legacy_keys(self, tmp_path):
        atoms = make_atoms(
            ["H", "H"],
            config_type="init_dimer",
            ref_energy=-1.0,
            ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        )
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([atoms], split="train", skip_duplicates=False)
        db.assign_global_db_ids()
        # Write directly under the legacy mace_* names -- as a pre-migration
        # DB would actually have, before store_model_predictions existed.
        db.partition.set_metadata_bulk(
            {
                0: {
                    "mace_energy_loop_0_fit_0": -2.0,
                    "mace_forces_loop_0_fit_0": [[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
                }
            },
            use_indices=True,
        )
        return db

    @pytest.mark.unit
    def test_copies_legacy_keys_to_generalized_names(self, tmp_path):
        db = self._make_db_with_legacy_keys(tmp_path)
        updated = db.migrate_mace_prediction_keys()
        assert updated == 1
        meta = next(iter(db.partition.list_containers())).AtomPositionManager.metadata
        assert meta["model_energy_loop_0_fit_0"] == pytest.approx(-2.0)
        assert meta["model_forces_loop_0_fit_0"][0] == pytest.approx([0.2, 0.0, 0.0])

    @pytest.mark.unit
    def test_leaves_legacy_keys_in_place(self, tmp_path):
        """Old mace_* keys are not deleted (no safe per-key delete exists) --
        just left as harmless, inert leftovers."""
        db = self._make_db_with_legacy_keys(tmp_path)
        db.migrate_mace_prediction_keys()
        meta = next(iter(db.partition.list_containers())).AtomPositionManager.metadata
        assert meta["mace_energy_loop_0_fit_0"] == pytest.approx(-2.0)

    @pytest.mark.unit
    def test_idempotent_second_call_updates_nothing(self, tmp_path):
        db = self._make_db_with_legacy_keys(tmp_path)
        db.migrate_mace_prediction_keys()
        assert db.migrate_mace_prediction_keys() == 0

    @pytest.mark.unit
    def test_does_not_touch_unrelated_metadata(self, tmp_path):
        """Regression guard: migration must merge, never clear=True-overwrite
        a container's metadata (which would silently wipe config_type etc.)."""
        db = self._make_db_with_legacy_keys(tmp_path)
        db.migrate_mace_prediction_keys()
        meta = next(iter(db.partition.list_containers())).AtomPositionManager.metadata
        assert meta.get("config_type") == "init_dimer"
        assert "global_db_id" in meta

    @pytest.mark.unit
    def test_no_legacy_keys_is_a_no_op(self, tmp_path):
        db = self._make_db_with_one_structure(tmp_path)  # inherited helper name below
        assert db.migrate_mace_prediction_keys() == 0

    def _make_db_with_one_structure(self, tmp_path):
        atoms = make_atoms(["H", "H"], config_type="init_dimer", ref_energy=-1.0)
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([atoms], split="train", skip_duplicates=False)
        db.assign_global_db_ids()
        return db


def _c_atoms(energy: float) -> Atoms:
    # init_amorphous: not deduplicated by (config_type, formula) on add.
    return make_atoms(
        ["C", "C"],
        config_type="init_amorphous",
        ref_energy=energy,
        ref_forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        cell=10.0 - energy,
    )


def _on_disk_count(db_path) -> int:
    """Structures a fresh process would see at *db_path*, read without
    taking a write handle."""
    import sqlite3

    sqlite = db_path / "hybrid_local" / "db_index.sqlite"
    with sqlite3.connect(f"file:{sqlite}?mode=ro", uri=True) as conn:
        return conn.execute("select count(*) from objects").fetchone()[0]


def _capture(logger_name: str):
    import logging

    records: list[logging.LogRecord] = []

    class _Handler(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Handler()
    logging.getLogger(logger_name).addHandler(handler)
    return records, handler


class TestReplacedDatabaseRecovery:
    """sage_lib renames a live DB aside when another process opens it
    read-write; the next write must restore it instead of writing into
    files nobody can see."""

    @staticmethod
    def _replace_like_sage_lib(db_path, delete_backups: bool) -> None:
        """What sage_lib's HybridStorage does on a lock error: rename the
        live files to *.corrupted_<ts> and create empty ones."""
        root = db_path / "hybrid_local"
        for name in ("db_index.sqlite", "db_objects.h5"):
            for path in root.glob(f"{name}*"):
                path.rename(path.with_name(f"{path.name}.corrupted_1"))
        GlobalDatabase(str(db_path)).partition.close()
        if delete_backups:
            for path in root.glob("*.corrupted_1*"):
                path.unlink()

    @pytest.mark.unit
    def test_untouched_database_is_not_replaced(self, tmp_path):
        db = GlobalDatabase(str(tmp_path / "db"))
        db.add_structures([_c_atoms(-1.0)])
        assert not db.db_replaced()

    @pytest.mark.unit
    @pytest.mark.parametrize("delete_backups", [False, True])
    def test_write_after_replacement_restores_everything(
        self, tmp_path, delete_backups
    ):
        import logging

        db_path = tmp_path / "db"
        db = GlobalDatabase(str(db_path))
        db.add_structures([_c_atoms(-1.0), _c_atoms(-2.0)])
        self._replace_like_sage_lib(db_path, delete_backups)
        assert db.db_replaced()
        assert _on_disk_count(db_path) == 0

        records, handler = _capture("alomancy.database.global_database")
        try:
            db.add_structures([_c_atoms(-3.0)])
        finally:
            logging.getLogger("alomancy.database.global_database").removeHandler(
                handler
            )

        assert not db.db_replaced()
        assert db.size == 3
        assert _on_disk_count(db_path) == 3
        replaced = list((db_path / "hybrid_local").glob("*.replaced_*"))
        assert {p.name.split(".replaced_")[0] for p in replaced} >= {
            "db_index.sqlite",
            "db_objects.h5",
        }
        events = [getattr(r, "event", None) for r in records]
        assert "database_recovered" in events
        # A fresh instance (a restart) sees every structure.
        assert GlobalDatabase(str(db_path)).size == 3

    @pytest.mark.unit
    def test_moved_aside_wal_stays_paired_with_its_database(self, tmp_path):
        """SQLite only reads '<name>-wal' with '<name>', so the moved-aside
        copy must be '<db>.replaced_<ts>-wal', not '<db>-wal.replaced_<ts>'."""
        db_path = tmp_path / "db"
        db = GlobalDatabase(str(db_path))
        db.add_structures([_c_atoms(-1.0)])
        self._replace_like_sage_lib(db_path, delete_backups=True)
        root = db_path / "hybrid_local"
        # What another process still writing to the replacement leaves.
        (root / "db_index.sqlite-wal").write_bytes(b"other process")

        db.add_structures([_c_atoms(-2.0)])

        (wal,) = root.glob("db_index.sqlite.replaced_*-wal")
        assert wal.read_bytes() == b"other process"
        assert (root / wal.name.removesuffix("-wal")).exists()

    @pytest.mark.unit
    def test_recovery_without_proc_uses_dev_fd(self, tmp_path, monkeypatch):
        """macOS has no /proc: the open files are found through /dev/fd."""
        import os

        db_path = tmp_path / "db"
        db = GlobalDatabase(str(db_path))
        db.add_structures([_c_atoms(-1.0), _c_atoms(-2.0)])
        self._replace_like_sage_lib(db_path, delete_backups=True)
        listdir = os.listdir

        def no_proc(path="."):
            if str(path).startswith("/proc"):
                raise FileNotFoundError(path)
            return listdir(path)

        monkeypatch.setattr(os, "listdir", no_proc)
        db.add_structures([_c_atoms(-3.0)])
        monkeypatch.undo()

        assert _on_disk_count(db_path) == 3
        assert GlobalDatabase(str(db_path)).size == 3

    @pytest.mark.unit
    def test_metadata_write_after_replacement_is_kept(self, tmp_path):
        db_path = tmp_path / "db"
        db = GlobalDatabase(str(db_path))
        db.add_structures([_c_atoms(-1.0)], split="train")
        self._replace_like_sage_lib(db_path, delete_backups=True)
        db.flag_as_duplicates([0])
        reopened = GlobalDatabase(str(db_path))
        assert reopened.get_train_atoms(exclude_duplicates=False)[0].info[
            "is_duplicate"
        ]

    @pytest.mark.integration
    @pytest.mark.slow
    def test_second_process_opening_the_database_is_recovered(self, tmp_path):
        """The real failure: another process opens the DB read-write while
        this one holds it, sage_lib replaces it with an empty one, and the
        backups are deleted."""
        import subprocess
        import sys

        db_path = tmp_path / "db"
        db = GlobalDatabase(str(db_path))
        db.add_structures([_c_atoms(-1.0)])
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from alomancy.database.global_database import "
                "GlobalDatabase; GlobalDatabase(sys.argv[1])",
                str(db_path),
            ],
            check=True,
            capture_output=True,
        )
        backups = list((db_path / "hybrid_local").glob("*.corrupted_*"))
        assert backups, "sage_lib no longer renames a locked DB; test is stale"
        for path in backups:
            path.unlink()
        assert _on_disk_count(db_path) == 0

        db.add_structures([_c_atoms(-2.0)])

        assert _on_disk_count(db_path) == 2


class TestClearDuplicateFlags:
    @pytest.mark.unit
    def test_clears_only_the_given_config_types(self, tmp_path):
        db = GlobalDatabase(str(tmp_path / "db"))
        a, b = _c_atoms(-1.0), _c_atoms(-2.0)
        b.info["config_type"] = "high_sd"
        db.add_structures([a, b], split="train")
        db.flag_as_duplicates([0, 1])
        assert db.clear_duplicate_flags(["high_sd"]) == 1
        kept = db.get_train_atoms()
        assert [x.info["config_type"] for x in kept] == ["high_sd"]
        assert db.clear_duplicate_flags() == 1
        assert len(db.get_train_atoms()) == 2


@pytest.mark.unit
def test_model_stress_round_trips_through_the_database(tmp_path):
    """Stored model stress comes back as GPa components next to the DFT
    stress, for the stress parity panel."""
    from ase.units import GPa

    atoms = make_atoms(
        ["H", "H"],
        config_type="init_dimer",
        ref_energy=-1.0,
        ref_forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
    )
    atoms.info["REF_stresses"] = np.full(6, 2.0 * GPa)
    db = GlobalDatabase(str(tmp_path / "db"))
    db.add_structures([atoms], split="train", skip_duplicates=False)
    db.assign_global_db_ids()
    db.store_model_predictions(
        0,
        0,
        {
            0: {
                "energy": -1.1,
                "forces": [[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
                "stress": (np.full(6, 2.5 * GPa)).tolist(),
            }
        },
    )

    s_dft, s_pred = db.get_model_predictions(0, 0)["train"][4:6]

    assert s_dft == pytest.approx([2.0] * 6)
    assert s_pred == pytest.approx([2.5] * 6)


@pytest.mark.unit
def test_dft_results_with_a_stored_digest_are_not_added_again(tmp_path):
    """A restart that reloads cached initialisation results (one of its
    needs never met) used to add every dimer, trimer and stretch/compress
    result again: 19 -> 36 -> 53 structures."""

    def dimer(digest, initial=False):
        atoms = make_atoms(
            ["Pt", "Pt"],
            config_type="init_dimer",
            ref_energy=-1.0,
            ref_forces=[[0.1, 0, 0], [-0.1, 0, 0]],
        )
        atoms.info["dft_input_digest"] = digest
        if initial:
            atoms.info["geometry_initial"] = True
        return atoms

    db = GlobalDatabase(str(tmp_path / "db"))
    assert db.add_structures([dimer("a"), dimer("b")]) == 2
    assert db.add_structures([dimer("a"), dimer("b")]) == 0
    # A geometry optimisation's starting frame shares the final result's
    # digest, and is a different structure.
    assert db.add_structures([dimer("a", initial=True)]) == 1
    assert db.add_structures([dimer("a", initial=True)]) == 0
    # Within one call too.
    assert db.add_structures([dimer("c"), dimer("c")]) == 1
    # Not ALomancy-labelled (no digest): added as before.
    plain = make_atoms(["Pt", "Pt"], config_type="init_dimer", ref_energy=-1.0)
    assert db.add_structures([plain, plain.copy()]) == 2
    assert db.size == 6


@pytest.mark.unit
def test_pbc_survives_storage(tmp_path):
    """sage_lib guesses pbc from the cell (any cell: all True), so a
    molecule in its vacuum box and a slab came back fully periodic."""
    cases = {
        "init_molecule": [False, False, False],
        "init_surface": [True, True, False],
        "init_MP": [True, True, True],
    }
    structures = []
    for i, (config_type, pbc) in enumerate(cases.items()):
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.4]], cell=[10] * 3, pbc=pbc)
        atoms.info.update(
            config_type=config_type, REF_energy=-1.0, dft_input_digest=f"d{i}"
        )
        atoms.arrays["REF_forces"] = np.zeros((2, 3))
        structures.append(atoms)
    GlobalDatabase(str(tmp_path / "db")).add_structures(structures)
    stored = GlobalDatabase(str(tmp_path / "db")).get_all_as_atoms()
    assert {a.info["config_type"]: a.pbc.tolist() for a in stored} == cases
    assert all("_pbc" not in a.info for a in stored)
