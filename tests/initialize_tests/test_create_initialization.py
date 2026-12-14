"""Tests for create_initialization_atoms_list."""

from contextlib import ExitStack
from unittest.mock import patch

import pytest
from ase import Atoms


def _make_atoms(symbol="H"):
    a = Atoms(symbol)
    a.cell = [5, 5, 5]
    a.pbc = True
    return a


def _all_patches(
    mp_return=None,
    single_return=None,
    dimer_return=None,
    trimer_return=None,
    amorphous_return=None,
    sc_return=None,
    rattle_return=None,
):
    """Return a list of (target, kwargs) pairs for patching all sub-generators."""
    return [
        (
            "alomancy.initialize.initialization_structure_list.atoms_list_from_mp",
            {"return_value": mp_return if mp_return is not None else []},
        ),
        (
            "alomancy.initialize.initialization_structure_list.create_single_atoms_list",
            {
                "return_value": single_return
                if single_return is not None
                else [_make_atoms()]
            },
        ),
        (
            "alomancy.initialize.initialization_structure_list.create_dimer_atoms_list",
            {
                "return_value": dimer_return
                if dimer_return is not None
                else [_make_atoms("H2")]
            },
        ),
        (
            "alomancy.initialize.initialization_structure_list.create_trimer_atoms_list",
            {
                "return_value": trimer_return
                if trimer_return is not None
                else [_make_atoms("H3")]
            },
        ),
        (
            "alomancy.initialize.initialization_structure_list.create_amorphous_atoms_list",
            {
                "return_value": amorphous_return
                if amorphous_return is not None
                else [_make_atoms()]
            },
        ),
        (
            "alomancy.initialize.initialization_structure_list.create_stretch_compress_atoms_list",
            {"return_value": sc_return if sc_return is not None else []},
        ),
        (
            "alomancy.initialize.initialization_structure_list.create_rattle_atoms_list",
            {"return_value": rattle_return if rattle_return is not None else []},
        ),
    ]


def _enter_patches(stack, patches):
    """Enter all patches via ExitStack and return list of mocks."""
    return [stack.enter_context(patch(target, **kw)) for target, kw in patches]


@pytest.mark.unit
class TestCreateInitializationAtomsList:
    @pytest.mark.unit
    def test_empty_elements_raises(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with pytest.raises(AssertionError):
            create_initialization_atoms_list(work_dir=str(tmp_path), elements=[])

    @pytest.mark.unit
    def test_skips_mp_when_mp_structures_false(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(stack, _all_patches())
            mock_mp = mocks[0]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=1,
                num_of_amorphous_structures=1,
            )

        mock_mp.assert_not_called()

    @pytest.mark.unit
    def test_calls_mp_when_mp_structures_true(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp_atom = _make_atoms("NaCl")
        mp_atom.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(stack, _all_patches(mp_return=[mp_atom]))
            mock_mp = mocks[0]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=1,
                num_of_amorphous_structures=1,
            )

        mock_mp.assert_called_once()

    @pytest.mark.unit
    def test_skips_singles_when_single_atoms_false(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(stack, _all_patches())
            mock_single = mocks[1]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=1,
                num_of_amorphous_structures=1,
            )

        mock_single.assert_not_called()

    @pytest.mark.unit
    def test_isolated_atoms_override_restricts_elements(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack, _all_patches(single_return=[_make_atoms("O")])
            )
            mock_single = mocks[1]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H", "O"],
                mp_structures=False,
                single_atoms=True,
                isolated_atoms_override=["O"],
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=1,
                num_of_amorphous_structures=1,
            )

        elements_called = [c.kwargs["element"] for c in mock_single.call_args_list]
        assert elements_called == ["O"]

    @pytest.mark.unit
    def test_no_singles_when_override_empty(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(stack, _all_patches())
            mock_single = mocks[1]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=True,
                isolated_atoms_override=[],
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=1,
                num_of_amorphous_structures=1,
            )

        mock_single.assert_not_called()

    @pytest.mark.unit
    def test_dimer_override_zero_skips_combo(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(stack, _all_patches(dimer_return=[]))
            mock_dimer = mocks[2]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                dimer_override={"H2": 0},
                num_of_dimers_per_combo=5,
                num_of_trimers_per_combo=1,
                num_of_amorphous_structures=1,
            )

        mock_dimer.assert_not_called()

    @pytest.mark.unit
    def test_dimer_override_count_passed_to_generator(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack, _all_patches(dimer_return=[_make_atoms("H2")])
            )
            mock_dimer = mocks[2]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                dimer_override={"H2": 3},
                num_of_dimers_per_combo=10,
                num_of_trimers_per_combo=1,
                num_of_amorphous_structures=1,
            )

        assert mock_dimer.call_count == 1
        assert mock_dimer.call_args.kwargs["num_dimers"] == 3

    @pytest.mark.unit
    def test_trimer_override_zero_skips_combo(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(stack, _all_patches(trimer_return=[]))
            mock_trimer = mocks[3]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                trimer_override={"H3": 0},
                num_of_trimers_per_combo=5,
                num_of_amorphous_structures=1,
            )

        mock_trimer.assert_not_called()

    @pytest.mark.unit
    def test_zero_amorphous_produces_none(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(amorphous_return=[_make_atoms()]),
            )
            mock_amorphous = mocks[4]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
            )

        mock_amorphous.assert_not_called()

    @pytest.mark.unit
    def test_amorphous_override_controls_count(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(amorphous_return=[_make_atoms()]),
            )
            mock_amorphous = mocks[4]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=100,
                amorphous_override=20,
            )

        assert mock_amorphous.call_count == 1
        assert mock_amorphous.call_args.kwargs["num_structures"] == 20

    @pytest.mark.unit
    def test_max_atom_number_and_amorphous_atom_number_are_independent(self, tmp_path):
        """max_num_of_atoms (MP fetch cap) and num_of_atoms_per_amorphous (amorphous
        cell size) are separate knobs -- changing one must not affect the
        other's call, and each generator must receive its own value."""
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp_atom = _make_atoms("NaCl")
        mp_atom.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(mp_return=[mp_atom], amorphous_return=[_make_atoms()]),
            )
            mock_mp = mocks[0]
            mock_amorphous = mocks[4]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=1,
                max_num_of_atoms=50,
                num_of_atoms_per_amorphous=8,
                mp_max_energy_above_hull=0.05,
            )

        assert mock_mp.call_args.kwargs["max_num_atoms"] == 50
        assert mock_mp.call_args.kwargs["max_energy_above_hull"] == 0.05
        assert mock_amorphous.call_args.kwargs["atom_number"] == 8

    @pytest.mark.unit
    def test_max_atom_number_and_amorphous_atom_number_default_independently(
        self, tmp_path
    ):
        """All three default independently when unset, but are still routed
        to separate generators rather than one value driving the others."""
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp_atom = _make_atoms("NaCl")
        mp_atom.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(mp_return=[mp_atom], amorphous_return=[_make_atoms()]),
            )
            mock_mp = mocks[0]
            mock_amorphous = mocks[4]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=1,
            )

        assert mock_mp.call_args.kwargs["max_num_atoms"] == 20
        assert mock_mp.call_args.kwargs["max_energy_above_hull"] == 0.1
        assert mock_amorphous.call_args.kwargs["atom_number"] == 20

    @pytest.mark.unit
    def test_mp_max_energy_above_hull_does_not_affect_amorphous(self, tmp_path):
        """Regression test: mp_max_energy_above_hull only tunes the MP fetch
        and must never leak into the amorphous generator call."""
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp_atom = _make_atoms("NaCl")
        mp_atom.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(mp_return=[mp_atom], amorphous_return=[_make_atoms()]),
            )
            mock_amorphous = mocks[4]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=1,
                mp_max_energy_above_hull=0.3,
            )

        assert "mp_max_energy_above_hull" not in mock_amorphous.call_args.kwargs
        assert "max_energy_above_hull" not in mock_amorphous.call_args.kwargs

    @pytest.mark.unit
    def test_writes_output_file(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            _enter_patches(
                stack,
                _all_patches(
                    dimer_return=[_make_atoms("H2")],
                    trimer_return=[],
                    amorphous_return=[_make_atoms()],
                ),
            )
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=1,
            )

        assert (tmp_path / "initialization_structures_generated.xyz").exists()

    @pytest.mark.unit
    def test_stretch_compress_called_per_target_structure(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp1 = _make_atoms("NaCl")
        mp1.info["config_type"] = "init_MP"
        mp2 = _make_atoms("MgO")
        mp2.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    mp_return=[mp1, mp2],
                    single_return=[],
                    dimer_return=[],
                    trimer_return=[],
                    amorphous_return=[],
                    sc_return=[_make_atoms()],
                ),
            )
            mock_sc = mocks[5]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["Na", "Cl"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
                num_of_stretch_compress_per_target=3,
                target_config_types=["init_MP"],
            )

        assert mock_sc.call_count == 2
        assert mock_sc.call_args_list[0].kwargs["num_structures"] == 3

    @pytest.mark.unit
    def test_stretch_compress_skipped_when_mp_false(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    single_return=[],
                    dimer_return=[],
                    trimer_return=[],
                    amorphous_return=[],
                ),
            )
            mock_sc = mocks[5]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
                target_config_types=["init_MP"],
            )

        mock_sc.assert_not_called()

    @pytest.mark.unit
    def test_stretch_compress_skipped_when_config_type_not_a_target(self, tmp_path):
        """Generalization guard: a structure whose config_type isn't listed
        in target_config_types is never stretch/compressed, even if it was
        freshly generated (e.g. MP structures when only dimers are marked
        as targets)."""
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp1 = _make_atoms("NaCl")
        mp1.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    mp_return=[mp1],
                    single_return=[],
                    dimer_return=[],
                    trimer_return=[],
                    amorphous_return=[],
                ),
            )
            mock_sc = mocks[5]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["Na", "Cl"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
                num_of_stretch_compress_per_target=3,
                target_config_types=["init_dimer"],  # not "init_MP"
            )

        mock_sc.assert_not_called()

    @pytest.mark.unit
    def test_stretch_compress_applies_to_non_mp_target_config_type(self, tmp_path):
        """Generalization: any config_type listed in target_config_types is
        subject to stretch/compress, not just init_MP."""
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        dimer = _make_atoms("H2")
        dimer.info["config_type"] = "init_dimer"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    single_return=[],
                    dimer_return=[dimer],
                    trimer_return=[],
                    amorphous_return=[],
                ),
            )
            mock_sc = mocks[5]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
                num_of_stretch_compress_per_target=2,
                target_config_types=["init_dimer"],
            )

        mock_sc.assert_called_once()
        assert mock_sc.call_args.kwargs["num_structures"] == 2
        assert mock_sc.call_args.kwargs["atoms"] is dimer

    @pytest.mark.unit
    def test_rattle_called_per_target_structure(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp1 = _make_atoms("NaCl")
        mp1.info["config_type"] = "init_MP"
        mp2 = _make_atoms("MgO")
        mp2.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    mp_return=[mp1, mp2],
                    single_return=[],
                    dimer_return=[],
                    trimer_return=[],
                    amorphous_return=[],
                    rattle_return=[_make_atoms()],
                ),
            )
            mock_rattle = mocks[6]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["Na", "Cl"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
                num_of_rattled_per_target=4,
                rattle_standard_deviation=0.02,
                target_config_types=["init_MP"],
            )

        assert mock_rattle.call_count == 2
        assert mock_rattle.call_args_list[0].kwargs["num_structures"] == 4
        assert mock_rattle.call_args_list[0].kwargs["rattle_standard_deviation"] == 0.02

    @pytest.mark.unit
    def test_rattle_num_structures_zero_when_not_configured(self, tmp_path):
        """num_of_rattled_per_target defaults to 0 -- create_rattle_atoms_list
        is still called per target (matching create_stretch_compress_atoms_
        list's own pattern) but with num_structures=0, which it no-ops on
        internally."""
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        mp1 = _make_atoms("NaCl")
        mp1.info["config_type"] = "init_MP"

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    mp_return=[mp1],
                    single_return=[],
                    dimer_return=[],
                    trimer_return=[],
                    amorphous_return=[],
                ),
            )
            mock_rattle = mocks[6]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["Na", "Cl"],
                mp_structures=True,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
                target_config_types=["init_MP"],
            )

        mock_rattle.assert_called_once()
        assert mock_rattle.call_args.kwargs["num_structures"] == 0

    @pytest.mark.unit
    def test_rattle_skipped_when_no_target_structures(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    single_return=[],
                    dimer_return=[],
                    trimer_return=[],
                    amorphous_return=[],
                ),
            )
            mock_rattle = mocks[6]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=0,
                target_config_types=["init_MP"],
            )

        mock_rattle.assert_not_called()

    @pytest.mark.unit
    def test_result_includes_all_enabled_components(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        single = _make_atoms("H")
        dimer = _make_atoms("H2")
        amorphous = _make_atoms("H3")

        with ExitStack() as stack:
            _enter_patches(
                stack,
                _all_patches(
                    single_return=[single],
                    dimer_return=[dimer],
                    trimer_return=[],
                    amorphous_return=[amorphous],
                ),
            )
            result = create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=True,
                num_of_dimers_per_combo=1,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=1,
            )

        # single + dimer + amorphous = 3
        assert len(result) == 3

    @pytest.mark.unit
    def test_density_range_is_passed_to_one_amorphous_call(self, tmp_path):
        from alomancy.initialize.initialization_structure_list import (
            create_initialization_atoms_list,
        )

        with ExitStack() as stack:
            mocks = _enter_patches(
                stack,
                _all_patches(
                    single_return=[],
                    dimer_return=[],
                    trimer_return=[],
                    amorphous_return=[],
                ),
            )
            mock_amorphous = mocks[4]
            create_initialization_atoms_list(
                work_dir=str(tmp_path),
                elements=["H"],
                mp_structures=False,
                single_atoms=False,
                num_of_dimers_per_combo=0,
                num_of_trimers_per_combo=0,
                num_of_amorphous_structures=10,
                density_range=[0.8, 1.2],
            )

        assert mock_amorphous.call_count == 1
        assert mock_amorphous.call_args.kwargs["density_range"] == [0.8, 1.2]
        assert mock_amorphous.call_args.kwargs["num_structures"] == 10


@pytest.mark.unit
def test_stretch_frames_carry_their_parents_dft_input_digest(tmp_path):
    """The link external_property_validation uses to reuse stretch/compress
    frames in EOS references: equal to the digest the DFT orchestrator
    stamps on the parent, through the xyz written here and read back."""
    from ase.build import bulk
    from ase.io import read

    from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
        dft_input_digest,
    )
    from alomancy.initialize.initialization_structure_list import (
        create_initialization_atoms_list,
    )

    parent = bulk("Pd", "fcc", a=3.88)
    parent.info["config_type"] = "init_MP"
    patches = [
        p
        for p in _all_patches(
            mp_return=[parent],
            single_return=[],
            dimer_return=[],
            trimer_return=[],
            amorphous_return=[],
        )
        if not p[0].endswith("create_stretch_compress_atoms_list")
    ]
    with ExitStack() as stack:
        _enter_patches(stack, patches)
        atoms_list = create_initialization_atoms_list(
            work_dir=str(tmp_path),
            elements=["Pd"],
            single_atoms=False,
            num_of_dimers_per_combo=0,
            num_of_trimers_per_combo=0,
            num_of_amorphous_structures=0,
            num_of_stretch_compress_per_target=3,
            target_config_types=["init_MP"],
        )
    stretched = [
        a for a in atoms_list if a.info["config_type"] == "init_stretch_compress"
    ]
    assert len(stretched) == 3
    (read_back,) = [
        a
        for a in read(tmp_path / "initialization_structures_generated.xyz", ":")
        if a.info["config_type"] == "init_MP"
    ]
    assert {a.info["parent_dft_input_digest"] for a in stretched} == {
        dft_input_digest(read_back)
    }
