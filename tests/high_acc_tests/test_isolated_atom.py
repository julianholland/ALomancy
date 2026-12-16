"""The symmetry-broken isolated atom (high_accuracy_evaluation/isolated_atom.py):
built by initialisation in an asymmetric box and flagged, computed by each
evaluator without symmetry and with small Gaussian smearing, and stamped with
that smearing."""

import io
from unittest.mock import patch

import pytest
from ase import Atoms
from ase.build import bulk
from ase.io.espresso import write_espresso_in

from alomancy.high_accuracy_evaluation.dft import run_qe, run_vasp
from alomancy.high_accuracy_evaluation.isolated_atom import (
    BREAK_SYMMETRY_KEY,
    SMEARING_EV,
    breaks_symmetry,
)
from alomancy.high_accuracy_evaluation.level_of_theory import (
    LEVEL_OF_THEORY_ID_KEY,
    LEVEL_OF_THEORY_KEY,
    RYDBERG_EV,
    LevelOfTheory,
    stamp_level_of_theory,
)
from alomancy.high_accuracy_evaluation.orca import run_orca
from alomancy.initialize.initialiser_interface import generate, validate_kwargs
from alomancy.initialize.initialization_structure_list import (
    create_initialization_atoms_list,
)
from alomancy.initialize.singles_dimers_trimers import create_single_atoms_list

NODE_INFO = {
    "ranks_per_system": 4,
    "ranks_per_node": 4,
    "threads_per_rank": 1,
    "max_mem_per_node": "1GB",
}


def _atom(break_symmetry: bool = True) -> Atoms:
    return create_single_atoms_list("C", break_symmetry=break_symmetry)[0]


def _qe_lines(atoms: Atoms) -> dict[str, str]:
    input_data = run_qe.get_qe_input_data("scf", {})
    run_qe.apply_spin_polarisation(atoms, input_data, "essential")
    run_qe.apply_symmetry_breaking(atoms, input_data)
    out = io.StringIO()
    write_espresso_in(
        out, atoms, input_data=input_data, pseudopotentials={"C": "C.UPF"}, kpts=None
    )
    return {
        k.strip(): v.strip()
        for k, v in (
            ln.split("=", 1) for ln in out.getvalue().splitlines() if "=" in ln
        )
    }


# -- initialisation ---------------------------------------------------------


@pytest.mark.unit
def test_atom_is_flagged_in_a_box_with_three_different_edges():
    atom = _atom()
    assert atom.cell.lengths() == pytest.approx([15.0, 16.0, 17.0])
    assert atom.info[BREAK_SYMMETRY_KEY] is True
    assert breaks_symmetry(atom)


@pytest.mark.unit
def test_switched_off_keeps_the_cube_and_is_not_flagged():
    atom = _atom(break_symmetry=False)
    assert atom.cell.lengths() == pytest.approx([15.0, 15.0, 15.0])
    assert not breaks_symmetry(atom)


@pytest.mark.unit
def test_only_an_isolated_atom_can_break_symmetry():
    dimer = Atoms("C2", positions=[[0, 0, 0], [0, 0, 1.4]])
    dimer.info.update({"config_type": "init_dimer", BREAK_SYMMETRY_KEY: True})
    assert not breaks_symmetry(dimer)


@pytest.mark.unit
@pytest.mark.parametrize("on", [True, False])
def test_generation_passes_the_switch_on(tmp_path, on):
    atoms = create_initialization_atoms_list(
        work_dir=str(tmp_path),
        elements=["C", "O"],
        mp_structures=False,
        num_of_dimers_per_combo=0,
        num_of_trimers_per_combo=0,
        num_of_amorphous_structures=0,
        break_isolated_atom_symmetry=on,
    )
    singles = [a for a in atoms if a.info["config_type"] == "IsolatedAtom"]
    assert len(singles) == 2
    assert all(a.info[BREAK_SYMMETRY_KEY] is on for a in singles)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "expected"), [({}, True), ({"break_symmetry": False}, False)]
)
def test_the_config_switch_reaches_generation(tmp_path, monkeypatch, config, expected):
    monkeypatch.chdir(tmp_path)
    module = "alomancy.initialize.initialiser_interface"
    with patch(f"{module}.create_initialization_atoms_list", return_value=[]) as create:
        generate(
            {"isolated_atom_kwargs": config},
            base_name="al_loop_0",
            name="initialization",
            elements=["C"],
            hpc={},
            max_time="1H",
        )
    assert create.call_args.kwargs["break_isolated_atom_symmetry"] is expected


@pytest.mark.unit
def test_a_non_boolean_switch_raises_at_construction():
    with pytest.raises(ValueError, match="break_symmetry must be true or false"):
        validate_kwargs(
            {"isolated_atom_kwargs": {"break_symmetry": "yes"}}, elements=["C"]
        )


# -- evaluators -------------------------------------------------------------


@pytest.mark.unit
def test_qe_turns_symmetry_off_and_smears_lightly():
    lines = _qe_lines(_atom())
    assert lines["nosym"] == ".true."
    assert lines["occupations"] == "'smearing'"
    assert lines["smearing"] == "'gaussian'"
    assert float(lines["degauss"]) * RYDBERG_EV == pytest.approx(SMEARING_EV)
    assert "tot_magnetization" in lines  # the spin settings are kept


@pytest.mark.unit
def test_qe_unflagged_atom_keeps_the_dataset_settings():
    lines = _qe_lines(_atom(break_symmetry=False))
    assert "nosym" not in lines
    assert lines["smearing"] == "'cold'"


def _vasp_job(vasp_kwargs: dict) -> dict:
    return {
        "hpc": {
            "vasp_path": "/opt/vasp_std",
            "node_info": NODE_INFO,
            "pseudo_dict": {},
        },
        "vasp_input_kwargs": vasp_kwargs,
    }


@pytest.mark.unit
def test_vasp_keeps_the_asymmetric_box_and_turns_symmetry_off():
    atom = _atom()
    # Any spelling of the user's smearing is replaced for the atom.
    calc = run_vasp.create_vasp_calc_object(
        atom, _vasp_job({"ISMEAR": -1, "sigma": 0.2}), "/tmp/out"
    )
    assert atom.pbc.all()
    assert atom.cell.lengths() == pytest.approx([15.0, 16.0, 17.0])
    assert calc.int_params["isym"] == 0
    assert calc.int_params["ismear"] == 0
    assert calc.float_params["sigma"] == pytest.approx(SMEARING_EV)
    assert "ISMEAR" not in calc.parameters
    assert list(calc.input_params["kpts"]) == [1, 1, 1]


@pytest.mark.unit
def test_vasp_unflagged_atom_is_padded_to_a_cube_as_before():
    atom = _atom(break_symmetry=False)
    calc = run_vasp.create_vasp_calc_object(atom, _vasp_job({}), "/tmp/out")
    assert atom.cell.lengths() == pytest.approx([20.0, 20.0, 20.0])
    assert calc.int_params["isym"] is None
    assert calc.int_params["ismear"] == 1


@pytest.mark.unit
def test_bulk_is_untouched_by_the_flag_code():
    crystal = bulk("C", "diamond", a=3.57)
    crystal.info[BREAK_SYMMETRY_KEY] = True
    input_data = run_qe.get_qe_input_data("scf", {})
    run_qe.apply_symmetry_breaking(crystal, input_data)
    assert "nosym" not in input_data["system"]


# -- level of theory --------------------------------------------------------


@pytest.mark.unit
def test_stamp_records_the_atoms_own_smearing_with_the_datasets_id():
    level = run_vasp.level_of_theory({})
    atom, plain, crystal = _atom(), _atom(break_symmetry=False), bulk("C")
    stamp_level_of_theory([atom, plain, crystal], level)

    stamped = LevelOfTheory.from_json(atom.info[LEVEL_OF_THEORY_KEY])
    assert stamped.smearing == {"scheme": "gaussian", "width_eV": SMEARING_EV}
    assert LevelOfTheory.from_json(plain.info[LEVEL_OF_THEORY_KEY]) == level
    assert LevelOfTheory.from_json(crystal.info[LEVEL_OF_THEORY_KEY]) == level
    ids = {a.info[LEVEL_OF_THEORY_ID_KEY] for a in (atom, plain, crystal)}
    assert ids == {level.identity_id()}
    assert stamped.identity_id() == level.identity_id()


@pytest.mark.unit
def test_stamp_adds_no_smearing_for_an_evaluator_without_any():
    level = run_orca.level_of_theory({})
    assert level.smearing is None
    atom = _atom()
    stamp_level_of_theory([atom], level)
    assert LevelOfTheory.from_json(atom.info[LEVEL_OF_THEORY_KEY]).smearing is None
