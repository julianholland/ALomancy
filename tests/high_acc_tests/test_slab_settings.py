"""Slabs and bulk relaxation in the DFT path: the dipole correction along z
per code (high_accuracy_evaluation/slab.py), the cell relaxation of flagged
bulk structures, and constraints kept out of the codes' input
(utils/dft_utils.py ConstraintFreeCalculator)."""

import io

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.io.espresso import write_espresso_in
from ase.optimize import BFGS

from alomancy.high_accuracy_evaluation.dft import run_qe, run_vasp
from alomancy.high_accuracy_evaluation.dft.run_aims import create_aims_calc_object
from alomancy.high_accuracy_evaluation.level_of_theory import (
    LEVEL_OF_THEORY_ID_KEY,
    LEVEL_OF_THEORY_KEY,
    LevelOfTheory,
    stamp_level_of_theory,
)
from alomancy.high_accuracy_evaluation.slab import (
    DIPOLE_CORRECTION_KEY,
    qe_dipole_window,
    slab_extent,
)
from alomancy.utils.dft_utils import RELAX_CELL_KEY, _run_go, _run_sp

NODE_INFO = {
    "ranks_per_system": 4,
    "ranks_per_node": 4,
    "threads_per_rank": 1,
    "max_mem_per_node": "1GB",
}


def _slab(vacuum: float = 7.5, frozen: bool = False) -> Atoms:
    slab = fcc111("Pt", size=(1, 1, 5), vacuum=vacuum)
    slab.pbc = [True, True, False]
    slab.info.update({"config_type": "init_surface", DIPOLE_CORRECTION_KEY: True})
    if frozen:
        slab.set_constraint(FixAtoms(indices=[2]))
    return slab


def _qe_lines(atoms: Atoms) -> dict[str, str]:
    input_data = run_qe.get_qe_input_data("scf", {})
    run_qe.apply_dipole_correction(atoms, input_data)
    out = io.StringIO()
    write_espresso_in(
        out, atoms, input_data=input_data, pseudopotentials={"Pt": "Pt.UPF"}, kpts=None
    )
    return {
        k.strip(): v.strip()
        for k, v in (
            ln.split("=", 1) for ln in out.getvalue().splitlines() if "=" in ln
        )
    }


# -- dipole correction ------------------------------------------------------


@pytest.mark.unit
def test_qe_slab_gets_the_dipole_correction_along_z():
    lines = _qe_lines(_slab())
    assert lines["tefield"] == ".true."
    assert lines["dipfield"] == ".true."
    assert lines["edir"] == "3"
    assert float(lines["eamp"]) == 0.0


@pytest.mark.unit
def test_qe_sawtooth_drop_lies_in_the_vacuum():
    slab = _slab()
    low, high = slab_extent(slab)
    emaxpos, eopreg = qe_dipole_window(slab)
    drop = (np.array([emaxpos, emaxpos + eopreg]) % 1.0).tolist()
    for z in drop:
        assert not (low <= z <= high), (drop, low, high)


@pytest.mark.unit
def test_qe_refuses_a_slab_with_too_little_vacuum():
    with pytest.raises(ValueError, match="vacuum"):
        qe_dipole_window(_slab(vacuum=1.0))


@pytest.mark.unit
def test_qe_bulk_gets_no_dipole_correction():
    lines = _qe_lines(bulk("Pt", "fcc", a=3.92))
    assert "tefield" not in lines and "edir" not in lines


def _vasp_calc(atoms: Atoms, vasp_kwargs: dict):
    job = {
        "hpc": {
            "vasp_path": "/opt/vasp_std",
            "node_info": NODE_INFO,
            "pseudo_dict": {},
        },
        "vasp_input_kwargs": vasp_kwargs,
    }
    return run_vasp.create_vasp_calc_object(atoms, job, "/tmp/out")


@pytest.mark.unit
def test_vasp_slab_corrects_along_z_at_the_padded_slabs_centre():
    slab = _slab()
    calc = _vasp_calc(slab, {"IDIPOL": 4})  # a user's IDIPOL is replaced
    assert slab.pbc.all()
    assert calc.bool_params["ldipol"] is True
    assert calc.int_params["idipol"] == 3
    assert "IDIPOL" not in calc.parameters
    dipol = calc.list_float_params["dipol"]
    assert dipol[2] == pytest.approx(0.5, abs=1e-6)  # padding centres the slab
    assert list(calc.input_params["kpts"])[2] == 1


@pytest.mark.unit
def test_vasp_bulk_has_no_dipole_correction():
    calc = _vasp_calc(bulk("Pt", "fcc", a=3.92), {})
    assert calc.int_params["idipol"] is None
    assert calc.bool_params["ldipol"] is None


@pytest.mark.unit
def test_aims_slab_uses_the_dipole_correction(tmp_path):
    species = tmp_path / "species" / "defaults_2020" / "light"
    species.mkdir(parents=True)
    hpc = {
        "aims_path": "/opt/aims.x",
        "aims_species_dir": str(tmp_path / "species"),
        "node_info": NODE_INFO,
    }
    job = {
        "name": "x",
        "hpc": hpc,
        "aims_kwargs": {"species_defaults": "defaults_2020/light"},
    }
    calc = create_aims_calc_object(_slab(), job, str(tmp_path / "run"))
    assert calc.parameters["use_dipole_correction"] is True
    plain = create_aims_calc_object(bulk("Pt"), job, str(tmp_path / "bulk"))
    assert "use_dipole_correction" not in plain.parameters


@pytest.mark.unit
def test_stamp_records_the_dipole_correction_with_the_datasets_id():
    level = run_vasp.level_of_theory({})
    slab, crystal = _slab(), bulk("Pt")
    stamp_level_of_theory([slab, crystal], level)
    stamped = LevelOfTheory.from_json(slab.info[LEVEL_OF_THEORY_KEY])
    assert stamped.numerical_settings["dipole_correction"] == "z"
    assert LevelOfTheory.from_json(crystal.info[LEVEL_OF_THEORY_KEY]) == level
    assert {
        slab.info[LEVEL_OF_THEORY_ID_KEY],
        crystal.info[LEVEL_OF_THEORY_ID_KEY],
    } == {level.identity_id()}


# -- relaxation driver ------------------------------------------------------


class _RecordingEMT(EMT):
    """EMT that remembers the constraints of every structure it computed."""

    seen_constraints: list

    def calculate(self, atoms=None, properties=("energy",), system_changes=None):
        type(self).seen_constraints.append(list(atoms.constraints))
        if system_changes is None:
            super().calculate(atoms, properties)
        else:
            super().calculate(atoms, properties, system_changes)


def _emt(atoms, job_dict, out_dir):
    return _RecordingEMT()


@pytest.mark.unit
def test_frozen_atoms_stay_put_and_keep_their_full_forces(tmp_path):
    _RecordingEMT.seen_constraints = []
    slab = _slab(frozen=True)
    slab.positions[0, 2] += 0.2  # something to relax
    frozen_before = slab.positions[2].copy()
    _run_go(slab, str(tmp_path), {"name": "out", "fmax": 0.05}, _emt)

    assert all(c == [] for c in _RecordingEMT.seen_constraints)  # code never sees it
    assert np.allclose(slab.positions[2], frozen_before)
    written = read(tmp_path / "out.xyz")
    free = written.copy()
    free.set_constraint()
    free.calc = EMT()
    expected = free.get_forces()
    assert np.linalg.norm(expected[2]) > 1e-3  # a real force on the frozen atom
    assert np.allclose(written.arrays["REF_forces"][2], expected[2], atol=1e-6)


@pytest.mark.unit
def test_single_point_of_a_constrained_slab_gives_full_forces(tmp_path):
    _RecordingEMT.seen_constraints = []
    slab = _slab(frozen=True)
    slab.positions[2, 2] += 0.1
    result = _run_sp(slab, str(tmp_path), {"name": "out"}, _emt)
    assert all(c == [] for c in _RecordingEMT.seen_constraints)
    free = slab.copy()
    free.set_constraint()
    free.calc = EMT()
    assert np.allclose(result.get_forces(apply_constraint=False), free.get_forces())


@pytest.mark.unit
def test_relax_cell_relaxes_a_strained_bulk_to_the_codes_lattice(tmp_path):
    strained = bulk("Pt", "fcc", a=4.10)
    strained.info[RELAX_CELL_KEY] = True
    relaxed = _run_go(
        strained,
        str(tmp_path),
        {"name": "out", "fmax": 0.005, "max_num_of_relax_steps": 300},
        lambda *_: EMT(),
    )
    reference = bulk("Pt", "fcc", a=4.10)
    reference.calc = EMT()
    BFGS(FrechetCellFilter(reference), logfile=None).run(fmax=0.005, steps=300)
    assert relaxed.get_volume() == pytest.approx(reference.get_volume(), rel=1e-3)
    assert relaxed.get_volume() < bulk("Pt", "fcc", a=4.10).get_volume()


@pytest.mark.unit
def test_without_the_flag_the_cell_is_fixed(tmp_path):
    strained = bulk("Pt", "fcc", a=4.10)
    volume = strained.get_volume()
    relaxed = _run_go(strained, str(tmp_path), {"name": "out"}, lambda *_: EMT())
    assert relaxed.get_volume() == pytest.approx(volume)
