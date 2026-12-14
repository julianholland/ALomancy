"""MD in LAMMPS through ML-IAP (structure_generation/md/lammps_md.py,
training.engine: lammps).

Needs a LAMMPS Python module built with KOKKOS, PYTHON and ML-IAP with
Python (skipped without one, as on CI; a KOKKOS OpenMP build runs these on
the CPU). Each backend's tiny model (tests/mlip_train_tests/
test_torchsim_engine.py) runs through LAMMPS and through its ASE calculator:
a single point must agree, and MD must write run_md's files.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read
from tests.mlip_train_tests.test_torchsim_engine import (  # noqa: F401
    tiny_mace,
    tiny_sevennet,
)

from alomancy.mlip.base import CalculatorSpec, get_trainer


def _has_lammps_mliap() -> bool:
    if importlib.util.find_spec("lammps") is None:
        return False
    from alomancy.mlip.lammps_engine import probe

    return bool(probe()["ok"])


needs_lammps = pytest.mark.skipif(
    not _has_lammps_mliap(),
    reason="no LAMMPS with KOKKOS, PYTHON and ML-IAP (Python) here",
)

_MACE_CONFIG = {"device": "cpu", "default_dtype": "float64", "engine": "lammps"}
_SEVENNET_CONFIG = {"sevennet_kwargs": {"train": {"device": "cpu"}}, "engine": "lammps"}


def _orthorhombic() -> Atoms:
    a = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 1, 1))
    a[0].symbol = "O"
    a.rattle(0.05, seed=1)
    return a


def _triclinic() -> Atoms:
    """A sheared cell whose first vector is not along x: LAMMPS must rotate
    it, and the forces must come back in the seed's orientation."""
    a = bulk("Cu", "fcc", a=3.61).repeat((2, 2, 2))  # primitive: triclinic
    a[3].symbol = "O"
    a.rotate(23, "z", rotate_cell=True)
    a.rotate(11, "x", rotate_cell=True)
    a.rattle(0.05, seed=2)
    return a


def _backends(request) -> tuple[str, dict, str]:
    name = request.param
    if name == "mace":
        return name, _MACE_CONFIG, request.getfixturevalue("tiny_mace")
    return name, _SEVENNET_CONFIG, request.getfixturevalue("tiny_sevennet")


@pytest.fixture(params=["mace", "sevennet"])
def backend(request):
    return _backends(request)


@pytest.mark.unit
@pytest.mark.slow
@needs_lammps
@pytest.mark.parametrize("make", [_orthorhombic, _triclinic], ids=["ortho", "tri"])
def test_single_point_matches_the_ase_calculator(backend, make):
    from alomancy.structure_generation.md.lammps_md import kokkos_args, single_point

    name, config, model_path = backend
    args = kokkos_args()
    trainer = get_trainer(name, config)
    atoms = make()
    energy, forces = single_point(
        atoms, trainer.get_lammps_mliap_model(model_path), args
    )
    ref = atoms.copy()
    ref.calc = trainer.get_calculator(model_path, device="cpu")
    tol = 1e-8 if name == "mace" else 1e-4  # SevenNet is float32
    assert energy == pytest.approx(ref.get_potential_energy(), abs=tol * len(atoms))
    np.testing.assert_allclose(forces, ref.get_forces(), atol=tol * 10)


_JOB = {"name": "structure_generation", "num_of_structures_to_generate": 4}
_MD = {
    "steps": 40,
    "temperature": 600,
    "timestep_fs": 1.0,
    "traj_interval": 10,
    "snapshot_oversample": 2,
    "equilibration_steps": 5,
}


@pytest.mark.unit
@pytest.mark.slow
@needs_lammps
@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_md_writes_run_mds_files(backend, tmp_path, ensemble):
    from alomancy.structure_generation.md.lammps_md import run_md_lammps_with_spec
    from alomancy.structure_generation.md.md_wfl import md_snapshot_interval

    name, config, model_path = backend
    seed = _triclinic()
    seed.info.update(job_id=0, md_seed=7, config_type="init_MP")
    out_dir = tmp_path / "md_output_0"
    run_md_lammps_with_spec(
        _JOB,
        seed,
        1,
        str(out_dir),
        CalculatorSpec(name, config, model_path),
        ensemble=ensemble,
        **_MD,
    )
    interval = md_snapshot_interval(
        _JOB,
        total_md_runs=1,
        steps=40,
        ensemble=ensemble,
        traj_interval=10,
        snapshot_oversample=2,
        equilibration_steps=5,
        equilibration_temperature=300.0,
    )
    frames = read(Path(out_dir, "structure_generation.xyz"), ":")
    assert [a.info["md_frame"] for a in frames] == list(range(0, 40, interval))
    assert all(a.info["config_type"] == "init_MP" for a in frames)
    assert frames[0].get_chemical_symbols() == seed.get_chemical_symbols()
    traj = read(Path(out_dir, "md_trajectory.xyz"), ":")
    assert [a.info["md_frame"] for a in traj] == [0, 10, 20, 30, 40]
    assert np.abs(frames[-1].positions - frames[0].positions).max() > 1e-3
    volumes = {round(a.get_volume(), 6) for a in frames}
    if ensemble == "nvt":
        assert len(volumes) == 1
        # The seed's own cell, in its own orientation.
        np.testing.assert_allclose(frames[-1].cell.array, seed.cell.array, atol=1e-8)
    else:
        assert len(volumes) > 1  # the barostat moves the cell


@pytest.mark.unit
@pytest.mark.slow
@needs_lammps
def test_a_seed_the_model_cannot_do_records_nothing(backend, tmp_path):
    """An element outside the model fails at pair_coeff: that run records
    nothing (generate() replaces its seed), and nothing raises."""
    from alomancy.structure_generation.md.lammps_md import run_md_lammps_with_spec

    name, config, model_path = backend
    seed = _orthorhombic()
    seed[1].symbol = "Pt"
    seed.info.update(job_id=0, md_seed=3)
    out_dir = tmp_path / "md_output_0"
    run_md_lammps_with_spec(
        _JOB, seed, 1, str(out_dir), CalculatorSpec(name, config, model_path), **_MD
    )
    assert not Path(out_dir, "structure_generation.xyz").exists()


def _thermo_temperatures(log: Path) -> list[float]:
    """The temp column of every thermo row in a LAMMPS log."""
    temperatures, columns = [], None
    for line in log.read_text().splitlines():
        words = line.split()
        if words[:2] == ["Step", "Temp"]:
            columns = words
            continue
        if columns and len(words) == len(columns):
            try:
                temperatures.append(float(words[columns.index("Temp")]))
            except ValueError:
                columns = None
        elif columns:
            columns = None
    return temperatures


@pytest.mark.unit
@pytest.mark.slow
@needs_lammps
def test_thermostat_holds_the_temperature(request, tmp_path):
    """ASE's friction (per ASE time unit) becomes LAMMPS's damp (ps): with
    the conversion right, the Langevin thermostat holds the target."""
    from alomancy.structure_generation.md.lammps_md import run_md_lammps_with_spec

    model_path = request.getfixturevalue("tiny_mace")
    seed = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((3, 3, 3))
    seed[0].symbol = "O"
    seed.info.update(job_id=0, md_seed=11)
    out_dir = tmp_path / "md_output_0"
    job = {"name": "structure_generation", "num_of_structures_to_generate": 30}
    run_md_lammps_with_spec(
        job,
        seed,
        1,
        str(out_dir),
        CalculatorSpec("mace", _MACE_CONFIG, model_path),
        steps=600,
        temperature=500,
        timestep_fs=1.0,
        friction=0.05,
        snapshot_oversample=1,
    )
    temperatures = _thermo_temperatures(out_dir / "structure_generation_0.lammps.log")
    late = temperatures[len(temperatures) // 2 :]
    assert len(late) >= 10
    assert np.mean(late) == pytest.approx(500, rel=0.15)
