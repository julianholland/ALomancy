"""training.engine: torchsim (mlip/torchsim_engine.py, torchsim_md.py).

Settings and batching run everywhere. Everything else needs torch-sim
(the optional extra, Python >= 3.12) and runs a real, tiny MACE model
(random weights, built once per session) through both engines: the torch-sim
results must match the ASE calculator's.
"""

import importlib.util
import os
from pathlib import Path

# e3nn 0.4.4 loads its constants at import, under torch >= 2.6's
# weights_only default; the trainers set this too (mlip.md).
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import bulk, molecule
from ase.io import read, write

from alomancy.mlip.base import CalculatorSpec, get_trainer
from alomancy.mlip.torchsim_engine import (
    TORCHSIM_KWARGS_DEFAULTS,
    batch_indices,
    check_torchsim_available,
    resolve_engine,
    resolve_torchsim_kwargs,
    validate_engine,
)

needs_torchsim = pytest.mark.skipif(
    importlib.util.find_spec("torch_sim") is None,
    reason="torch-sim-atomistic not installed (optional extra 'torchsim')",
)

# --- settings --------------------------------------------------------------


@pytest.mark.unit
def test_engine_defaults_to_ase_and_rejects_unknown():
    assert resolve_engine({}) == "ase"
    assert resolve_engine(None) == "ase"
    assert resolve_engine({"engine": "torchsim"}) == "torchsim"
    with pytest.raises(ValueError, match=r"training\.engine must be one of"):
        resolve_engine({"engine": "jax"})


@pytest.mark.unit
@pytest.mark.parametrize(
    "block, match",
    [
        ("big", "must be a mapping"),
        ({"max_atoms": 10}, "unknown key"),
        ({"max_atoms_per_batch": 0}, "positive integer"),
        ({"max_atoms_per_batch": True}, "positive integer"),
        ({"dtype": "float16"}, "dtype must be one of"),
    ],
)
def test_bad_torchsim_kwargs_raise(block, match):
    with pytest.raises(ValueError, match=match):
        resolve_torchsim_kwargs({"torchsim_kwargs": block})


@pytest.mark.unit
def test_torchsim_kwargs_defaults():
    assert resolve_torchsim_kwargs({}) == TORCHSIM_KWARGS_DEFAULTS
    assert resolve_torchsim_kwargs({"torchsim_kwargs": {"dtype": "float32"}}) == {
        **TORCHSIM_KWARGS_DEFAULTS,
        "dtype": "float32",
    }


@pytest.mark.unit
def test_missing_torch_sim_raises_at_construction(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "torch_sim" else real(name, *a),
    )
    with pytest.raises(ImportError, match=r"alomancy\[torchsim\]|Python >= 3.12"):
        check_torchsim_available()
    with pytest.raises(ImportError):
        validate_engine({"engine": "torchsim"}, "mace")
    validate_engine({"engine": "ase"}, "mace")  # the ASE engine needs nothing


@pytest.mark.unit
def test_a_trainer_without_a_torchsim_model_is_rejected():
    from alomancy.mlip.base import ALomancyTrainer
    from alomancy.registry import _REGISTRY, register

    class NoTorchSim(ALomancyTrainer):
        NAME = "no_torchsim_test"

        def fit(self, *a, **k):
            return None

        def model_path(self, fit_dir):
            return Path(fit_dir) / "m"

        def get_calculator(self, model_path, *, device=None):
            return None

    globals()["NoTorchSim"] = NoTorchSim
    register("mlip_trainer", "no_torchsim_test", __name__, trainer_class="NoTorchSim")
    try:
        with pytest.raises(
            ValueError, match="not available for the 'no_torchsim_test'"
        ):
            validate_engine({"engine": "torchsim"}, "no_torchsim_test")
    finally:
        del _REGISTRY["mlip_trainer"]["no_torchsim_test"]


@pytest.mark.unit
def test_a_dtype_the_trainer_cannot_do_raises_at_construction():
    # SevenNet 0.10 models are float32 only; caught before any fit runs.
    with pytest.raises(
        ValueError, match="'float64' is not supported by the 'sevennet'"
    ):
        validate_engine(
            {"engine": "torchsim", "torchsim_kwargs": {"dtype": "float64"}},
            "sevennet",
        )


@pytest.mark.unit
def test_batches_keep_pbc_apart_and_respect_the_atom_limit():
    periodic = [Atoms("Cu" * n, cell=[9, 9, 9], pbc=True) for n in (4, 4, 3, 8, 1)]
    gas = Atoms("O2", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[9, 9, 9], pbc=False)
    structures = [periodic[0], gas, periodic[1], periodic[2], periodic[3], periodic[4]]
    # 4+4 fit in 10, 3 would make 11; 8 alone; the gas molecule alone.
    assert batch_indices(structures, 10) == [[0, 2], [1], [3], [4, 5]]
    # A structure bigger than the limit still gets a batch of its own.
    assert batch_indices([Atoms("Cu" * 20, pbc=True)], 5) == [[0]]


# --- a real (tiny) MACE model -----------------------------------------------


@pytest.fixture(scope="session")
def tiny_mace(tmp_path_factory) -> str:
    """A 2-interaction MACE for Cu and O with random weights, saved as a
    whole-model file the way MACE saves trained models."""
    import torch
    from e3nn import o3

    # MACE tests: skipped in an install without MACE (alomancy[sevennet]).
    modules = pytest.importorskip("mace.modules")

    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(803)
        model = modules.ScaleShiftMACE(
            r_max=4.0,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticInteractionBlock"
            ],
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("8x0e + 8x1o"),
            MLP_irreps=o3.Irreps("8x0e"),
            atomic_energies=np.array([-1.0, -2.0]),
            avg_num_neighbors=8.0,
            atomic_numbers=[8, 29],
            correlation=2,
            gate=torch.nn.functional.silu,
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
        )
        path = tmp_path_factory.mktemp("tiny_mace") / "tiny.model"
        torch.save(model, path)
    finally:
        torch.set_default_dtype(default)
    return str(path)


_CONFIG = {"device": "cpu", "default_dtype": "float64"}
_TS_CONFIG = {**_CONFIG, "engine": "torchsim"}


def _structures() -> list[Atoms]:
    rng = np.random.default_rng(1)
    out = []
    for n in (1, 2, 1):
        a = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((n, 1, 1))
        a[0].symbol = "O"
        a.rattle(0.05, seed=int(rng.integers(1000)))
        out.append(a)
    gas = molecule("O2")
    gas.center(vacuum=4.0)
    gas.pbc = False
    out.insert(1, gas)
    return out


@pytest.mark.unit
@needs_torchsim
def test_static_prediction_matches_the_ase_calculator(tiny_mace):
    from alomancy.mlip.torchsim_engine import static_predict

    trainer = get_trainer("mace", _CONFIG)
    calc = trainer.get_calculator(tiny_mace, device="cpu")
    model = trainer.get_torchsim_model(tiny_mace, device="cpu")
    structures = _structures()
    results = static_predict(model, structures, 20, with_stress=True)
    for atoms, result in zip(structures, results, strict=True):
        ref = atoms.copy()
        ref.calc = calc
        assert result["energy"] == pytest.approx(ref.get_potential_energy(), abs=1e-10)
        np.testing.assert_allclose(result["forces"], ref.get_forces(), atol=1e-10)
        if all(atoms.pbc):
            np.testing.assert_allclose(result["stress"], ref.get_stress(), atol=1e-10)
        else:
            assert "stress" not in result  # no cell volume, no stress


@pytest.mark.unit
@needs_torchsim
def test_one_structure_the_model_cannot_do_costs_only_itself(tiny_mace):
    from alomancy.mlip.torchsim_engine import static_predict

    model = get_trainer("mace", _CONFIG).get_torchsim_model(tiny_mace, device="cpu")
    structures = _structures()
    structures[2][0].symbol = "Pt"  # not in the model
    results = static_predict(model, structures, 100)
    assert isinstance(results[2], Exception)
    assert all(isinstance(r, dict) for i, r in enumerate(results) if i != 2)


@pytest.mark.unit
@needs_torchsim
def test_a_failed_stress_keeps_energy_and_forces(tiny_mace):
    from alomancy.mlip.torchsim_engine import static_predict

    model = get_trainer("mace", _CONFIG).get_torchsim_model(tiny_mace, device="cpu")
    forward = model.forward

    def no_stress(state, **kwargs):
        if model._compute_stress:
            raise RuntimeError("stress failed")
        return forward(state, **kwargs)

    model.forward = no_stress
    results = static_predict(model, _structures(), 100, with_stress=True)
    assert all(isinstance(r, dict) for r in results)
    assert all("stress" not in r and "energy" in r for r in results)


@pytest.mark.unit
@needs_torchsim
def test_committee_prediction_is_the_same_with_either_engine(tiny_mace):
    from alomancy.mlip.predict import predict_with_model

    structures = _structures()
    ase = predict_with_model([a.copy() for a in structures], tiny_mace, "mace", _CONFIG)
    ts = predict_with_model(
        [a.copy() for a in structures], tiny_mace, "mace", _TS_CONFIG
    )
    for key in ("energies", "forces"):
        for a, b in zip(ase[key], ts[key], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-10)
            assert np.shape(a) == np.shape(b)


@pytest.mark.unit
@needs_torchsim
def test_fit_evaluation_is_the_same_with_either_engine(tiny_mace, tmp_path):
    structures = _structures()
    for i, a in enumerate(structures):
        a.info["REF_energy"] = -1.0 * (i + 1)
        a.arrays["REF_forces"] = np.zeros((len(a), 3))
        a.info["global_db_id"] = i
        if all(a.pbc):
            a.info["REF_stresses"] = np.zeros(6)
    split = tmp_path / "test.xyz"
    write(split, structures, format="extxyz")
    for name, config in (("ase", _CONFIG), ("ts", _TS_CONFIG)):
        fit_dir = tmp_path / name
        fit_dir.mkdir()
        get_trainer("mace", config).evaluate(Path(tiny_mace), {"test": split}, fit_dir)
    ase = read(tmp_path / "ase" / "test_pred.xyz", ":")
    ts = read(tmp_path / "ts" / "test_pred.xyz", ":")
    for a, b in zip(ase, ts, strict=True):
        assert a.info["model_energy"] == pytest.approx(
            b.info["model_energy"], abs=1e-10
        )
        np.testing.assert_allclose(
            a.arrays["model_forces"], b.arrays["model_forces"], atol=1e-10
        )
        assert ("model_stress" in a.info) == ("model_stress" in b.info)
        if "model_stress" in a.info:
            np.testing.assert_allclose(
                a.info["model_stress"], b.info["model_stress"], atol=1e-10
            )


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
def test_fire_relaxation_matches_ase(tiny_mace):
    """torch-sim's "ase_fire" flavour is ASE's FIRE with ASE's parameters:
    the same convergence, close step counts (rounding can drift a long
    relaxation by a few steps) and the same minimum."""
    from alomancy.structure_generation.mlip_relax import relax_with_model

    structures = [a for a in _structures() if all(a.pbc)]
    fmax = 0.01
    kwargs = {"fmax": fmax, "steps": 300, "optimizer": "FIRE"}
    ase = relax_with_model(
        [a.copy() for a in structures], tiny_mace, "mace", _CONFIG, **kwargs
    )
    ts = relax_with_model(
        [a.copy() for a in structures], tiny_mace, "mace", _TS_CONFIG, **kwargs
    )
    calc = get_trainer("mace", _CONFIG).get_calculator(tiny_mace, device="cpu")
    for a, b in zip(ase, ts, strict=True):
        assert b.info["mlip_relaxed"] is True
        assert b.info["mlip_relax_converged"] == a.info["mlip_relax_converged"]
        assert abs(b.info["mlip_relax_steps"] - a.info["mlip_relax_steps"]) <= max(
            3, 0.15 * a.info["mlip_relax_steps"]
        )
        if not b.info["mlip_relax_converged"]:
            continue
        relaxed, reference = b.copy(), a.copy()
        relaxed.calc = reference.calc = calc
        assert np.linalg.norm(relaxed.get_forces(), axis=1).max() <= fmax + 1e-9
        assert relaxed.get_potential_energy() == pytest.approx(
            reference.get_potential_energy(), abs=1e-3
        )


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
def test_bfgs_relaxation_converges(tiny_mace):
    """torch-sim's BFGS converges, checked with the ASE calculator, and
    lowers the energy. Not compared with ASE's BFGS: the two take
    different paths on this random-weight model's rough surface, and ASE's
    is sensitive to CPU rounding (173 steps on one machine, no convergence
    in 1000 on CI's)."""
    from alomancy.structure_generation.mlip_relax import relax_with_model

    structures = [a for a in _structures() if all(a.pbc)]
    fmax = 0.01
    ts = relax_with_model(
        [a.copy() for a in structures],
        tiny_mace,
        "mace",
        _TS_CONFIG,
        fmax=fmax,
        steps=1000,
        optimizer="BFGS",
    )
    calc = get_trainer("mace", _CONFIG).get_calculator(tiny_mace, device="cpu")
    for start, b in zip(structures, ts, strict=True):
        assert b.info["mlip_relaxed"] is True
        assert b.info["mlip_relax_converged"] is True
        relaxed, initial = b.copy(), start.copy()
        relaxed.calc = initial.calc = calc
        assert np.linalg.norm(relaxed.get_forces(), axis=1).max() <= fmax + 1e-9
        assert relaxed.get_potential_energy() <= initial.get_potential_energy() + 1e-9


# --- MD ---------------------------------------------------------------------


def _seeds() -> list[Atoms]:
    seeds = []
    for i, reps in enumerate(((1, 1, 1), (2, 1, 1), (1, 1, 1))):
        a = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(reps)
        a[0].symbol = "O"
        a.info["job_id"] = i
        a.info["md_seed"] = 10 + i
        a.info["config_type"] = "init_MP"
        seeds.append(a)
    return seeds


_JOB = {"name": "structure_generation", "num_of_structures_to_generate": 6}
_MD = {
    "steps": 40,
    "temperature": 300,
    "timestep_fs": 1.0,
    "equilibration_steps": 5,
    "traj_interval": 10,
    "snapshot_oversample": 2,
}


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_batched_md_writes_each_run_like_run_md(tiny_mace, tmp_path, ensemble):
    from alomancy.structure_generation.md.md_wfl import md_snapshot_interval
    from alomancy.structure_generation.md.torchsim_md import run_md_batched

    seeds = _seeds()
    out_dirs = [str(tmp_path / f"md_output_{i}") for i in range(3)]
    spec = CalculatorSpec("mace", _TS_CONFIG, tiny_mace)
    run_md_batched(_JOB, seeds, 3, out_dirs, spec, ensemble=ensemble, **_MD)
    interval = md_snapshot_interval(
        _JOB,
        total_md_runs=3,
        steps=40,
        ensemble=ensemble,
        traj_interval=10,
        snapshot_oversample=2,
        equilibration_steps=5,
        equilibration_temperature=300.0,
    )
    for i, out_dir in enumerate(out_dirs):
        frames = read(Path(out_dir, "structure_generation.xyz"), ":")
        assert [a.info["md_frame"] for a in frames] == list(range(0, 40, interval))
        assert all(a.info["job_id"] == i for a in frames)
        assert all(a.info["config_type"] == "init_MP" for a in frames)
        assert len(frames[0]) == len(seeds[i])
        traj = read(Path(out_dir, "md_trajectory.xyz"), ":")
        assert [a.info["md_frame"] for a in traj] == [0, 10, 20, 30, 40]
        moved = np.abs(frames[-1].positions - frames[0].positions).max()
        assert moved > 1e-3
        cells = {round(a.get_volume(), 8) for a in frames}
        if ensemble == "nvt":
            assert len(cells) == 1
        else:
            assert len(cells) > 1  # the barostat moves the cell


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
def test_seeds_with_different_pbc_run_as_separate_batches(tiny_mace, tmp_path):
    from alomancy.structure_generation.md.torchsim_md import run_md_batched

    seeds = _seeds()
    gas = molecule("O2")
    gas.center(vacuum=4.0)
    gas.pbc = False
    gas.info.update(job_id=1, md_seed=11, config_type="init_MP")
    seeds[1] = gas
    out_dirs = [str(tmp_path / f"md_output_{i}") for i in range(3)]
    spec = CalculatorSpec("mace", _TS_CONFIG, tiny_mace)
    run_md_batched(_JOB, seeds, 3, out_dirs, spec, **_MD)
    for i, seed in enumerate(seeds):
        frames = read(Path(out_dirs[i], "structure_generation.xyz"), ":")
        assert len(frames) > 1
        assert all(tuple(a.pbc) == tuple(seed.pbc) for a in frames)
        assert all(len(a) == len(seed) for a in frames)


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
def test_a_seed_the_model_cannot_do_stops_only_its_own_run(tiny_mace, tmp_path):
    from alomancy.structure_generation.md.torchsim_md import run_md_batched

    seeds = _seeds()
    seeds[1][0].symbol = "Pt"  # not in the model
    out_dirs = [str(tmp_path / f"md_output_{i}") for i in range(3)]
    spec = CalculatorSpec("mace", _TS_CONFIG, tiny_mace)
    run_md_batched(_JOB, seeds, 3, out_dirs, spec, **_MD)
    assert not Path(out_dirs[1], "structure_generation.xyz").exists()
    for i in (0, 2):
        assert len(read(Path(out_dirs[i], "structure_generation.xyz"), ":")) > 1


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
def test_a_run_with_huge_forces_stops_after_its_frame_is_recorded(tiny_mace, tmp_path):
    from alomancy.structure_generation.md.torchsim_md import run_md_batched

    seeds = _seeds()
    # Two atoms almost on top of each other: forces far above 1000 eV/A.
    seeds[2].positions[1] = seeds[2].positions[0] + [0.01, 0, 0]
    out_dirs = [str(tmp_path / f"md_output_{i}") for i in range(3)]
    spec = CalculatorSpec("mace", _TS_CONFIG, tiny_mace)
    md = {**_MD, "equilibration_steps": 0}
    run_md_batched(_JOB, seeds, 3, out_dirs, spec, **md)
    stopped = read(Path(out_dirs[2], "structure_generation.xyz"), ":")
    forces = get_trainer("mace", _CONFIG).get_calculator(tiny_mace, device="cpu")
    first = stopped[0].copy()
    first.calc = forces
    if np.abs(first.get_forces()).max() > 1000:
        assert len(stopped) == 1  # recorded, then stopped
    for i in (0, 1):
        assert len(read(Path(out_dirs[i], "structure_generation.xyz"), ":")) > 1


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
def test_thermostat_holds_the_temperature(tiny_mace, tmp_path):
    """Langevin with the same friction as ASE (inverse ASE time units),
    strong enough here to heat from rest within the run."""
    from alomancy.structure_generation.md.torchsim_md import run_md_batched

    seeds = [bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 1, 1)) for _ in range(2)]
    for i, a in enumerate(seeds):
        a.info["job_id"] = i
    out_dirs = [str(tmp_path / f"md_output_{i}") for i in range(2)]
    spec = CalculatorSpec("mace", _TS_CONFIG, tiny_mace)
    job = {"name": "structure_generation", "num_of_structures_to_generate": 30}
    run_md_batched(
        job,
        seeds,
        2,
        out_dirs,
        spec,
        steps=300,
        temperature=500,
        timestep_fs=2.0,
        friction=0.2,
        snapshot_oversample=1,
    )
    temps = []
    for out_dir in out_dirs:
        frames = read(Path(out_dir, "structure_generation.xyz"), ":")[5:]
        temps += [a.get_kinetic_energy() / (1.5 * units.kB * len(a)) for a in frames]
    assert 300 < np.mean(temps) < 700


# --- SevenNet: sevenn's own torch-sim model (sevenn >= 0.13) -----------------


@pytest.fixture(scope="session")
def tiny_sevennet(tmp_path_factory) -> str:
    """A 1-layer SevenNet for Cu and O, trained 2 epochs by the trainer,
    so the file is the slim checkpoint train() keeps."""
    pytest.importorskip("sevenn.torchsim")  # sevenn >= 0.12.1 (alomancy[sevennet])
    root = tmp_path_factory.mktemp("tiny_sevennet")
    rng = np.random.default_rng(3)
    frames = []
    for i in range(6):
        a = bulk("Cu", "fcc", a=3.61, cubic=True)
        a[0].symbol = "O"
        a.rattle(0.05, seed=i)
        a.info["REF_energy"] = float(rng.normal(-10.0, 0.1))
        a.arrays["REF_forces"] = rng.normal(0.0, 0.1, (len(a), 3))
        a.info["REF_stress"] = rng.normal(0.0, 0.01, 6)
        a.info["config_type"] = "bulk"
        frames.append(a)
    paths = {}
    for tag, part in (
        ("train", frames[:4]),
        ("valid", frames[4:5]),
        ("test", frames[5:]),
    ):
        paths[tag] = str(root / f"{tag}.xyz")
        write(paths[tag], part, format="extxyz")
    trainer = get_trainer(
        "sevennet",
        {
            "sevennet_kwargs": {
                "model": {"channel": 4, "lmax": 1, "num_convolution_layer": 1},
                "train": {"epoch": 2, "device": "cpu", "is_train_stress": True},
            }
        },
    )
    model = trainer.train(
        paths["train"],
        paths["valid"],
        paths["test"],
        803,
        fit_dir=root / "fit",
        elements=["Cu", "O"],
        isolated_atom_energies={"Cu": -0.1, "O": -0.2},
    )
    assert model is not None
    return model


_SEVENNET_CONFIG = {"sevennet_kwargs": {"train": {"device": "cpu"}}}


@pytest.mark.unit
@pytest.mark.slow  # trains the tiny model once per session
@needs_torchsim
def test_sevennet_static_prediction_matches_the_ase_calculator(tiny_sevennet):
    """sevenn builds its graphs with torch-sim's neighbour list, not the
    calculator's: the two must still agree (float32), stress sign included."""
    from alomancy.mlip.torchsim_engine import static_predict

    trainer = get_trainer("sevennet", _SEVENNET_CONFIG)
    calc = trainer.get_calculator(tiny_sevennet, device="cpu")
    model = trainer.get_torchsim_model(tiny_sevennet, device="cpu")
    structures = _structures()
    results = static_predict(model, structures, 20, with_stress=True)
    for atoms, result in zip(structures, results, strict=True):
        ref = atoms.copy()
        ref.calc = calc
        assert result["energy"] == pytest.approx(ref.get_potential_energy(), abs=1e-4)
        np.testing.assert_allclose(result["forces"], ref.get_forces(), atol=1e-5)
        if all(atoms.pbc):
            np.testing.assert_allclose(result["stress"], ref.get_stress(), atol=1e-6)
        else:
            assert "stress" not in result  # no cell volume, no stress


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
def test_sevennet_structure_it_cannot_do_costs_only_itself(tiny_sevennet):
    from alomancy.mlip.torchsim_engine import static_predict

    model = get_trainer("sevennet", _SEVENNET_CONFIG).get_torchsim_model(
        tiny_sevennet, device="cpu"
    )
    structures = _structures()
    structures[2][0].symbol = "Pt"  # not in the model
    results = static_predict(model, structures, 100)
    assert isinstance(results[2], Exception)
    assert all(isinstance(r, dict) for i, r in enumerate(results) if i != 2)


@pytest.mark.unit
@pytest.mark.slow
@needs_torchsim
@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_sevennet_batched_md_runs(tiny_sevennet, tmp_path, ensemble):
    """Batched MD through the torch-sim engine with SevenNet (NPT runs on
    its stress): every run writes its frames, and the barostat moves the
    cell."""
    from alomancy.structure_generation.md.torchsim_md import run_md_batched

    seeds = _seeds()
    out_dirs = [str(tmp_path / f"md_output_{i}") for i in range(3)]
    config = {**_SEVENNET_CONFIG, "engine": "torchsim"}
    spec = CalculatorSpec("sevennet", config, tiny_sevennet)
    run_md_batched(_JOB, seeds, 3, out_dirs, spec, ensemble=ensemble, **_MD)
    for i, out_dir in enumerate(out_dirs):
        frames = read(Path(out_dir, "structure_generation.xyz"), ":")
        assert frames and all(a.info["job_id"] == i for a in frames)
        assert np.abs(frames[-1].positions - frames[0].positions).max() > 1e-3
        cells = {round(a.get_volume(), 8) for a in frames}
        assert (len(cells) == 1) if ensemble == "nvt" else (len(cells) > 1)
