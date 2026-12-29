"""EZGA's structure_generator entry points: restart files, seed choice,
moving an unfinished search aside, and one real (tiny) EZGA search read
back from its database."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read, write

from alomancy.mlip.base import ALomancyTrainer, CalculatorSpec
from alomancy.structure_generation.ezga import generate_structures as ezga
from alomancy.structure_generation.ezga.generate_structures import (
    generate,
    output_paths,
    read_existing_result,
    validate_kwargs,
)

_ELEMENTS = ["Cu"]
_SG_DIR = Path("results/al_loop_0/structure_generation")


def _assert_finalized(ezga_dir: Path) -> None:
    """Every database run_ezga leaves is one rollback-mode file (header
    byte 18 == 1) with no -wal/-shm that a mid-run copy could leave stale
    (issue #99)."""
    databases = list(ezga_dir.rglob("db_index.sqlite"))
    assert databases
    for sqlite_path in databases:
        assert sqlite_path.read_bytes()[18] == 1, sqlite_path
        assert not list(sqlite_path.parent.glob("db_index.sqlite-*")), sqlite_path


class _EMTTrainer(ALomancyTrainer):
    """Backend-free trainer: the "model" is ASE's EMT."""

    NAME = "emt_ezga"
    KWARGS_KEY = "emt_ezga_kwargs"

    def model_path(self, fit_dir):
        return Path(fit_dir) / "emt.model"

    def get_calculator(self, model_path, *, device=None):
        return EMT()

    def fit(self, *args, **kwargs):  # pragma: no cover -- never trained here
        raise NotImplementedError


@pytest.fixture
def emt_spec():
    from alomancy.registry import _REGISTRY, register

    register("mlip_trainer", "emt_ezga", __name__, trainer_class="_EMTTrainer")
    yield CalculatorSpec(trainer="emt_ezga", trainer_config={}, model_path="emt.model")
    _REGISTRY["mlip_trainer"].pop("emt_ezga", None)


def _cu_seeds(n):
    seeds = []
    for i in range(n):
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
        atoms.rattle(0.02, seed=i)
        seeds.append(atoms)
    return seeds


def _sg(to_generate=5, **ezga_kwargs):
    sg = {
        "generator": "ezga",
        "num_of_structures_to_generate": to_generate,
        "ezga_kwargs": {
            "max_generations": 2,
            "multiobjective": {"size": 4},
            "local": True,
            **ezga_kwargs,
        },
    }
    validate_kwargs(sg, elements=_ELEMENTS, seed=803)
    return sg


def _generate(seeds, spec, sg):
    return generate(
        seeds,
        spec,
        sg,
        base_name="al_loop_0",
        name="structure_generation",
        hpc={},
        max_time="1h",
        elements=_ELEMENTS,
        seed=803,
    )


@pytest.mark.unit
def test_output_paths_is_the_candidates_file():
    assert output_paths({}, base_name="al_loop_0", name="structure_generation") == [
        _SG_DIR / "ezga" / "ezga_candidates.xyz"
    ]


@pytest.mark.unit
def test_read_existing_result_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="No cached EZGA result"):
        read_existing_result({}, base_name="al_loop_0", name="structure_generation")


@pytest.mark.unit
def test_an_empty_candidates_file_reads_as_no_structures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _SG_DIR / "ezga" / "ezga_candidates.xyz"
    path.parent.mkdir(parents=True)
    path.write_text("")
    assert (
        read_existing_result({}, base_name="al_loop_0", name="structure_generation")
        == []
    )


@pytest.mark.unit
def test_cached_candidates_are_returned_without_a_search(
    tmp_path, monkeypatch, emt_spec
):
    monkeypatch.chdir(tmp_path)
    path = _SG_DIR / "ezga" / "ezga_candidates.xyz"
    path.parent.mkdir(parents=True)
    write(path, _cu_seeds(3), format="extxyz")
    monkeypatch.setattr(ezga, "run_ezga", lambda **_: pytest.fail("searched again"))
    assert len(_generate(_cu_seeds(2), emt_spec, _sg())) == 3


@pytest.mark.unit
def test_seeds_are_capped_and_never_padded(tmp_path, monkeypatch, emt_spec):
    monkeypatch.chdir(tmp_path)
    calls = {}

    def fake_run(*, seeds, output_dir, **_):
        calls["seeds"] = seeds
        raise RuntimeError("stop after seeding")

    monkeypatch.setattr(ezga, "run_ezga", fake_run)
    sg = _sg(structure_selection_kwargs={"num_of_seeds": 8})
    with pytest.raises(RuntimeError, match="stop after seeding"):
        _generate(_cu_seeds(3), emt_spec, sg)
    assert len(calls["seeds"]) == 3  # pool of 3 < num_of_seeds, no duplicates
    assert len(read(_SG_DIR / "ezga_seeds.xyz", ":")) == 3

    sg = _sg(structure_selection_kwargs={"num_of_seeds": 2})
    (_SG_DIR / "ezga_seeds.xyz").unlink()
    with pytest.raises(RuntimeError):
        _generate(_cu_seeds(5), emt_spec, sg)
    assert len(calls["seeds"]) == 2


@pytest.mark.unit
def test_no_seed_structures_raises(tmp_path, monkeypatch, emt_spec):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="no seed structures"):
        _generate([], emt_spec, _sg())


@pytest.mark.unit
def test_an_unfinished_search_is_moved_aside(tmp_path, monkeypatch, emt_spec):
    monkeypatch.chdir(tmp_path)
    stale = _SG_DIR / "ezga" / "db"
    stale.mkdir(parents=True)
    (stale / "marker").write_text("old")

    def fake_run(*, output_dir, **_):
        assert not Path(output_dir).exists()
        raise RuntimeError("stop")

    monkeypatch.setattr(ezga, "run_ezga", fake_run)
    with pytest.raises(RuntimeError, match="stop"):
        _generate(_cu_seeds(2), emt_spec, _sg())
    [moved] = list(_SG_DIR.glob("ezga.failed_*"))
    assert (moved / "db" / "marker").read_text() == "old"


@pytest.mark.integration
@pytest.mark.slow
def test_a_real_search_is_read_back_from_ezgas_database(
    tmp_path, monkeypatch, emt_spec
):
    """A real 2-generation, population-4 EZGA search with EMT: the
    candidates are the offspring in EZGA's database (no seeds), newest
    generations first, capped at num_of_structures_to_generate, with no
    DFT labels; a rerun returns the cache."""
    monkeypatch.chdir(tmp_path)
    seeds = _cu_seeds(2)
    # Short relaxations: fully relaxed, this tiny Cu cell falls back into the
    # same minima, which EZGA's duplicate filter drops.
    sg = _sg(to_generate=5, simulator={"calculator": {"steps_max": 5}})

    candidates = _generate(seeds, emt_spec, sg)

    assert (_SG_DIR / "ezga" / "db" / "db_index.sqlite").exists()
    _assert_finalized(_SG_DIR / "ezga")
    assert len(candidates) == 5
    for atoms in candidates:
        assert "ezga_generation" in atoms.info
        assert not any(key.startswith("REF_") for key in atoms.info)
        assert "REF_forces" not in atoms.arrays
        assert atoms.info["config_type"] == "al_loop_0_structure_generation"
    all_generations = ezga.read_offspring(_SG_DIR / "ezga" / "db")
    newest = max(a.info["ezga_generation"] for a in all_generations)
    n_newest = sum(a.info["ezga_generation"] == newest for a in all_generations)
    assert sum(a.info["ezga_generation"] == newest for a in candidates) == min(
        n_newest, 5
    )

    cached = read(_SG_DIR / "ezga" / "ezga_candidates.xyz", ":")
    assert len(cached) == 5
    monkeypatch.setattr(ezga, "run_ezga", lambda **_: pytest.fail("searched again"))
    assert len(_generate(seeds, emt_spec, sg)) == 5
    assert isinstance(candidates[0], Atoms)


@pytest.mark.unit
def test_report_section_reads_the_ezga_summary():
    from alomancy.analysis.report.sections import ezga_section

    stats = {"events": {"data": {}}}
    assert ezga_section(stats, base_name="b", plots_dir=None, config={}) is None
    stats["events"]["data"]["ezga_summary"] = [
        {
            "seeds": 4,
            "generations": 3,
            "generated": 40,
            "candidates": 20,
            "oldest_generation_used": 1,
        }
    ]
    config = {"structure_generation": _sg()}
    section = ezga_section(stats, base_name="b", plots_dir=None, config=config)
    text = "\n".join(section.lines)
    assert "Seeds: 4, generations run: 3" in text
    assert "max_generations 2, population 4" in text
    assert "Structures generated: 40, taken as candidates: 20" in text
    assert "mutation_rattle" in text


@pytest.mark.integration
@pytest.mark.slow
def test_a_hise_search_is_read_from_the_last_stage_only(
    tmp_path, monkeypatch, emt_spec
):
    """Two HiSE stages, 1x1x1 then 2x1x1 with an MD burst (the EZGA wiki's
    pattern): the candidates are the last stage's own offspring, not the
    earlier stage's structures carried (tiled) into its database."""
    monkeypatch.chdir(tmp_path)
    sg = _sg(
        to_generate=4,
        hise={
            "supercells": [[1, 1, 1], [2, 1, 1]],
            "overrides": {
                "max_generations": [2, 1],
                "simulator.calculator": [{}, {"nvt_steps": 5, "T": [300, 600]}],
            },
        },
    )

    candidates = _generate(_cu_seeds(2), emt_spec, sg)

    ezga_dir = _SG_DIR / "ezga"
    first, last = sorted(p for p in ezga_dir.glob("supercell_*") if p.is_dir())
    assert last.name == "supercell_2_1_1"
    _assert_finalized(ezga_dir)
    # The 4-atom seeds were tiled 2x1x1 (8 atoms) before the last stage
    # mutated them by at most an atom or two.
    assert min(len(a) for a in candidates) > 4
    last_stage = ezga.read_offspring(last)
    first_stage = ezga.read_offspring(first)
    assert len(candidates) == 4
    assert max(a.info["ezga_generation"] for a in last_stage) <= 1
    # The last stage's database also holds the first stage's structures,
    # with their own (older) generation numbers; none of them is read.
    from alomancy.database.global_database import read_storage

    assert len(read_storage(last)) > len(last_stage) + len(_cu_seeds(2)) - 1
    assert all(not any(k.startswith("REF_") for k in a.info) for a in candidates)
    assert first_stage


@pytest.mark.integration
@pytest.mark.slow
def test_molecules_are_added_to_a_slab_seed_that_keeps_its_surface_settings(
    tmp_path, monkeypatch, emt_spec
):
    """A frozen 1x1 Pd(111) slab from the surface initialisation, widened to
    fit a molecule, explored by adding and removing benzene (EMT: Pd, C,
    H): every candidate is the slab plus whole benzenes, keeps the slab's
    pbc, domain and dipole correction, and the seed's frozen atoms didn't
    stop EZGA reading it."""
    from collections import Counter

    from alomancy.initialize.surfaces import SURFACE_KWARGS_DEFAULTS, build_slabs

    monkeypatch.chdir(tmp_path)
    pd = bulk("Pd", "fcc", a=3.94)
    pd.info["dft_input_digest"] = "pd"
    [slab] = [
        s
        for s in build_slabs(pd, {**SURFACE_KWARGS_DEFAULTS, "enabled": True})
        if s.info["miller_index"] == "1 1 1"
    ]
    assert slab.constraints
    module = "alomancy.structure_generation.ezga.generate_structures."
    benzene = "smiles-c1ccccc1"
    elements = ["Pd", "C", "H"]
    sg = {
        "generator": "ezga",
        "num_of_structures_to_generate": 4,
        "ezga_kwargs": {
            "max_generations": 3,
            "multiobjective": {"size": 4},
            "local": True,
            "structure_selection_kwargs": {"min_cell_width": 9.0},
            "simulator": {"calculator": {"steps_max": 3}},
            "atom_mutation_elements": [],
            "extra_mutation_funcs": [
                {"type": module + "mutation_add_adsorbate", "molecule": benzene},
                {
                    "type": module + "bounded_mutation_remove_molecule",
                    "molecule": benzene,
                },
            ],
        },
    }
    validate_kwargs(sg, elements=elements, seed=803)

    candidates = generate(
        [slab],
        emt_spec,
        sg,
        base_name="al_loop_0",
        name="structure_generation",
        hpc={},
        max_time="1h",
        elements=elements,
        seed=803,
    )

    [seed] = read(_SG_DIR / "ezga_seeds.xyz", ":")
    assert len(seed) == 16 * len(slab)  # 4x4: 9.5 Å across
    assert candidates
    for atoms in candidates:
        counts = Counter(atoms.get_chemical_symbols())
        assert counts["Pd"] == len(seed)
        assert counts["C"] == counts["H"] and counts["C"] % 6 == 0
        assert list(atoms.pbc) == [True, True, False]
        assert atoms.info["domain"] == "surface"
        assert atoms.info["dipole_correction"] is True
    offspring = ezga.read_offspring(_SG_DIR / "ezga" / "db")
    assert any("C" in a.get_chemical_symbols() for a in offspring)


@pytest.mark.integration
@pytest.mark.slow
def test_only_the_surface_layer_of_a_slab_changes(tmp_path, monkeypatch, emt_spec):
    """Pd adatoms added and top-layer Pd removed, benzene added and
    removed; the default rattle kept off the slab's centre and the model
    relaxation freezing it: every candidate keeps the seed's central
    layers, unmoved wherever the cell wasn't strained."""
    from collections import Counter

    from ase.geometry import get_distances

    from alomancy.initialize.surfaces import SURFACE_KWARGS_DEFAULTS, build_slabs
    from alomancy.utils.slab_layers import layer_mask

    monkeypatch.chdir(tmp_path)
    pd = bulk("Pd", "fcc", a=3.94)
    pd.info["dft_input_digest"] = "pd"
    [slab] = [
        s
        for s in build_slabs(pd, {**SURFACE_KWARGS_DEFAULTS, "enabled": True})
        if s.info["miller_index"] == "1 1 1"
    ]
    module = "alomancy.structure_generation.ezga.generate_structures."
    layers = "alomancy.structure_generation.ezga.constraints.slab_layers"
    centre = {"type": layers, "region": "centre", "elements": ["Pd"]}
    benzene = "smiles-c1ccccc1"
    elements = ["Pd", "C", "H"]
    sg = {
        "generator": "ezga",
        "num_of_structures_to_generate": 12,
        "ezga_kwargs": {
            "max_generations": 4,
            "multiobjective": {"size": 6},
            "local": True,
            "structure_selection_kwargs": {"min_cell_width": 9.0},
            "simulator": {"calculator": {"steps_max": 3, "constraints": [centre]}},
            "atom_mutation_elements": [],
            "atom_mutation_constraints": [{**centre, "invert": True}],
            "extra_mutation_funcs": [
                {"type": module + "mutation_add_adsorbate", "molecule": benzene},
                {
                    "type": module + "bounded_mutation_remove_molecule",
                    "molecule": benzene,
                },
                {
                    "type": module + "mutation_add_adsorbate",
                    "molecule": "Pd",
                    "surface_elements": ["Pd"],
                },
                {
                    "type": module + "bounded_mutation_remove",
                    "species": "Pd",
                    "constraints": [
                        {"type": layers, "region": "top", "elements": ["Pd"]}
                    ],
                },
            ],
        },
    }
    validate_kwargs(sg, elements=elements, seed=1)

    candidates = generate(
        [slab],
        emt_spec,
        sg,
        base_name="al_loop_0",
        name="structure_generation",
        hpc={},
        max_time="1h",
        elements=elements,
        seed=1,
    )

    def central(atoms):
        mask = layer_mask(
            atoms.get_chemical_symbols(),
            atoms.positions,
            atoms.cell.array,
            region="centre",
            elements=["Pd"],
        )
        return atoms.positions[mask]

    [seed] = read(_SG_DIR / "ezga_seeds.xyz", ":")
    seed_centre = central(seed)
    pd_counts = set()
    unstrained = 0
    for atoms in candidates:
        assert len(central(atoms)) == len(seed_centre)
        pd_counts.add(Counter(atoms.get_chemical_symbols())["Pd"])
        if np.allclose(atoms.cell, seed.cell):
            unstrained += 1
            _, d = get_distances(
                central(atoms), seed_centre, cell=atoms.cell, pbc=[True, True, False]
            )
            assert d.min(axis=1).max() < 1e-6
    assert unstrained
    assert pd_counts - {len(seed)}  # an adatom or a vacancy somewhere
