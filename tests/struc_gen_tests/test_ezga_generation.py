"""EZGA settings: the defaults, the merge with the user's EZGA config, the
construction-time check (validate_kwargs) and the helpers EZGA calls."""

import logging
from collections import Counter

import numpy as np
import pytest
from ase import Atoms

from alomancy.structure_generation.ezga.generate_structures import (
    _bounded,
    _merge,
    _resolve,
    most_recent,
    objective_energy_per_atom,
    validate_kwargs,
)

_ELEMENTS = ["Cu", "O"]


class _Dataset:
    def get_all_energies(self):
        return np.array([-10.0, -30.0])

    def get_all_compositions(self, return_species=False):
        compositions = np.array([[2], [5]])
        if return_species:
            return compositions, ["Cu"]
        return compositions


def _sg(ezga_kwargs=None, to_generate=20, max_generations=10, **extra):
    """A small search (size 4) by default; max_generations=None leaves
    both settings to the defaults."""
    base = (
        {}
        if max_generations is None
        else {"max_generations": max_generations, "multiobjective": {"size": 4}}
    )
    return {
        "generator": "ezga",
        "num_of_structures_to_generate": to_generate,
        "ezga_kwargs": {**base, **(ezga_kwargs or {})},
        **extra,
    }


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def ezga_events():
    handler = _Capture()
    logger = logging.getLogger("alomancy.structure_generation.ezga.generate_structures")
    logger.addHandler(handler)
    yield handler.records
    logger.removeHandler(handler)


@pytest.mark.unit
def test_objective_energy_per_atom():
    objective = objective_energy_per_atom()

    np.testing.assert_allclose(objective(_Dataset()), [-5.0, -6.0])


@pytest.mark.unit
def test_objective_energy_per_atom_accepts_unevaluated_seeds():
    class DatasetWithNan(_Dataset):
        def get_all_energies(self):
            return np.array([np.nan, -30.0])

    objective = objective_energy_per_atom()

    np.testing.assert_allclose(objective(DatasetWithNan()), [0.0, -6.0])


@pytest.mark.unit
def test_merge_is_per_key_for_dicts_and_replaces_lists():
    defaults = {"a": {"x": 1, "y": {"z": 2}}, "l": [1, 2], "s": 1}
    merged = _merge(defaults, {"a": {"y": {"w": 3}}, "l": [9]})
    assert merged == {"a": {"x": 1, "y": {"z": 2, "w": 3}}, "l": [9], "s": 1}
    assert defaults["a"]["y"] == {"z": 2}  # not mutated


@pytest.mark.unit
def test_defaults_take_species_from_general_elements():
    resolved = _resolve(_sg(), _ELEMENTS)
    assert "Pd" not in str(resolved)
    rattle = resolved["mutation_funcs"][0]
    assert rattle["species"] == _ELEMENTS
    removes = [m for m in resolved["mutation_funcs"] if "remove" in m["type"]]
    assert {m.get("species") for m in removes if "bounded" in m["type"]} == {"Cu", "O"}
    assert all(m.get("slab", False) is False for m in resolved["mutation_funcs"])
    features = resolved["evaluator"]["features_funcs"][0]
    assert features["IDs"] == _ELEMENTS


@pytest.mark.unit
def test_atom_number_range_bounds_the_default_add_and_remove():
    resolved = _resolve(
        _sg(structure_selection_kwargs={"atom_number_range": [2, 12]}), _ELEMENTS
    )
    by_type = {m["type"].rsplit(".", 1)[-1]: m for m in resolved["mutation_funcs"]}
    assert by_type["bounded_mutation_add"]["max_atoms"] == 12
    assert by_type["bounded_mutation_remove"]["min_atoms"] == 2


@pytest.mark.unit
def test_user_sections_merge_over_the_defaults():
    resolved = _resolve(
        _sg({"simulator": {"calculator": {"steps_max": 50}}, "mutation_funcs": []}),
        _ELEMENTS,
    )
    assert resolved["simulator"]["calculator"] == {
        "fmax": 0.05,
        "steps_max": 50,
        "optimizer": "FIRE",
    }
    assert resolved["mutation_funcs"] == []
    assert resolved["structure_selection_kwargs"]["num_of_seeds"] == 8


@pytest.mark.unit
def test_validate_stores_the_resolved_config_and_is_idempotent():
    sg = _sg()
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    resolved = sg["ezga_kwargs"]
    assert resolved["variation"]["crossover_probability"] == 0.0
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    assert sg["ezga_kwargs"] == resolved


@pytest.mark.unit
@pytest.mark.parametrize(
    "ezga_kwargs, message",
    [
        ({"output_path": "x"}, "output_path"),
        ({"resume": True}, "resume"),
        ({"rng": 3}, "rng"),
        ({"population": {"db_path": "x"}}, "population.db_path"),
        ({"population": {"storage": "memory"}}, "population.storage"),
        ({"simulator": {"calculator": {"calculator": "mace"}}}, "calculator"),
        ({"simulator": {"calculator": {"type": "ase"}}}, "simulator.calculator.type"),
    ],
)
def test_owned_keys_raise(ezga_kwargs, message):
    with pytest.raises(ValueError, match="must not set") as err:
        validate_kwargs(_sg(ezga_kwargs), elements=_ELEMENTS, seed=1)
    assert message in str(err.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "key, new_home",
    [
        ("population_size", "multiobjective.size"),
        ("mutation_operators", "mutation_funcs"),
        ("min_atoms", "bounded_mutation_remove"),
        ("max_atoms", "bounded_mutation_add"),
    ],
)
def test_removed_keys_name_their_new_home(key, new_home):
    with pytest.raises(ValueError, match=new_home):
        validate_kwargs(_sg({key: 2}), elements=_ELEMENTS, seed=1)


@pytest.mark.unit
def test_a_typo_is_caught_by_ezgas_own_schema():
    with pytest.raises(Exception, match="max_generation"):
        validate_kwargs(_sg({"max_generation": 3}), elements=_ELEMENTS, seed=1)


@pytest.mark.unit
def test_an_unknown_factory_fails_at_construction():
    with pytest.raises(Exception, match="no_such_mutation"):
        validate_kwargs(
            _sg(
                {
                    "mutation_funcs": [
                        {"type": "ezga.variation.mutation.no_such_mutation"}
                    ]
                }
            ),
            elements=_ELEMENTS,
            seed=1,
        )


@pytest.mark.unit
def test_an_unknown_calculator_setting_raises():
    with pytest.raises(ValueError, match="fmaks"):
        validate_kwargs(
            _sg({"simulator": {"calculator": {"fmaks": 0.1}}}),
            elements=_ELEMENTS,
            seed=1,
        )


@pytest.mark.unit
def test_a_species_outside_general_elements_raises():
    mutation = {
        "type": "ezga.variation.mutation.mutation_rattle",
        "std": 0.1,
        "species": ["Pd"],
    }
    with pytest.raises(ValueError, match=r"\['Pd'\] not in general.elements"):
        validate_kwargs(_sg({"mutation_funcs": [mutation]}), elements=_ELEMENTS, seed=1)


@pytest.mark.unit
def test_defaults_follow_the_ezga_wiki_example():
    resolved = _resolve(_sg({}, max_generations=None), _ELEMENTS)
    assert resolved["multiobjective"] == {
        "size": 100,
        "composition_repulsion_weight": 1.0,
    }
    assert resolved["thermostat"] == {
        "initial_temperature": 0.05,
        "constant_temperature": True,
    }
    assert resolved["population"]["collision_factor"] == 0.6
    assert resolved["simulator"]["calculator"]["steps_max"] == 100
    assert resolved["simulator"]["calculator"]["fmax"] == 0.05


@pytest.mark.unit
@pytest.mark.parametrize("to_generate, generations", [(500, 10), (20, 5), (1000, 20)])
def test_max_generations_is_derived_from_the_candidate_pool(to_generate, generations):
    sg = {
        "generator": "ezga",
        "num_of_structures_to_generate": to_generate,
        "ezga_kwargs": {},
    }
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    assert sg["ezga_kwargs"]["max_generations"] == generations


@pytest.mark.unit
def test_derived_generations_use_the_users_size():
    sg = {
        "generator": "ezga",
        "num_of_structures_to_generate": 100,
        "ezga_kwargs": {"multiobjective": {"size": 10}},
    }
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    assert sg["ezga_kwargs"]["max_generations"] == 20


@pytest.mark.unit
def test_a_users_max_generations_wins():
    sg = _sg({"max_generations": 7, "multiobjective": {"size": 100}})
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    assert sg["ezga_kwargs"]["max_generations"] == 7


@pytest.mark.unit
def test_a_non_positive_size_raises():
    with pytest.raises(ValueError, match="must be positive integers"):
        validate_kwargs(
            _sg({"multiobjective": {"size": 0}}), elements=_ELEMENTS, seed=1
        )


@pytest.mark.unit
def test_default_mutations_add_remove_each_element_and_swap_every_pair():
    resolved = _resolve(_sg(), ["Cu", "O", "H"])
    by_type: dict = {}
    for m in resolved["mutation_funcs"]:
        by_type.setdefault(m["type"].rsplit(".", 1)[-1], []).append(m)
    assert [m["species"] for m in by_type["bounded_mutation_add"]] == [
        ["Cu"],
        ["O"],
        ["H"],
    ]
    assert [m["species"] for m in by_type["bounded_mutation_remove"]] == [
        "Cu",
        "O",
        "H",
    ]
    swaps = {(m["ID1"], m["ID2"]) for m in by_type["mutation_swap"]}
    assert swaps == {
        ("Cu", "O"),
        ("O", "Cu"),
        ("Cu", "H"),
        ("H", "Cu"),
        ("O", "H"),
        ("H", "O"),
    }
    assert "mutation_remove_add" not in by_type


@pytest.mark.unit
def test_one_element_gets_no_swaps():
    resolved = _resolve(_sg(), ["Cu"])
    assert not [m for m in resolved["mutation_funcs"] if "swap" in m["type"]]


def _hise(**overrides):
    return {"hise": {"supercells": [[1, 1, 1], [2, 1, 1]], "overrides": overrides}}


@pytest.mark.unit
@pytest.mark.parametrize(
    "key", ["output_path", "population.db_path", "population.dataset_path", "rng"]
)
def test_owned_hise_overrides_raise(key):
    with pytest.raises(ValueError, match=f"hise.overrides.{key}"):
        validate_kwargs(_sg(_hise(**{key: ["a", "b"]})), elements=_ELEMENTS, seed=1)


@pytest.mark.unit
def test_a_stage_calculator_is_settings_not_a_model():
    stages = [{}, {"calculator": "mace"}]
    with pytest.raises(ValueError, match=r"simulator.calculator\[1\].calculator"):
        validate_kwargs(
            _sg(_hise(**{"simulator.calculator": stages})), elements=_ELEMENTS, seed=1
        )


@pytest.mark.unit
def test_an_unknown_stage_calculator_setting_raises():
    stages = [{}, {"nvt_step": 40}]
    with pytest.raises(ValueError, match="nvt_step"):
        validate_kwargs(
            _sg(_hise(**{"simulator.calculator": stages})), elements=_ELEMENTS, seed=1
        )


@pytest.mark.unit
def test_a_valid_hise_block_passes_ezgas_schema():
    stages = [{}, {"nvt_steps": 40, "T": [300, 600]}]
    sg = _sg(_hise(**{"simulator.calculator": stages, "max_generations": [5, 5]}))
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    assert sg["ezga_kwargs"]["hise"]["overrides"]["simulator.calculator"] == stages


@pytest.mark.unit
def test_the_count_check_uses_the_last_hise_stage():
    sg = _sg(_hise(max_generations=[50, 1]), to_generate=20)  # last stage: 1 x 4
    with pytest.raises(ValueError, match="= 4 structures, fewer than"):
        validate_kwargs(sg, elements=_ELEMENTS, seed=1)


@pytest.mark.unit
def test_too_few_structures_raises():
    sg = _sg({"max_generations": 2, "multiobjective": {"size": 4}}, to_generate=9)
    with pytest.raises(ValueError, match="= 8 structures, fewer than"):
        validate_kwargs(sg, elements=_ELEMENTS, seed=1)


@pytest.mark.unit
def test_under_twice_the_structures_warns(ezga_events):
    sg = _sg({"max_generations": 2, "multiobjective": {"size": 4}}, to_generate=5)
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    events = [r for r in ezga_events if getattr(r, "event", None)]
    assert [r.event for r in events] == ["ezga_few_structures_configured"]
    assert events[0].data == {"expected": 8, "to_generate": 5}


@pytest.mark.unit
def test_enough_structures_does_not_warn(ezga_events):
    validate_kwargs(_sg(to_generate=20), elements=_ELEMENTS, seed=1)
    assert not [r for r in ezga_events if getattr(r, "event", None)]


class _APM:
    def __init__(self, n):
        self.atomCount = n


class _Structure:
    def __init__(self, n):
        self.AtomPositionManager = _APM(n)


@pytest.mark.unit
def test_bounded_mutation_rejects_results_outside_the_limits():
    grow = _bounded(lambda s: _Structure(s.AtomPositionManager.atomCount + 1), None, 5)
    assert grow(_Structure(3)).AtomPositionManager.atomCount == 4
    assert grow(_Structure(5)) is None  # already at the limit
    shrink = _bounded(
        lambda s: _Structure(s.AtomPositionManager.atomCount - 1), 2, None
    )
    assert shrink(_Structure(3)).AtomPositionManager.atomCount == 2
    assert shrink(_Structure(2)) is None


@pytest.mark.unit
def test_bounded_mutation_passes_rng_and_keeps_tuple_results():
    seen = {}

    def mutation(structure, rng=None):
        seen["rng"] = rng
        return (_Structure(4), 0.0, None, None)

    rng = np.random.default_rng(0)
    result = _bounded(mutation, None, 10)(_Structure(3), rng=rng)
    assert seen["rng"] is rng
    assert isinstance(result, tuple)


def _offspring(generations):
    out = []
    for generation, n in generations.items():
        for i in range(n):
            atoms = Atoms("Cu")
            atoms.info["ezga_generation"] = generation
            atoms.info["i"] = i
            out.append(atoms)
    return out


@pytest.mark.unit
def test_most_recent_takes_newest_generations_whole():
    chosen = most_recent(_offspring({0: 4, 1: 4, 2: 4}), 6, seed=1)
    generations = [a.info["ezga_generation"] for a in chosen]
    assert generations.count(2) == 4  # newest generation in full
    assert generations.count(1) == 2  # only the oldest one needed is sampled
    assert 0 not in generations


@pytest.mark.unit
def test_most_recent_is_reproducible_and_returns_all_when_short():
    offspring = _offspring({0: 5, 1: 5})
    first = [a.info["i"] for a in most_recent(offspring, 7, seed=3)]
    assert first == [a.info["i"] for a in most_recent(offspring, 7, seed=3)]
    assert len(most_recent(offspring, 50, seed=3)) == 10


@pytest.mark.unit
def test_with_hise_the_seed_range_does_not_bound_the_default_mutations(ezga_events):
    sg = _sg(
        _hise(max_generations=[10, 10]),
        structure_selection_kwargs={"atom_number_range": [2, 20]},
    )
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    bounded = [m for m in sg["ezga_kwargs"]["mutation_funcs"] if "bounded" in m["type"]]
    assert bounded
    assert all(m.get("max_atoms") is None for m in bounded)
    assert all(m.get("min_atoms") is None for m in bounded)
    events = [r.event for r in ezga_events if getattr(r, "event", None)]
    assert events == ["ezga_atom_range_seeds_only"]


@pytest.mark.unit
def test_with_hise_and_own_mutations_there_is_no_range_warning(ezga_events):
    mutation = {"type": "ezga.variation.mutation.mutation_rattle", "std": 0.1}
    sg = _sg(
        {**_hise(max_generations=[10, 10]), "mutation_funcs": [mutation]},
        structure_selection_kwargs={"atom_number_range": [2, 20]},
    )
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    assert not [r for r in ezga_events if getattr(r, "event", None)]


# --- molecules: named explicitly in mutation_funcs --------------------------

_REMOVE_MOLECULE = (
    "alomancy.structure_generation.ezga.generate_structures."
    "bounded_mutation_remove_molecule"
)
_ADD = "alomancy.structure_generation.ezga.generate_structures.bounded_mutation_add"


@pytest.mark.unit
def test_defaults_have_no_molecule_mutations():
    resolved = _resolve(_sg({}, max_generations=None), ["Cu", "O", "H"])
    types = [m["type"].rsplit(".", 1)[-1] for m in resolved["mutation_funcs"]]
    assert "bounded_mutation_remove_molecule" not in types
    adds = [m["species"] for m in resolved["mutation_funcs"] if m["type"] == _ADD]
    assert adds == [["Cu"], ["O"], ["H"]]


@pytest.mark.unit
def test_smiles_molecule_mutations_of_general_elements_validate():
    mutations = [
        {"type": _ADD, "species": ["smiles-O"], "bound": ["Cu"], "slab": True},
        {"type": _REMOVE_MOLECULE, "molecule": "smiles-O", "min_atoms": 10},
    ]
    validate_kwargs(
        _sg({"mutation_funcs": mutations}), elements=["Cu", "O", "H"], seed=1
    )


@pytest.mark.unit
def test_a_molecule_with_an_element_outside_general_elements_raises():
    mutations = [{"type": _ADD, "species": ["smiles-CCO"]}]
    with pytest.raises(ValueError, match=r"'smiles-CCO' contains \['C'\]"):
        validate_kwargs(
            _sg({"mutation_funcs": mutations}), elements=["Cu", "O", "H"], seed=1
        )


@pytest.mark.unit
def test_a_molecule_under_an_element_only_key_raises():
    mutations = [{"type": _ADD, "species": ["H"], "bound": ["smiles-O"]}]
    with pytest.raises(ValueError, match="bound takes elements, not molecules"):
        validate_kwargs(
            _sg({"mutation_funcs": mutations}), elements=["Cu", "O", "H"], seed=1
        )


def _cu_slab_with_two_waters():
    from ase.build import add_adsorbate, fcc111
    from sage_lib.partition.Partition import Partition

    from alomancy.utils.molecules import build_molecule

    slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    water = build_molecule("smiles-O")
    add_adsorbate(slab, water, 2.5, (0, 0))
    add_adsorbate(slab, water, 2.5, (5, 4))
    partition = Partition()
    partition.add_ase(slab)
    return partition.containers[0]


@pytest.mark.unit
def test_remove_molecule_removes_exactly_one_whole_smiles_molecule():
    from collections import Counter

    from alomancy.structure_generation.ezga.generate_structures import (
        bounded_mutation_remove_molecule,
    )

    structure = _cu_slab_with_two_waters()
    child = bounded_mutation_remove_molecule("smiles-O")(
        structure, rng=np.random.default_rng(0)
    )
    assert Counter(child.AtomPositionManager.atomLabelsList) == {
        "Cu": 27,
        "O": 1,
        "H": 2,
    }
    assert structure.AtomPositionManager.atomCount == 33


@pytest.mark.unit
def test_remove_molecule_is_a_no_op_without_a_match_or_below_min_atoms():
    from alomancy.structure_generation.ezga.generate_structures import (
        bounded_mutation_remove_molecule,
    )

    structure = _cu_slab_with_two_waters()
    rng = np.random.default_rng(0)
    assert bounded_mutation_remove_molecule("smiles-CO")(structure, rng=rng) is None
    assert (
        bounded_mutation_remove_molecule("smiles-O", min_atoms=31)(structure, rng=rng)
        is None
    )


# --- atom_mutation_elements / extra_mutation_funcs --------------------------

_CUOH = ["Cu", "O", "H"]
_RATTLE = "ezga.variation.mutation.mutation_rattle"
_SWAP = "ezga.variation.mutation.mutation_swap"
_REMOVE = (
    "alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove"
)
_AROMATICS = ["smiles-OB(O)c1ccccc1", "smiles-Brc1ccccc1"]


def _types(resolved):
    return [m["type"] for m in resolved["mutation_funcs"]]


def _molecule_extras(*names):
    return [
        entry
        for name in names
        for entry in (
            {"type": _ADD, "species": [name], "bound": ["Pd"], "slab": True},
            {"type": _REMOVE_MOLECULE, "molecule": name},
        )
    ]


@pytest.mark.unit
def test_without_either_key_the_defaults_use_every_element():
    explicit = _resolve(_sg({"atom_mutation_elements": _CUOH}), _CUOH)
    implicit = _resolve(_sg({}), _CUOH)
    assert implicit["mutation_funcs"] == explicit["mutation_funcs"]
    adds = [m["species"] for m in implicit["mutation_funcs"] if m["type"] == _ADD]
    assert adds == [["Cu"], ["O"], ["H"]]
    assert _types(implicit).count(_SWAP) == 6


@pytest.mark.unit
def test_atom_mutation_elements_limit_add_remove_and_swaps_only():
    resolved = _resolve(_sg({"atom_mutation_elements": ["Cu"]}), _CUOH)
    mutations = resolved["mutation_funcs"]
    assert [m["species"] for m in mutations if m["type"] == _ADD] == [["Cu"]]
    assert [m["species"] for m in mutations if m["type"] == _REMOVE] == ["Cu"]
    assert _SWAP not in _types(resolved)
    rattle = next(m for m in mutations if m["type"] == _RATTLE)
    assert rattle["species"] == _CUOH
    assert resolved["evaluator"]["features_funcs"][0]["IDs"] == _CUOH


@pytest.mark.unit
def test_empty_atom_mutation_elements_leave_rattle_strain_and_extras():
    extras = _molecule_extras("smiles-O")
    resolved = _resolve(
        _sg({"atom_mutation_elements": [], "extra_mutation_funcs": extras}),
        ["Pd", "O", "H"],
    )
    assert _types(resolved) == [
        _RATTLE,
        "ezga.variation.mutation.mutation_random_strain",
        _ADD,
        _REMOVE_MOLECULE,
    ]


@pytest.mark.unit
def test_extra_mutation_funcs_are_appended_after_the_defaults():
    extras = _molecule_extras("smiles-C")
    resolved = _resolve(
        _sg({"atom_mutation_elements": ["Pd"], "extra_mutation_funcs": extras}),
        ["Pd", "H", "C"],
    )
    assert resolved["mutation_funcs"][-2:] == extras
    assert [m["species"] for m in resolved["mutation_funcs"] if m["type"] == _ADD] == [
        ["Pd"],
        ["smiles-C"],
    ]


@pytest.mark.unit
def test_element_only_extras_need_no_atom_mutation_elements():
    extra = {"type": _RATTLE, "std": 0.2, "species": ["Cu"]}
    resolved = _resolve(_sg({"extra_mutation_funcs": [extra]}), _CUOH)
    assert resolved["mutation_funcs"][-1] == extra
    adds = [m["species"] for m in resolved["mutation_funcs"] if m["type"] == _ADD]
    assert adds == [["Cu"], ["O"], ["H"]]


@pytest.mark.unit
def test_molecule_extras_without_atom_mutation_elements_raise_with_instructions():
    sg = _sg({"extra_mutation_funcs": _molecule_extras("smiles-C")})
    with pytest.raises(ValueError, match=r"adds molecules \['smiles-C'\]") as err:
        validate_kwargs(sg, elements=["Pd", "H", "C"], seed=1)
    assert "atom_mutation_elements" in str(err.value)
    assert "mutation_funcs in full" in str(err.value)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["atom_mutation_elements", "extra_mutation_funcs"])
def test_mutation_funcs_with_a_defaults_key_raises(key):
    value = ["Cu"] if key == "atom_mutation_elements" else []
    sg = _sg({"mutation_funcs": [], key: value})
    with pytest.raises(ValueError, match="mutation_funcs replaces the default"):
        validate_kwargs(sg, elements=_CUOH, seed=1)


@pytest.mark.unit
def test_atom_mutation_element_outside_general_elements_raises():
    sg = _sg({"atom_mutation_elements": ["Pd"]})
    with pytest.raises(ValueError, match=r"atom_mutation_elements \['Pd'\] not in"):
        validate_kwargs(sg, elements=_CUOH, seed=1)


@pytest.mark.unit
def test_extra_molecule_outside_general_elements_raises():
    sg = _sg(
        {
            "atom_mutation_elements": ["Pd"],
            "extra_mutation_funcs": _molecule_extras("smiles-CCO"),
        }
    )
    with pytest.raises(ValueError, match=r"'smiles-CCO' contains \['C'\]"):
        validate_kwargs(sg, elements=["Pd", "O", "H"], seed=1)


@pytest.mark.unit
def test_expanded_config_is_idempotent_and_has_no_defaults_keys():
    sg = _sg(
        {
            "atom_mutation_elements": ["Pd"],
            "extra_mutation_funcs": _molecule_extras("smiles-C"),
        }
    )
    validate_kwargs(sg, elements=["Pd", "H", "C"], seed=1)
    resolved = sg["ezga_kwargs"]
    assert "atom_mutation_elements" not in resolved
    assert "extra_mutation_funcs" not in resolved
    validate_kwargs(sg, elements=["Pd", "H", "C"], seed=1)
    assert sg["ezga_kwargs"] == resolved


@pytest.mark.unit
def test_aromatic_smiles_extras_validate_with_atom_mutation_elements():
    elements = ["Pd", "C", "H", "B", "O", "Br"]
    sg = _sg(
        {
            "atom_mutation_elements": ["Pd"],
            "extra_mutation_funcs": _molecule_extras(*_AROMATICS),
        }
    )
    validate_kwargs(sg, elements=elements, seed=1)
    species = [
        m["species"] for m in sg["ezga_kwargs"]["mutation_funcs"] if m["type"] == _ADD
    ]
    assert species == [["Pd"], [_AROMATICS[0]], [_AROMATICS[1]]]


@pytest.mark.unit
def test_aromatic_smiles_extras_without_atom_mutation_elements_raise():
    sg = _sg({"extra_mutation_funcs": _molecule_extras(*_AROMATICS)})
    with pytest.raises(ValueError, match="atom_mutation_elements"):
        validate_kwargs(sg, elements=["Pd", "C", "H", "B", "O", "Br"], seed=1)


def _pd_slab_container(size=4):
    from ase.build import fcc111
    from sage_lib.partition.Partition import Partition

    slab = fcc111("Pd", (size, size, 4), vacuum=7.5, a=3.89)
    slab.pbc = (True, True, False)
    partition = Partition()
    partition.add_ase(slab)
    return partition.containers[0]


@pytest.mark.unit
def test_add_adsorbate_puts_one_whole_molecule_on_top():
    from collections import Counter

    from alomancy.structure_generation.ezga.generate_structures import (
        mutation_add_adsorbate,
    )

    structure = _pd_slab_container()
    mutation = mutation_add_adsorbate("smiles-c1ccc(Br)cc1")
    child = mutation(structure, rng=np.random.default_rng(0))
    labels = [str(label) for label in child.AtomPositionManager.atomLabelsList]
    assert Counter(labels) == {"Pd": 64, "C": 6, "H": 5, "Br": 1}
    z = np.asarray(child.AtomPositionManager.atomPositions)[:, 2]
    assert z[64:].min() > z[:64].max() + 1.9
    assert structure.AtomPositionManager.atomCount == 64  # parent untouched
    again = mutation(structure, rng=np.random.default_rng(0))
    np.testing.assert_allclose(
        again.AtomPositionManager.atomPositions, child.AtomPositionManager.atomPositions
    )


@pytest.mark.unit
def test_add_adsorbate_is_a_no_op_without_room_or_past_max_atoms():
    from alomancy.structure_generation.ezga.generate_structures import (
        mutation_add_adsorbate,
    )

    rng = np.random.default_rng(0)
    small = _pd_slab_container(size=1)
    assert mutation_add_adsorbate("smiles-c1ccc(Br)cc1")(small, rng=rng) is None
    slab = _pd_slab_container()
    assert mutation_add_adsorbate("smiles-C", max_atoms=66)(slab, rng=rng) is None
    with pytest.raises(ValueError, match="orientation"):
        mutation_add_adsorbate("smiles-C", orientation="upright")


@pytest.mark.unit
def test_add_adsorbate_validates_as_a_molecule_mutation():
    entry = {
        "type": "alomancy.structure_generation.ezga.generate_structures."
        "mutation_add_adsorbate",
        "molecule": "smiles-c1ccc(Br)cc1",
        "orientation": "flat",
    }
    elements = ["Pd", "C", "H", "Br"]
    with pytest.raises(ValueError, match="atom_mutation_elements"):
        validate_kwargs(
            _sg({"extra_mutation_funcs": [entry]}), elements=elements, seed=1
        )
    sg = _sg({"extra_mutation_funcs": [entry], "atom_mutation_elements": []})
    validate_kwargs(sg, elements=elements, seed=1)
    assert sg["ezga_kwargs"]["mutation_funcs"][-1] == entry
    with pytest.raises(ValueError, match=r"general\.elements"):
        validate_kwargs(
            _sg({"extra_mutation_funcs": [entry], "atom_mutation_elements": []}),
            elements=["Pd", "C", "H"],
            seed=1,
        )


@pytest.mark.unit
@pytest.mark.parametrize("width", [0, -1.0, "wide", True])
def test_min_cell_width_must_be_a_positive_number(width):
    with pytest.raises(ValueError, match="min_cell_width"):
        validate_kwargs(
            _sg({"structure_selection_kwargs": {"min_cell_width": width}}),
            elements=_ELEMENTS,
            seed=1,
        )


@pytest.mark.unit
def test_repeat_to_width_widens_periodic_axes_only():
    from ase.build import fcc111
    from ase.constraints import FixAtoms

    from alomancy.structure_generation.ezga.generate_structures import (
        repeat_to_width,
    )

    slab = fcc111("Pd", (1, 1, 4), vacuum=7.5, a=3.89)
    slab.pbc = (True, True, False)
    slab.set_constraint(FixAtoms(indices=[1, 2]))
    slab.info["domain"] = "surface"
    # 1x1 Pd(111): 2.75 Å vectors, 2.38 Å between opposite faces
    wide = repeat_to_width(slab, 9.0)
    assert len(wide) == 16 * 4
    assert wide.cell.lengths()[2] == pytest.approx(slab.cell.lengths()[2])
    assert list(wide.pbc) == [True, True, False]
    assert wide.info["domain"] == "surface"
    assert len(wide.constraints[0].index) == 2 * 16
    assert repeat_to_width(wide, 9.0) is wide


@pytest.mark.unit
def test_ezga_seeds_have_no_constraints_and_carry_their_pbc(tmp_path):
    """sage_lib's xyz reader skips a frame with ASE's move_mask column."""
    from ase.build import fcc111
    from ase.constraints import FixAtoms
    from ase.io import write
    from sage_lib.partition.Partition import Partition

    from alomancy.structure_generation.ezga.generate_structures import _ezga_seed

    slab = fcc111("Pd", (2, 2, 4), vacuum=7.5, a=3.89)
    slab.pbc = (True, True, False)
    slab.set_constraint(FixAtoms(indices=[4, 5]))
    seed = _ezga_seed(slab)
    assert slab.constraints  # the caller's copy keeps them
    write(tmp_path / "seed.xyz", seed, format="extxyz")
    partition = Partition()
    partition.read_files(str(tmp_path / "seed.xyz"), source="xyz", verbose=False)
    [container] = partition.containers
    assert container.AtomPositionManager.atomCount == 16
    assert container.AtomPositionManager.metadata["ezga_seed_pbc"] == "TTF"


@pytest.mark.unit
def test_an_add_that_placed_nothing_is_a_no_op():
    """sage_lib returns the structure unchanged when no site clears its
    collision check; EZGA must see None, not a copy of the parent. A
    1x1 Pd(111) cell has no room for methane."""
    from alomancy.structure_generation.ezga.generate_structures import (
        bounded_mutation_add,
    )

    structure = _pd_slab_container(size=1)
    mutation = bounded_mutation_add(["smiles-C"], bound=["Pd"], slab=True)
    assert mutation(structure, rng=np.random.default_rng(0)) is None


@pytest.mark.unit
def test_surface_elements_keep_molecules_in_the_first_layer():
    from alomancy.structure_generation.ezga.generate_structures import (
        mutation_add_adsorbate,
    )

    structure = _pd_slab_container()
    top = np.asarray(structure.AtomPositionManager.atomPositions)[:, 2].max()
    mutation = mutation_add_adsorbate("smiles-c1ccccc1", surface_elements=["Pd"])
    rng = np.random.default_rng(2)
    for _ in range(3):
        child = mutation(structure, rng=rng)
        if child is None:
            break
        z = np.asarray(child.AtomPositionManager.atomPositions)[:, 2]
        n_before = structure.AtomPositionManager.atomCount
        assert z[n_before:].min() <= top + 2.5 + 1e-6
        structure = child
    assert structure.AtomPositionManager.atomCount > 64
    no_pt = mutation_add_adsorbate("smiles-C", surface_elements=["Pt"])
    assert no_pt(_pd_slab_container(), rng=rng) is None


_SLAB_LAYERS = "alomancy.structure_generation.ezga.constraints.slab_layers"


def _pd_slab_heights(structure):
    return np.asarray(structure.AtomPositionManager.atomPositions)[:, 2]


@pytest.mark.unit
def test_remove_with_a_top_layer_constraint_takes_only_top_layer_atoms():
    from alomancy.structure_generation.ezga.constraints import slab_layers
    from alomancy.structure_generation.ezga.generate_structures import (
        bounded_mutation_remove,
    )

    structure = _pd_slab_container()
    z = _pd_slab_heights(structure)
    top_layer = {round(float(h), 6) for h in z if h > z.max() - 0.1}
    mutation = bounded_mutation_remove(
        "Pd", constraints=[slab_layers("top", elements=["Pd"])]
    )
    for i in range(10):
        child = mutation(structure, rng=np.random.default_rng(i))
        child = child[0] if isinstance(child, tuple) else child
        remaining = Counter(round(float(h), 6) for h in _pd_slab_heights(child))
        before = Counter(round(float(h), 6) for h in z)
        [gone] = list((before - remaining).elements())
        assert gone in top_layer


@pytest.mark.unit
def test_remove_molecule_constraints_must_hold_for_every_atom():
    from alomancy.structure_generation.ezga.constraints import slab_layers
    from alomancy.structure_generation.ezga.generate_structures import (
        bounded_mutation_remove_molecule,
    )

    structure = _cu_slab_with_two_waters()
    rng = np.random.default_rng(0)
    only_cu = [slab_layers("top", elements=["Cu"])]
    assert (
        bounded_mutation_remove_molecule("smiles-O", constraints=only_cu)(
            structure, rng=rng
        )
        is None
    )
    anywhere = [slab_layers("top", elements=["Cu"], invert=True)]
    child = bounded_mutation_remove_molecule("smiles-O", constraints=anywhere)(
        structure, rng=rng
    )
    assert child.AtomPositionManager.atomCount == 30


@pytest.mark.unit
def test_an_element_symbol_adds_one_adatom_on_the_top_layer():
    from alomancy.structure_generation.ezga.generate_structures import (
        mutation_add_adsorbate,
    )

    structure = _pd_slab_container()
    z = _pd_slab_heights(structure)
    mutation = mutation_add_adsorbate("Pd", surface_elements=["Pd"])
    child = mutation(structure, rng=np.random.default_rng(0))
    assert child.AtomPositionManager.atomCount == 65
    assert _pd_slab_heights(child)[-1] == pytest.approx(z.max() + 2.0, abs=0.5)
    # a second adatom goes on the surface, not on the first adatom
    grandchild = mutation(child, rng=np.random.default_rng(1))
    assert _pd_slab_heights(grandchild)[-1] <= z.max() + 2.5 + 1e-6


@pytest.mark.unit
def test_atom_mutation_constraints_go_on_the_default_atom_mutations():
    constraint = {"type": _SLAB_LAYERS, "region": "centre", "invert": True}
    sg = _sg({"atom_mutation_constraints": [constraint]})
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    resolved = sg["ezga_kwargs"]
    assert "atom_mutation_constraints" not in resolved
    for entry in resolved["mutation_funcs"]:
        if entry["type"].endswith("mutation_random_strain"):
            assert "constraints" not in entry
        else:
            assert entry["constraints"] == [constraint]
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)  # idempotent
    assert sg["ezga_kwargs"] == resolved


@pytest.mark.unit
@pytest.mark.parametrize(
    "ezga_kwargs",
    [
        {"atom_mutation_constraints": {"type": _SLAB_LAYERS}},
        {"atom_mutation_constraints": ["top"]},
        {"atom_mutation_constraints": [], "mutation_funcs": []},
    ],
)
def test_bad_atom_mutation_constraints_raise(ezga_kwargs):
    with pytest.raises(ValueError, match="atom_mutation_constraints"):
        validate_kwargs(_sg(ezga_kwargs), elements=_ELEMENTS, seed=1)


@pytest.mark.unit
def test_constraint_elements_are_checked_like_species():
    constraint = {"type": _SLAB_LAYERS, "elements": ["Pd"]}
    with pytest.raises(ValueError, match=r"not in general\.elements"):
        validate_kwargs(
            _sg({"atom_mutation_constraints": [constraint]}),
            elements=_ELEMENTS,
            seed=1,
        )


@pytest.mark.unit
def test_relaxation_constraints_are_built_and_checked_at_construction():
    from alomancy.structure_generation.ezga.generate_structures import (
        _built_settings,
    )

    freeze = {"type": _SLAB_LAYERS, "region": "centre"}
    sg = _sg({"simulator": {"calculator": {"constraints": [freeze]}}})
    validate_kwargs(sg, elements=_ELEMENTS, seed=1)
    [predicate] = _built_settings(sg["ezga_kwargs"]["simulator"]["calculator"])[
        "constraints"
    ]
    assert callable(predicate)
    typo = {"type": _SLAB_LAYERS, "region": "middle"}
    with pytest.raises(ValueError, match="could not be built"):
        validate_kwargs(
            _sg({"simulator": {"calculator": {"constraints": [typo]}}}),
            elements=_ELEMENTS,
            seed=1,
        )


def _container(atoms):
    from sage_lib.partition.Partition import Partition

    partition = Partition()
    partition.add_ase(atoms)
    return partition.containers[0]


def _pd_with_bromobenzenes(count):
    from ase.build import fcc111

    from alomancy.utils.adsorbates import add_adsorbates
    from alomancy.utils.molecules import build_molecule

    slab = fcc111("Pd", (5, 5, 4), vacuum=7.5, a=3.89)
    slab.pbc = (True, True, False)
    return next(
        a
        for seed in range(20)
        if (
            a := add_adsorbates(
                slab,
                build_molecule("smiles-c1ccc(Br)cc1"),
                count,
                np.random.default_rng(seed),
                orientation="flat",
            )
        )
        is not None
    )


def _break_first_c_br(atoms):
    """The first bromobenzene's C-Br bond stretched to 3.5 Å along the
    surface: C6H5 and Br apart, as MACE-MP relaxes one on Pd(111)."""
    symbols = np.array(atoms.get_chemical_symbols())
    br = int(np.flatnonzero(symbols == "Br")[0])
    carbons = np.flatnonzero(symbols == "C")[:6]
    c = carbons[np.argmin(atoms.get_distances(br, carbons, mic=True))]
    bond = atoms.get_distance(c, br, mic=True, vector=True)
    bond[2] = 0.0
    atoms.positions[br] = atoms.positions[c] + 3.5 * bond / np.linalg.norm(bond)
    return atoms


@pytest.mark.unit
def test_max_molecules_stops_adding_at_that_many_copies():
    from alomancy.structure_generation.ezga.generate_structures import (
        mutation_add_adsorbate,
    )

    add = mutation_add_adsorbate(
        "smiles-c1ccc(Br)cc1", surface_elements=["Pd"], max_molecules=2
    )
    one = _container(_pd_with_bromobenzenes(1))
    child = add(one, rng=np.random.default_rng(0))
    assert child.AtomPositionManager.atomCount == 100 + 24
    assert add(child, rng=np.random.default_rng(1)) is None
    # a dissociated one still counts
    two = _break_first_c_br(_pd_with_bromobenzenes(2))
    assert add(_container(two), rng=np.random.default_rng(0)) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("molecule", "kwargs"),
    [
        ("smiles-c1ccc(Br)cc1", {"max_molecules": 0}),
        ("smiles-c1ccc(Br)cc1", {"max_molecules": 1.5}),
        ("Pd", {"max_molecules": 2}),
        ("smiles-O", {"max_molecules": 2, "surface_elements": ["O", "Ti"]}),
    ],
)
def test_bad_max_molecules_raise(molecule, kwargs):
    from alomancy.structure_generation.ezga.generate_structures import (
        mutation_add_adsorbate,
    )

    with pytest.raises(ValueError, match="max_molecules"):
        mutation_add_adsorbate(molecule, **kwargs)


@pytest.mark.unit
def test_fragments_lets_ezga_remove_the_pieces_of_a_dissociated_molecule():
    from alomancy.structure_generation.ezga.generate_structures import (
        bounded_mutation_remove_molecule,
    )

    structure = _container(_break_first_c_br(_pd_with_bromobenzenes(2)))

    def removed(fragments):
        mutation = bounded_mutation_remove_molecule(
            "smiles-c1ccc(Br)cc1", fragments=fragments
        )
        return {
            tuple(
                sorted(
                    Counter(
                        mutation(
                            structure, rng=np.random.default_rng(k)
                        ).AtomPositionManager.atomLabelsList
                    ).items()
                )
            )
            for k in range(30)
        }

    intact_gone = (("Br", 1), ("C", 6), ("H", 5), ("Pd", 100))
    assert removed(False) == {intact_gone}
    assert removed(True) == {
        intact_gone,
        (("Br", 2), ("C", 6), ("H", 5), ("Pd", 100)),
        (("Br", 1), ("C", 12), ("H", 10), ("Pd", 100)),
    }
