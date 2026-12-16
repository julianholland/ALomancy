"""Tests for utils/seed_selection.py: eligibility filtering (called once by
the skeleton before any generator) and diversity-maximizing selection
(called internally by generators that can only run from a bounded set of
individually-submitted seeds, e.g. MD)."""

import logging

import numpy as np
import pytest
from ase import Atoms

from alomancy.utils.seed_selection import (
    filter_eligible_structures,
    mark_structures_for_dft,
    select_diverse_seeds,
)


def _make_atoms(symbols, config_type="train", al_loop=None):
    n = len(symbols)
    atoms = Atoms(
        symbols=symbols, positions=np.eye(n, 3) * 2, cell=[10, 10, 10], pbc=True
    )
    atoms.info["config_type"] = config_type
    if al_loop is not None:
        atoms.info["al_loop"] = al_loop
    return atoms


@pytest.mark.unit
class TestFilterEligibleStructures:
    @pytest.mark.unit
    def test_formula_filter(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(5)] + [
            _make_atoms(["O", "O"]) for _ in range(5)
        ]
        result = filter_eligible_structures(structures, chem_formula_list=["H2"])
        assert len(result) == 5
        assert all(a.get_chemical_formula() == "H2" for a in result)

    @pytest.mark.unit
    def test_atom_number_range_filter(self):
        structures = (
            [_make_atoms(["H"]) for _ in range(5)]
            + [_make_atoms(["H", "O"]) for _ in range(10)]
            + [_make_atoms(["H", "O", "O"]) for _ in range(5)]
        )
        result = filter_eligible_structures(structures, atom_number_range=(2, 2))
        assert len(result) == 10
        assert all(len(a) == 2 for a in result)

    @pytest.mark.unit
    def test_config_type_filter(self):
        structures = [
            _make_atoms(["H", "H"], config_type="al_loop_0") for _ in range(10)
        ] + [_make_atoms(["H", "H"], config_type="init_dimer") for _ in range(5)]
        result = filter_eligible_structures(
            structures, selectable_configs=["al_loop_0"]
        )
        assert len(result) == 10
        assert all(a.info["config_type"] == "al_loop_0" for a in result)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "pick_type", ["high_sd", "random_selection", "novelty_selection"]
    )
    def test_al_picks_of_every_workflow_included(self, pick_type):
        """Whichever workflow picked a structure, an earlier loop's pick
        (al_loop set) seeds later loops when selectable_configs is set."""
        init_structures = [
            _make_atoms(["H", "H"], config_type="init_amorphous") for _ in range(5)
        ]
        picks = [
            _make_atoms(["H", "H"], config_type=pick_type, al_loop=i) for i in range(3)
        ]
        result = filter_eligible_structures(
            init_structures + picks, selectable_configs=["init_amorphous"]
        )
        assert len(result) == 8
        assert sum(a.info["config_type"] == pick_type for a in result) == 3

    @pytest.mark.unit
    def test_unlisted_config_type_without_al_loop_excluded(self):
        """A config_type named like a pick but never labelled in a loop (no
        al_loop) is not an AL pick and stays out."""
        structures = [
            _make_atoms(["H", "H"], config_type="init_amorphous"),
            _make_atoms(["H", "H"], config_type="high_sd"),
            _make_atoms(["H", "H"], config_type="init_dimer"),
        ]
        result = filter_eligible_structures(
            structures, selectable_configs=["init_amorphous"]
        )
        assert [a.info["config_type"] for a in result] == ["init_amorphous"]

    @pytest.mark.unit
    def test_al_picks_still_obey_formula_and_size_filters(self):
        structures = [
            _make_atoms(["H", "H"], config_type="init_amorphous"),
            _make_atoms(["O", "O"], config_type="random_selection", al_loop=0),
            _make_atoms(["H", "H", "H"], config_type="random_selection", al_loop=0),
            _make_atoms(["H", "H"], config_type="random_selection", al_loop=1),
        ]
        result = filter_eligible_structures(
            structures,
            chem_formula_list=["H2"],
            selectable_configs=["init_amorphous"],
            atom_number_range=(2, 2),
        )
        assert len(result) == 2
        assert all(a.get_chemical_formula() == "H2" for a in result)

    @pytest.mark.unit
    def test_combined_formula_and_atom_range_filter(self):
        structures = (
            [_make_atoms(["H", "H"]) for _ in range(5)]
            + [_make_atoms(["O", "O"]) for _ in range(5)]
            + [_make_atoms(["H", "O", "O"]) for _ in range(5)]
        )
        result = filter_eligible_structures(
            structures, chem_formula_list=["H2", "O2"], atom_number_range=(2, 2)
        )
        assert len(result) == 10
        assert all(len(a) == 2 for a in result)

    @pytest.mark.unit
    def test_caller_selectable_configs_list_not_mutated(self):
        structures = [_make_atoms(["H", "H"], config_type="init_amorphous")]
        caller_list = ["init_amorphous"]
        filter_eligible_structures(structures, selectable_configs=caller_list)
        assert caller_list == ["init_amorphous"]

    @pytest.mark.unit
    def test_raises_when_nothing_eligible(self):
        structures = [_make_atoms(["H", "H"])]
        with pytest.raises(ValueError, match="No structures available"):
            filter_eligible_structures(structures, chem_formula_list=["O2"])

    @pytest.mark.unit
    def test_no_filters_returns_everything(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(3)]
        result = filter_eligible_structures(structures)
        assert len(result) == 3

    @pytest.mark.unit
    def test_warns_on_atom_number_range_allowing_single_atoms(self):
        structures = [_make_atoms(["H"]) for _ in range(3)]
        with pytest.warns(UserWarning, match="single-atom"):
            filter_eligible_structures(structures, atom_number_range=(0, 5))

    @pytest.mark.unit
    def test_raises_on_inverted_atom_number_range(self):
        structures = [_make_atoms(["H", "H"])]
        with pytest.raises(ValueError, match="less than or equal"):
            filter_eligible_structures(structures, atom_number_range=(5, 2))


@pytest.mark.unit
class TestSelectDiverseSeeds:
    @pytest.mark.unit
    def test_returns_requested_count(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(10)]
        result = select_diverse_seeds(
            base_name="test",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=3,
        )
        assert len(result) == 3

    @pytest.mark.unit
    def test_reuses_with_replacement_when_pool_smaller_than_requested(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(2)]
        result = select_diverse_seeds(
            base_name="test",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=5,
        )
        assert len(result) == 5

    @pytest.mark.unit
    def test_assigns_distinct_md_seeds(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(5)]
        result = select_diverse_seeds(
            base_name="test",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=5,
            seed=803,
        )
        md_seeds = [a.info["md_seed"] for a in result]
        assert md_seeds == [803, 804, 805, 806, 807]

    @pytest.mark.unit
    def test_marks_config_type_and_job_id(self):
        structures = [
            _make_atoms(["H", "H"], config_type="al_loop_0") for _ in range(3)
        ]
        result = select_diverse_seeds(
            base_name="al_loop_1",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=3,
        )
        assert all(a.info["config_type"] == "al_loop_1_md" for a in result)
        assert all("job_id" in a.info for a in result)

    @pytest.mark.unit
    def test_originals_not_mutated(self):
        structures = [
            _make_atoms(["H", "H"], config_type="al_loop_0") for _ in range(3)
        ]
        select_diverse_seeds(
            base_name="al_loop_1",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=3,
        )
        assert all(a.info["config_type"] == "al_loop_0" for a in structures)

    @pytest.mark.unit
    def test_reuse_logs_a_warning(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(2)]
        records: list[logging.LogRecord] = []

        class _Collector(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Collector()
        al_logger = logging.getLogger("alomancy")
        al_logger.addHandler(handler)
        try:
            select_diverse_seeds(
                base_name="test",
                job_name="md",
                eligible_structures=structures,
                num_of_md_starts=5,
            )
        finally:
            al_logger.removeHandler(handler)
        assert any(
            r.levelno == logging.WARNING and "reusing structures" in r.getMessage()
            for r in records
        )

    @pytest.mark.unit
    def test_no_reuse_when_enough_structures(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(10)]
        for i, a in enumerate(structures):
            a.info["source"] = i
        result = select_diverse_seeds(
            base_name="test",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=3,
        )
        assert len({a.info["source"] for a in result}) == 3

    @pytest.mark.unit
    def test_chemical_diversity_with_more_formulas_than_runs(self):
        formulas = [["H", "H"], ["O", "O"], ["H", "O"], ["C", "O"], ["C", "H"]]
        structures = [_make_atoms(s) for s in formulas for _ in range(4)]
        result = select_diverse_seeds(
            base_name="test",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=3,
            enforce_chemical_diversity=True,
        )
        assert len({a.get_chemical_formula() for a in result}) == 3

    @pytest.mark.unit
    def test_chemical_diversity_with_reuse(self):
        result = select_diverse_seeds(
            base_name="test",
            job_name="md",
            eligible_structures=[_make_atoms(["H", "H"])],
            num_of_md_starts=4,
            enforce_chemical_diversity=True,
        )
        assert len(result) == 4
        assert len({a.info["md_seed"] for a in result}) == 4

    @pytest.mark.unit
    def test_chemical_diversity_selects_unique_formulas(self):
        structures = [_make_atoms(["H", "H"]) for _ in range(5)] + [
            _make_atoms(["O", "O"]) for _ in range(5)
        ]
        result = select_diverse_seeds(
            base_name="test",
            job_name="md",
            eligible_structures=structures,
            num_of_md_starts=2,
            enforce_chemical_diversity=True,
        )
        assert {a.get_chemical_formula() for a in result} == {"H2", "O2"}


@pytest.mark.unit
class TestMarkStructuresForDft:
    @pytest.mark.unit
    def test_sets_config_type_and_job_id(self):
        structures = [_make_atoms(["H"]) for _ in range(2)]
        mark_structures_for_dft(structures, "al_loop_0", "md")
        assert all(a.info["config_type"] == "al_loop_0_md" for a in structures)
        assert all("job_id" in a.info for a in structures)


@pytest.mark.unit
@pytest.mark.parametrize("diverse", [False, True])
def test_select_diverse_seeds_reproducible_for_a_seed(diverse):
    """Same inputs and seed -> same choice, so a restart re-derives the
    same MD seeds (and a different seed gives a different draw)."""
    from ase import Atoms

    from alomancy.utils.seed_selection import select_diverse_seeds

    pool = []
    for i in range(30):
        symbols = ["H2", "O2", "HO", "H3", "O3", "H2O"][i % 6]
        a = Atoms(
            symbols,
            positions=[[0, 0, 0.8 * k + 0.01 * i] for k in range(len(Atoms(symbols)))],
        )
        a.info["source"] = i
        pool.append(a)

    def pick(seed):
        chosen = select_diverse_seeds(
            "al_loop_0",
            "md",
            pool,
            num_of_md_starts=4,
            enforce_chemical_diversity=diverse,
            seed=seed,
        )
        return [a.info["source"] for a in chosen]

    assert pick(803) == pick(803)
    assert any(pick(803) != pick(s) for s in (804, 805, 806))
