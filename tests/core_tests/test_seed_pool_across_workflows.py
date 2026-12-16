"""An earlier loop's picks seed later loops whichever workflow picked them.

With structure_generation.structure_selection_kwargs.selectable_configs set,
the seed pool used to add only config_type "high_sd" (the committee
workflow's picks), so random_selection and novelty_selection picks never
seeded MD or EZGA again. Each workflow labels its picks here through its own
high_accuracy_evaluate, they go through the real GlobalDatabase, and the
next loop's eligibility filter must keep them.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms

from alomancy.core.active_learning_workflow import LoopContext
from alomancy.core.entry import ALomancy
from alomancy.utils.seed_selection import filter_eligible_structures


def _jobs_dict(minimal_jobs_dict, al_workflow: str) -> dict:
    minimal_jobs_dict["general"] = {
        "al_workflow": al_workflow,
        "elements": ["H"],
        "num_of_al_loops": 2,
        "plots": False,
        "num_of_structures_per_loop": 1,
        "dataset_kwargs": {"target_config_types": ["IsolatedAtom"], "test_ratio": 0.1},
    }
    if al_workflow == "committee_uncertainty":
        committee = minimal_jobs_dict.pop("mlip_committee")
        minimal_jobs_dict["general"]["committee_uncertainty_kwargs"] = {
            "num_of_models_in_committee": committee.pop("num_of_models_in_committee")
        }
        minimal_jobs_dict["training"] = committee
    else:
        minimal_jobs_dict["training"] = minimal_jobs_dict.pop("mlip_committee")
        del minimal_jobs_dict["training"]["num_of_models_in_committee"]
    return minimal_jobs_dict


def _ctx(loop: int) -> LoopContext:
    base_name = f"al_loop_{loop}"
    return LoopContext(
        loop=loop,
        base_name=base_name,
        workdir=Path("results", base_name),
        train=[],
        test=[],
        train_only=False,
        plots_dir=Path("results/current_plots", base_name),
    )


def _dimer(d: float, labelled: bool = False) -> Atoms:
    a = Atoms("H2", positions=[[0, 0, 0], [d, 0, 0]], cell=[6] * 3, pbc=True)
    if labelled:
        a.info["REF_energy"] = -1.0
        a.arrays["REF_forces"] = np.zeros((2, 3))
    return a


@pytest.mark.unit
@pytest.mark.parametrize(
    ("al_workflow", "pick_type"),
    [
        ("committee_uncertainty", "high_sd"),
        ("random_selection", "random_selection"),
        ("novelty_selection", "novelty_selection"),
    ],
)
def test_earlier_picks_seed_the_next_loop(
    tmp_path, minimal_jobs_dict, monkeypatch, shared_db, al_workflow, pick_type
):
    monkeypatch.chdir(tmp_path)
    wf = ALomancy(_jobs_dict(minimal_jobs_dict, al_workflow)).workflow
    wf.db = shared_db
    assert pick_type == wf.NEW_STRUCTURE_CONFIG_TYPE

    seed = _dimer(0.74, labelled=True)
    seed.info["config_type"] = "init_amorphous"
    with patch(
        "alomancy.core.active_learning_workflow._evaluator_orchestrate",
        return_value=[_dimer(0.9, labelled=True)],
    ):
        (pick,) = wf.high_accuracy_evaluate(_ctx(0), [_dimer(0.9)])
    shared_db.add_structures([seed, pick], split="train")

    train = shared_db.get_train_atoms()
    eligible = filter_eligible_structures(train, selectable_configs=["init_amorphous"])

    assert sorted(a.info["config_type"] for a in eligible) == sorted(
        ["init_amorphous", pick_type]
    )
    (reloaded_pick,) = [a for a in eligible if a.info["config_type"] == pick_type]
    assert reloaded_pick.info["al_loop"] == 0
