"""SevenNet models trained before the backends were split (sevenn 0.10.4,
e3nn 0.4.4, ALomancy < 1.5) load in today's sevenn (alomancy[sevennet],
sevenn >= 0.13) and predict what they predicted then, through the ASE
calculator and the torch-sim engine alike."""

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from alomancy.mlip.base import get_trainer

_DATA = Path(__file__).parent / "data"
_CHECKPOINT = _DATA / "sevennet_0.10.4_tiny.pth"
_REFERENCE = json.loads((_DATA / "sevennet_0.10.4_tiny_predictions.json").read_text())
_CONFIG = {"sevennet_kwargs": {"train": {"device": "cpu"}}}


def _structures() -> list[Atoms]:
    out = []
    for i, reps in enumerate([(1, 1, 1), (2, 1, 1)]):
        a = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(reps)
        a[0].symbol = "O"
        a.rattle(0.07, seed=40 + i)
        out.append(a)
    gas = molecule("O2")
    gas.center(vacuum=4.0)
    gas.pbc = False
    out.append(gas)
    return out


@pytest.mark.unit
def test_a_sevenn_010_model_predicts_as_it_did():
    pytest.importorskip("sevenn")
    calc = get_trainer("sevennet", _CONFIG).get_calculator(_CHECKPOINT, device="cpu")
    for atoms, ref in zip(_structures(), _REFERENCE["results"], strict=True):
        atoms.calc = calc
        assert atoms.get_potential_energy() == pytest.approx(ref["energy"], abs=1e-5)
        np.testing.assert_allclose(atoms.get_forces(), ref["forces"], atol=1e-5)
        if "stress" in ref:
            np.testing.assert_allclose(atoms.get_stress(), ref["stress"], atol=1e-6)


@pytest.mark.unit
def test_a_sevenn_010_model_runs_in_the_torchsim_engine():
    # torch_sim first: without it, sevenn.torchsim raises a plain
    # ImportError, which importorskip doesn't skip (Python 3.10/3.11, where
    # the torchsim extra isn't installed).
    pytest.importorskip("torch_sim")
    pytest.importorskip("sevenn.torchsim")  # sevenn >= 0.12.1
    from alomancy.mlip.torchsim_engine import static_predict

    model = get_trainer("sevennet", _CONFIG).get_torchsim_model(
        _CHECKPOINT, device="cpu"
    )
    results = static_predict(model, _structures(), 100, with_stress=True)
    for result, ref in zip(results, _REFERENCE["results"], strict=True):
        assert result["energy"] == pytest.approx(ref["energy"], abs=1e-4)
        np.testing.assert_allclose(result["forces"], ref["forces"], atol=1e-5)
        if "stress" in ref:
            np.testing.assert_allclose(result["stress"], ref["stress"], atol=1e-6)
        else:
            assert "stress" not in result
