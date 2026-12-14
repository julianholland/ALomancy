"""Unit tests for external_property_validation/relaxation.py -- relaxing a
validated structure with the model. EMT stands in for a trained model: it
covers Pd, is deterministic and needs no model file."""

import logging
from collections.abc import Iterator

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from alomancy.external_property_validation.config import (
    EXTERNAL_PROPERTY_VALIDATION_DEFAULTS,
    RELAX_OPTIMIZERS,
)
from alomancy.external_property_validation.relaxation import (
    _OPTIMIZERS,
    relax_structure,
)

_RELAX = dict(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["relaxation"])  # fmax 1e-3, FIRE
# EMT's own Pd fcc equilibrium (not the experimental 3.89 Angstrom).
_EMT_PD_FCC_A = 3.8787


def _pd():
    atoms = bulk("Pd", "fcc", a=3.80, cubic=True)
    atoms.info["validation_name"] = "Pd_fcc"
    return atoms


@pytest.fixture
def warnings_seen() -> Iterator[list[str]]:
    """Warning messages logged by alomancy (caplog doesn't see them:
    propagate=False on the "alomancy" logger)."""
    messages: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                messages.append(record.getMessage())

    al_logger = logging.getLogger("alomancy")
    handler = _Collector()
    al_logger.addHandler(handler)
    try:
        yield messages
    finally:
        al_logger.removeHandler(handler)


@pytest.mark.unit
def test_optimizers_match_the_config_check():
    assert set(_OPTIMIZERS) == set(RELAX_OPTIMIZERS)


@pytest.mark.unit
def test_relaxation_reaches_the_model_equilibrium_and_keeps_symmetry():
    relaxed, converged = relax_structure(_pd(), EMT(), _RELAX, cell=True)
    assert converged is True
    assert np.allclose(relaxed.cell.lengths(), _EMT_PD_FCC_A, atol=1e-3)
    assert np.allclose(relaxed.cell.angles(), 90)


@pytest.mark.unit
def test_hcp_relaxation_keeps_its_hexagonal_angles():
    relaxed, converged = relax_structure(
        bulk("Pd", "hcp", a=2.7, c=4.5), EMT(), _RELAX, cell=True
    )
    assert converged
    assert np.allclose(relaxed.cell.angles(), [90, 90, 120])


@pytest.mark.unit
@pytest.mark.parametrize("optimizer", RELAX_OPTIMIZERS)
def test_every_optimizer_finds_the_same_minimum(optimizer):
    relaxed, converged = relax_structure(
        _pd(), EMT(), {**_RELAX, "optimizer": optimizer}, cell=True
    )
    assert converged
    assert np.allclose(relaxed.cell.lengths(), _EMT_PD_FCC_A, atol=1e-3)


@pytest.mark.unit
def test_fixed_cell_moves_only_the_atoms():
    atoms = _pd()
    atoms.positions[0] += [0.05, 0.0, 0.0]
    relaxed, converged = relax_structure(atoms, EMT(), _RELAX, cell=False)
    assert converged
    assert np.allclose(relaxed.cell, atoms.cell)
    assert not np.allclose(relaxed.positions, atoms.positions)


@pytest.mark.unit
def test_not_converged_returns_false_and_warns(warnings_seen):
    _, converged = relax_structure(_pd(), EMT(), {**_RELAX, "steps": 1}, cell=True)
    assert converged is False
    assert any("Pd_fcc did not relax" in m for m in warnings_seen)


@pytest.mark.unit
def test_input_is_untouched_and_output_is_clean():
    """The same structure is relaxed by every committee model: each must
    start from the original, and no calculator or symmetry constraint may
    leak into the tests that follow (a strained cell for Cij has lower
    symmetry than the one FixSymmetry would keep imposing)."""
    atoms = _pd()
    cell, positions = atoms.cell.copy(), atoms.positions.copy()

    relaxed, _ = relax_structure(atoms, EMT(), _RELAX, cell=True)

    assert np.allclose(atoms.cell, cell)
    assert np.allclose(atoms.positions, positions)
    assert atoms.calc is None
    assert relaxed.calc is None
    assert relaxed.constraints == []
    assert relaxed.info["validation_name"] == "Pd_fcc"
