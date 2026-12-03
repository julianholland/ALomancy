"""Unit tests for validation/structures.py -- building the structures of
validation.structures and relaxing them with a calculator. EMT stands in
for a trained model: it covers Pd, is deterministic and needs no model."""

import logging
from collections.abc import Iterator

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read, write

from alomancy.validation.config import RELAX_OPTIMIZERS, VALIDATION_DEFAULT_KWARGS
from alomancy.validation.structures import (
    _OPTIMIZERS,
    build_structure,
    relax_structure,
)

_RELAX = dict(VALIDATION_DEFAULT_KWARGS["relaxation"])  # fmax 1e-3, FIRE
# EMT's own Pd fcc equilibrium (not the experimental 3.89 Angstrom).
_EMT_PD_FCC_A = 3.8787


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
    """validate_validation_config accepts exactly the optimizers that
    relax_structure can build."""
    assert set(_OPTIMIZERS) == set(RELAX_OPTIMIZERS)


# --------------------------------------------------------------------------
# build_structure
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_bulk_defaults_to_the_conventional_cubic_cell():
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.94})
    assert len(atoms) == 4
    assert np.allclose(atoms.cell.cellpar(), [3.94, 3.94, 3.94, 90, 90, 90])
    assert atoms.info["validation_name"] == "Pd_fcc"


@pytest.mark.unit
def test_bulk_passes_ase_keywords_through():
    atoms = build_structure(
        {"name": "Pd_bcc", "bulk": "Pd", "crystalstructure": "bcc", "a": 3.11}
    )
    assert len(atoms) == 2
    assert np.allclose(atoms.cell.lengths(), 3.11)


@pytest.mark.unit
def test_explicit_cubic_false_gives_the_primitive_cell():
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.94, "cubic": False})
    assert len(atoms) == 1


@pytest.mark.unit
def test_hcp_has_no_cubic_cell_and_falls_back_to_its_standard_cell():
    atoms = build_structure(
        {"name": "Pd_hcp", "bulk": "Pd", "crystalstructure": "hcp", "a": 2.75, "c": 4.5}
    )
    assert len(atoms) == 2
    assert np.allclose(atoms.cell.cellpar()[3:], [90, 90, 120])


@pytest.mark.unit
def test_file_is_read(tmp_path):
    path = tmp_path / "Pd.extxyz"
    write(path, [bulk("Pd", "fcc", a=3.9), bulk("Pd", "bcc", a=3.1)])
    assert len(build_structure({"name": "first", "file": str(path)})) == 1
    second = build_structure({"name": "second", "file": str(path), "index": 1})
    assert np.allclose(second.cell.lengths(), bulk("Pd", "bcc", a=3.1).cell.lengths())
    assert second.info["validation_name"] == "second"


@pytest.mark.unit
def test_mp_id_is_read_from_the_cache_without_network(tmp_path, monkeypatch):
    """A cached mp_id structure never reaches Materials Project: with no
    API key, a network call would fail."""
    monkeypatch.delenv("MP_API_KEY", raising=False)
    write(tmp_path / "Pd_mp.extxyz", bulk("Pd", "fcc", a=3.9, cubic=True))
    atoms = build_structure({"name": "Pd_mp", "mp_id": "mp-2"}, cache_dir=tmp_path)
    assert len(atoms) == 4
    assert atoms.info["validation_name"] == "Pd_mp"


# --------------------------------------------------------------------------
# relax_structure
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_relaxation_reaches_the_model_equilibrium_and_keeps_symmetry():
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.80})
    relaxed, converged = relax_structure(atoms, EMT(), _RELAX, cell=True)
    assert converged is True
    assert relaxed.info["validation_relaxed"] is True
    assert np.allclose(relaxed.cell.lengths(), _EMT_PD_FCC_A, atol=1e-3)
    assert np.allclose(relaxed.cell.angles(), 90)


@pytest.mark.unit
def test_hcp_relaxation_keeps_its_hexagonal_angles():
    atoms = build_structure(
        {"name": "Pd_hcp", "bulk": "Pd", "crystalstructure": "hcp", "a": 2.7, "c": 4.5}
    )
    relaxed, converged = relax_structure(atoms, EMT(), _RELAX, cell=True)
    assert converged
    assert np.allclose(relaxed.cell.angles(), [90, 90, 120])


@pytest.mark.unit
@pytest.mark.parametrize("optimizer", RELAX_OPTIMIZERS)
def test_every_optimizer_finds_the_same_minimum(optimizer):
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.80})
    relaxed, converged = relax_structure(
        atoms, EMT(), {**_RELAX, "optimizer": optimizer}, cell=True
    )
    assert converged
    assert np.allclose(relaxed.cell.lengths(), _EMT_PD_FCC_A, atol=1e-3)


@pytest.mark.unit
def test_fixed_cell_moves_only_the_atoms():
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.80})
    atoms.positions[0] += [0.05, 0.0, 0.0]
    relaxed, converged = relax_structure(atoms, EMT(), _RELAX, cell=False)
    assert converged
    assert np.allclose(relaxed.cell, atoms.cell)
    assert not np.allclose(relaxed.positions, atoms.positions)


@pytest.mark.unit
def test_not_converged_returns_false_and_warns(warnings_seen):
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.80})
    relaxed, converged = relax_structure(
        atoms, EMT(), {**_RELAX, "steps": 1}, cell=True
    )
    assert converged is False
    assert relaxed.info["validation_relaxed"] is False
    assert any("Pd_fcc did not relax" in m for m in warnings_seen)


@pytest.mark.unit
def test_input_is_untouched_and_output_is_clean():
    """The same structure is relaxed by every committee model: each must
    start from the original, and no calculator or symmetry constraint may
    leak into the tests that follow (a strained cell for Cij has lower
    symmetry than the one FixSymmetry would keep imposing)."""
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.80})
    cell, positions = atoms.cell.copy(), atoms.positions.copy()

    relaxed, _ = relax_structure(atoms, EMT(), _RELAX, cell=True)

    assert np.allclose(atoms.cell, cell)
    assert np.allclose(atoms.positions, positions)
    assert atoms.calc is None
    assert relaxed.calc is None
    assert relaxed.constraints == []
    assert relaxed.info["validation_name"] == "Pd_fcc"


@pytest.mark.unit
def test_relaxed_structure_survives_an_extxyz_round_trip(tmp_path):
    atoms = build_structure({"name": "Pd_fcc", "bulk": "Pd", "a": 3.80})
    relaxed, _ = relax_structure(atoms, EMT(), _RELAX, cell=True)
    write(tmp_path / "relaxed.extxyz", relaxed)
    back = read(tmp_path / "relaxed.extxyz")
    assert back.info["validation_name"] == "Pd_fcc"
    assert back.info["validation_relaxed"] is True
    assert back.info["validation_relaxed_energy"] == pytest.approx(
        relaxed.info["validation_relaxed_energy"]
    )
