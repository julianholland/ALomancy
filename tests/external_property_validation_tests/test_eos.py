"""Unit tests for external_property_validation/qoi/eos.py -- E(V), its fit,
the random volume windows, and the DFT reference frames and their fit.
EMT stands in for a trained model and for DFT (it covers Pd)."""

import json
import logging
from collections.abc import Iterator

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from alomancy.external_property_validation.config import (
    EXTERNAL_PROPERTY_VALIDATION_DEFAULTS,
    TEST_DEFAULTS,
)
from alomancy.external_property_validation.qoi import (
    FRAME_QOI_KEY,
    eos,
    model_grid,
    offset_grid,
)
from alomancy.external_property_validation.relaxation import relax_structure
from alomancy.registry import resolve

_RELAX = dict(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["relaxation"])
_SEED = 803


def _kwargs(**overrides) -> dict:
    """The resolved eos block: TEST_DEFAULTS with *overrides*."""
    return {**TEST_DEFAULTS["eos"], "config_types": ["init_MP"], **overrides}


def _pd(a: float = 3.80, name: str = "Pd_fcc"):
    atoms = bulk("Pd", "fcc", a=a, cubic=True)
    atoms.info["validation_name"] = name
    return atoms


def _relaxed(atoms=None):
    atoms, converged = relax_structure(atoms or _pd(), EMT(), _RELAX, cell=True)
    assert converged
    return atoms


def _emt_label(frames):
    """Label frames as the DFT orchestrator would (REF_* keys)."""
    for frame in frames:
        frame.calc = EMT()
        frame.info["REF_energy"] = frame.get_potential_energy()
        frame.arrays["REF_forces"] = frame.get_forces()
        frame.info["REF_stresses"] = frame.get_stress()
        frame.calc = None
    return frames


@pytest.fixture(scope="module")
def pd_fcc():
    """Pd fcc at EMT's equilibrium (shared: relaxing once is enough)."""
    return _relaxed()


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
def test_registry_resolves_to_this_module():
    entry = resolve("external_property_qoi", "eos")
    assert entry.run is eos.run
    assert entry.plot is eos.plot
    assert entry.reference_frames is eos.reference_frames
    assert entry.fit_reference is eos.fit_reference
    assert entry.compared_keys == eos.COMPARED_KEYS


@pytest.mark.unit
def test_fit_finds_the_relaxed_equilibrium(pd_fcc):
    result = eos.run(pd_fcc, EMT(), _kwargs(), seed=_SEED)

    v_relaxed = pd_fcc.get_volume() / len(pd_fcc)
    assert result["volume_per_atom"] == pytest.approx(v_relaxed, rel=1e-3)
    assert result["lattice_constant"] == pytest.approx(
        pd_fcc.cell.lengths()[0], rel=1e-3
    )
    assert result["minimum_in_range"] is True
    assert result["fit_rms_meV_per_atom"] < 1.0


@pytest.mark.unit
def test_bulk_modulus_and_derivative_are_physical(pd_fcc):
    """EMT Pd: B0 ~ 179 GPa, B' ~ 5 (B' of metals is typically 4-6)."""
    result = eos.run(pd_fcc, EMT(), _kwargs(), seed=_SEED)
    assert 150 < result["bulk_modulus_GPa"] < 210
    assert 3 < result["bulk_modulus_derivative"] < 7


@pytest.mark.unit
def test_quantities_are_per_atom(pd_fcc):
    """The 4-atom cubic and the 1-atom primitive cell give the same EOS."""
    primitive = _relaxed(bulk("Pd", "fcc", a=3.80))
    assert len(primitive) == 1

    cubic = eos.run(pd_fcc, EMT(), _kwargs(), seed=_SEED)
    prim = eos.run(primitive, EMT(), _kwargs(), seed=_SEED)
    for key in ("volume_per_atom", "energy_per_atom", "bulk_modulus_GPa"):
        assert prim[key] == pytest.approx(cubic[key], rel=1e-3)
    assert "lattice_constant" not in prim  # the primitive fcc cell isn't cubic


@pytest.mark.unit
def test_curve_has_n_steps_points_over_volume_range(pd_fcc):
    result = eos.run(
        pd_fcc, EMT(), _kwargs(n_steps=11, volume_range=[0.94, 1.06]), seed=_SEED
    )
    volumes = np.asarray(result["curve"]["volume_per_atom"])
    v_ref = pd_fcc.get_volume() / len(pd_fcc)
    assert len(volumes) == len(result["curve"]["energy_per_atom"]) == 11
    assert volumes.min() == pytest.approx(0.94 * v_ref)
    assert volumes.max() == pytest.approx(1.06 * v_ref)


@pytest.mark.unit
def test_input_structure_is_untouched(pd_fcc):
    cell, positions = pd_fcc.cell.copy(), pd_fcc.positions.copy()
    eos.run(pd_fcc, EMT(), _kwargs(n_random_windows=2), seed=_SEED)
    assert np.allclose(pd_fcc.cell, cell)
    assert np.allclose(pd_fcc.positions, positions)
    assert pd_fcc.calc is None


@pytest.mark.unit
def test_hcp_keeps_its_cell_shape(warnings_seen):
    """hcp: isotropic scaling at fixed c/a, no lattice_constant (not cubic)."""
    hcp = _relaxed(bulk("Pd", "hcp", a=2.7, c=4.5))
    result = eos.run(hcp, EMT(), _kwargs(), seed=_SEED)
    a, _, c = result["cell_lengths"]
    assert c / a == pytest.approx(hcp.cell.lengths()[2] / hcp.cell.lengths()[0])
    assert "lattice_constant" not in result
    assert result["minimum_in_range"] is True
    assert warnings_seen == []


@pytest.mark.unit
def test_sj_eos_has_no_derivative_but_fits(pd_fcc):
    result = eos.run(pd_fcc, EMT(), _kwargs(eos_type="sj"), seed=_SEED)
    assert result["bulk_modulus_GPa"] == pytest.approx(179, rel=0.05)
    assert result["bulk_modulus_derivative"] is None
    assert result["fit_rms_meV_per_atom"] is None


@pytest.mark.unit
def test_minimum_outside_the_sampled_volumes_warns(warnings_seen):
    """A structure far from equilibrium (unrelaxed, compressed by 10% in
    volume) sampled over a narrow range has its minimum outside it."""
    squeezed = _pd(a=3.60, name="Pd_squeezed")
    result = eos.run(squeezed, EMT(), _kwargs(volume_range=[0.98, 1.02]), seed=_SEED)
    assert result["minimum_in_range"] is False
    assert any("no fitted minimum of Pd_squeezed" in m for m in warnings_seen)


# --------------------------------------------------------------------------
# random volume windows
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("n_windows", [0, None])
def test_no_windows_by_default(pd_fcc, n_windows):
    result = eos.run(pd_fcc, EMT(), _kwargs(n_random_windows=n_windows), seed=_SEED)
    assert result["windows"] == []


@pytest.mark.unit
def test_windows_bracket_the_equilibrium_inside_volume_range(pd_fcc):
    result = eos.run(
        pd_fcc, EMT(), _kwargs(n_random_windows=10, volume_range=[0.9, 1.1]), seed=_SEED
    )
    assert len(result["windows"]) == 10
    for window in result["windows"]:
        assert 0.9 <= window["v_min"] < 1 < window["v_max"] <= 1.1
        assert window["bulk_modulus_GPa"] == pytest.approx(
            result["bulk_modulus_GPa"], rel=0.02
        )


@pytest.mark.unit
def test_windows_are_reproducible_and_follow_the_seed(pd_fcc):
    def windows(seed, random_seed_steps=None):
        kwargs = _kwargs(n_random_windows=3, random_seed_steps=random_seed_steps)
        return eos.run(pd_fcc, EMT(), kwargs, seed=seed)["windows"]

    assert windows(_SEED) == windows(_SEED)
    assert windows(_SEED) != windows(_SEED + 1)
    # An explicit random_seed_steps overrides general.seed.
    assert windows(1, random_seed_steps=42) == windows(2, random_seed_steps=42)


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_result_is_json_serialisable(pd_fcc):
    result = eos.run(pd_fcc, EMT(), _kwargs(n_random_windows=2), seed=_SEED)
    assert json.loads(json.dumps(result)) == result


@pytest.mark.unit
def test_plot_writes_the_curve_and_the_windows(pd_fcc, tmp_path):
    result = eos.run(pd_fcc, EMT(), _kwargs(n_random_windows=3), seed=_SEED)
    paths = eos.plot(result, tmp_path / "plots")
    assert [p.name for p in paths] == ["eos_Pd_fcc.png", "eos_windows_Pd_fcc.png"]
    assert all(p.stat().st_size > 0 for p in paths)


@pytest.mark.unit
def test_plot_without_windows_writes_the_curve_only(pd_fcc, tmp_path):
    result = eos.run(pd_fcc, EMT(), _kwargs(), seed=_SEED)
    assert [p.name for p in eos.plot(result, tmp_path)] == ["eos_Pd_fcc.png"]


# --------------------------------------------------------------------------
# DFT reference: frames on the offset grid, and their fit


@pytest.mark.unit
def test_offset_grid_never_hits_the_model_grid():
    for lo, hi, n in (
        (0.9, 1.1, 9),
        (0.95, 1.05, 5),
        (-0.01, 0.01, 5),
        (-0.02, 0.02, 4),
    ):
        model = model_grid(lo, hi, n)
        offset = offset_grid(lo, hi, n)
        assert len(offset) == n + 1
        assert np.min(np.abs(offset[:, None] - model[None, :])) > 1e-6
        # symmetric about the model grid's centre
        assert np.mean(offset) == pytest.approx(np.mean(model))


@pytest.mark.unit
def test_reference_frames_are_single_points_on_the_offset_grid(pd_fcc):
    kwargs = _kwargs()
    frames = eos.reference_frames(pd_fcc, kwargs, seed=1)
    lo, hi = kwargs["volume_range"]
    ratios = [f.get_volume() / pd_fcc.get_volume() for f in frames]
    assert ratios == pytest.approx(list(offset_grid(lo, hi, kwargs["n_steps"])))
    for frame in frames:
        assert frame.info[FRAME_QOI_KEY] == "eos"
        assert frame.info["needs_relaxation"] is False
        assert np.allclose(frame.get_scaled_positions(), pd_fcc.get_scaled_positions())
        # nothing of the parent's info (its records, ids) is carried over
        assert "validation_name" not in frame.info


@pytest.mark.unit
def test_fit_reference_matches_the_model_fit(pd_fcc):
    """EMT as both model and DFT: the reference fit (offset grid) gives the
    model's V0 and B0."""
    kwargs = _kwargs()
    model = eos.run(pd_fcc, EMT(), kwargs, seed=_SEED)
    reference = eos.fit_reference(
        _emt_label(eos.reference_frames(pd_fcc, kwargs, seed=1)), kwargs
    )
    assert reference["volume_per_atom"] == pytest.approx(
        model["volume_per_atom"], rel=1e-3
    )
    assert reference["bulk_modulus_GPa"] == pytest.approx(
        model["bulk_modulus_GPa"], rel=0.02
    )
    assert set(eos.COMPARED_KEYS) <= set(reference)
    json.dumps(reference)


@pytest.mark.unit
def test_fit_reference_needs_enough_labelled_frames(pd_fcc):
    frames = _emt_label(eos.reference_frames(pd_fcc, _kwargs(), seed=1))[:4]
    with pytest.raises(ValueError, match="need at least 5"):
        eos.fit_reference(frames, _kwargs())
