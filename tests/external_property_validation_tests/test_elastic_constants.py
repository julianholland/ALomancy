"""Unit tests for external_property_validation/qoi/elastic_constants.py --
C from the stress-strain slopes, its orientation-independent invariants,
and the DFT reference frames and their fit. EMT stands in for a trained
model and for DFT."""

import json

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from alomancy.external_property_validation.config import (
    EXTERNAL_PROPERTY_VALIDATION_DEFAULTS,
    TEST_DEFAULTS,
)
from alomancy.external_property_validation.qoi import FRAME_QOI_KEY, offset_grid
from alomancy.external_property_validation.qoi import elastic_constants as ec
from alomancy.external_property_validation.relaxation import relax_structure
from alomancy.registry import resolve

_RELAX = dict(EXTERNAL_PROPERTY_VALIDATION_DEFAULTS["relaxation"])
_SEED = 803


def _kwargs(**overrides) -> dict:
    return {
        **TEST_DEFAULTS["elastic_constants"],
        "config_types": ["init_MP"],
        **overrides,
    }


def _relaxed(atoms):
    atoms.info["validation_name"] = "Pd"
    relaxed, converged = relax_structure(atoms, EMT(), _RELAX, cell=True)
    assert converged
    return relaxed


def _emt_label(frames):
    """Label frames as the DFT orchestrator would (REF_* keys); a frame
    flagged needs_relaxation is relaxed at fixed cell first, as _run_go
    does."""
    from ase.optimize import BFGS

    for frame in frames:
        frame.calc = EMT()
        if frame.info.get("needs_relaxation"):
            BFGS(frame, logfile=None).run(fmax=1e-4, steps=200)
        frame.info["REF_energy"] = frame.get_potential_energy()
        frame.arrays["REF_forces"] = frame.get_forces()
        frame.info["REF_stresses"] = frame.get_stress()
        frame.calc = None
    return frames


@pytest.fixture(scope="module")
def pd_cubic():
    return _relaxed(bulk("Pd", "fcc", a=3.9, cubic=True))


@pytest.fixture(scope="module")
def pd_result(pd_cubic):
    return ec.run(pd_cubic, EMT(), _kwargs(), seed=_SEED, relaxation=_RELAX)


@pytest.mark.unit
def test_registry_resolves_to_this_module():
    entry = resolve("external_property_qoi", "elastic_constants")
    assert entry.run is ec.run
    assert entry.reference_frames is ec.reference_frames
    assert entry.fit_reference is ec.fit_reference
    assert entry.compared_keys == ec.COMPARED_KEYS


@pytest.mark.unit
def test_cubic_tensor_has_cubic_symmetry_and_is_stable(pd_result):
    r = pd_result
    assert r["C11_GPa"] == pytest.approx(r["C22_GPa"], rel=1e-3)
    assert r["C11_GPa"] == pytest.approx(r["C33_GPa"], rel=1e-3)
    assert r["C12_GPa"] == pytest.approx(r["C13_GPa"], rel=1e-3)
    assert r["C44_GPa"] == pytest.approx(r["C66_GPa"], rel=1e-3)
    assert r["C11_GPa"] > r["C12_GPa"] > 0
    assert r["mechanically_stable"] is True
    assert r["asymmetry_GPa"] < 1.0
    # cubic: Voigt and Reuss bulk moduli coincide, B = (C11 + 2 C12) / 3
    assert r["bulk_modulus_voigt_GPa"] == pytest.approx(
        r["bulk_modulus_reuss_GPa"], rel=1e-6
    )
    assert r["bulk_modulus_hill_GPa"] == pytest.approx(
        (r["C11_GPa"] + 2 * r["C12_GPa"]) / 3, rel=1e-6
    )
    assert "zener_anisotropy" in r
    json.dumps(r)


@pytest.mark.unit
def test_invariants_do_not_depend_on_the_cell_orientation(pd_result):
    """The primitive fcc cell has other Cartesian Cij than the cubic one,
    but the same moduli and Mandel eigenvalues: what a reference in
    another orientation (MP's IEEE frame) is compared on."""
    primitive = _relaxed(bulk("Pd", "fcc", a=3.9))
    prim = ec.run(primitive, EMT(), _kwargs(), seed=_SEED, relaxation=_RELAX)
    for key in ("bulk_modulus_hill_GPa", "shear_modulus_hill_GPa", "poisson_ratio"):
        assert prim[key] == pytest.approx(pd_result[key], rel=2e-3)
    assert prim["elastic_eigenvalues_GPa"] == pytest.approx(
        pd_result["elastic_eigenvalues_GPa"], rel=2e-3
    )

    rotated = ec.invariants_from_tensor(pd_result["elastic_tensor_GPa"])
    assert rotated["bulk_modulus_hill_GPa"] == pytest.approx(
        pd_result["bulk_modulus_hill_GPa"]
    )


@pytest.mark.unit
def test_internal_relaxation_uses_the_relaxation_block(pd_cubic):
    """relax_ions follows the validation's relaxation settings: a run
    limited to zero steps gives a different (unrelaxed) C44 for a
    two-atom-basis crystal."""
    diamond = _relaxed(bulk("C", "diamond", a=3.57))
    relaxed = ec.run(diamond, EMT(), _kwargs(), seed=_SEED, relaxation=_RELAX)
    unrelaxed = ec.run(
        diamond, EMT(), _kwargs(), seed=_SEED, relaxation={**_RELAX, "steps": 0}
    )
    assert relaxed["relax_ions"] is True
    assert relaxed["C44_GPa"] != pytest.approx(unrelaxed["C44_GPa"], rel=1e-3)


@pytest.mark.unit
def test_reference_frames_cover_every_voigt_strain_on_the_offset_grid(pd_cubic):
    kwargs = _kwargs(n_points=5, strain=0.01)
    frames = ec.reference_frames(pd_cubic, kwargs, seed=_SEED)
    strains = offset_grid(-0.01, 0.01, 5)
    assert len(frames) == 6 * len(strains)
    for j in range(6):
        mine = sorted(f.info["qoi_strain"] for f in frames if f.info["qoi_voigt"] == j)
        assert mine == pytest.approx(list(strains))
    assert all(f.info[FRAME_QOI_KEY] == "elastic_constants" for f in frames)
    # four atoms: internal relaxation at fixed cell
    assert all(f.info["needs_relaxation"] is True for f in frames)


@pytest.mark.unit
def test_one_atom_reference_frames_are_single_points():
    one = bulk("Pd", "fcc", a=3.9)
    frames = ec.reference_frames(one, _kwargs(), seed=_SEED)
    assert all(f.info["needs_relaxation"] is False for f in frames)


@pytest.mark.unit
def test_fit_reference_matches_the_model(pd_cubic, pd_result):
    kwargs = _kwargs()
    reference = ec.fit_reference(
        _emt_label(ec.reference_frames(pd_cubic, kwargs, seed=_SEED)), kwargs
    )
    for key in ("C11_GPa", "C12_GPa", "C44_GPa", "bulk_modulus_hill_GPa"):
        assert reference[key] == pytest.approx(pd_result[key], rel=0.02)
    assert set(ec.COMPARED_KEYS) <= set(reference)


@pytest.mark.unit
def test_fit_reference_needs_three_points_per_strain(pd_cubic):
    frames = _emt_label(ec.reference_frames(pd_cubic, _kwargs(), seed=_SEED))
    without_xy = [
        f for f in frames if f.info["qoi_voigt"] != 5 or f.info["qoi_strain"] > 0.005
    ]
    with pytest.raises(ValueError, match="strain xy"):
        ec.fit_reference(without_xy, _kwargs())


@pytest.mark.unit
def test_plot_writes_the_tensor_and_the_curves(pd_result, tmp_path):
    paths = ec.plot(pd_result, tmp_path)
    assert [p.name for p in paths] == [
        "elastic_tensor_Pd.png",
        "elastic_stress_strain_Pd.png",
    ]
    assert all(p.is_file() for p in paths)
