"""The surface_energy QoI: surface energies against an independent ASE slab,
the Wulff shape, the DFT reference path (frames, reuse of init_surface
slabs, fit), a binary's chemical potential range, settings and plots. EMT
stands in for both the model and DFT."""

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.calculators.emt import EMT
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

from alomancy.analysis.report.sections import _qoi_report_plots
from alomancy.external_property_validation.config import (
    TEST_DEFAULTS,
    resolve_external_property_validation_config,
    validate_external_property_validation_config,
)
from alomancy.external_property_validation.qoi import surface_energy as se
from alomancy.external_property_validation.references import compare
from alomancy.initialize.surfaces import SURFACE_KWARGS_DEFAULTS, build_slabs
from alomancy.registry import resolve

_RELAX = {"optimizer": "BFGS", "fmax": 0.001, "steps": 500}


def _kwargs(**overrides) -> dict:
    return {**TEST_DEFAULTS["surface_energy"], **overrides}


def _relaxed_pt() -> Atoms:
    pt = bulk("Pt", "fcc", a=3.92)
    pt.calc = EMT()
    BFGS(FrechetCellFilter(pt), logfile=None).run(fmax=1e-5, steps=500)
    pt.calc = None
    pt.info["validation_name"] = "Pt_init_MP_0"
    return pt


@pytest.fixture(scope="module")
def pt() -> Atoms:
    return _relaxed_pt()


@pytest.fixture(scope="module")
def pt_result(pt) -> dict:
    return se.run(pt, EMT(), _kwargs(), seed=0, relaxation=_RELAX)


def _label(frames: list[Atoms]) -> list[Atoms]:
    """EMT as the DFT: a bulk relaxes its cell, a slab its free atoms."""
    out = []
    for frame in frames:
        atoms = frame.copy()
        atoms.calc = EMT()
        target = FrechetCellFilter(atoms) if frame.info.get("relax_cell") else atoms
        BFGS(target, logfile=None).run(fmax=_RELAX["fmax"], steps=_RELAX["steps"])
        atoms.info["REF_energy"] = float(atoms.get_potential_energy())
        atoms.calc = None
        out.append(atoms)
    return out


# --- surface energies and the Wulff shape -----------------------------------


@pytest.mark.unit
@pytest.mark.slow
def test_pt_111_matches_an_independent_ase_slab(pt, pt_result):
    e_bulk = EMT().get_potential_energy(pt) / len(pt)
    a = pt.cell.lengths()[0] * np.sqrt(2)
    slab = fcc111("Pt", size=(1, 1, 9), a=a, vacuum=8.0)
    slab.pbc = (True, True, False)
    slab.calc = EMT()
    BFGS(slab, logfile=None).run(fmax=_RELAX["fmax"])
    area = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1]))
    expected = (
        (slab.get_potential_energy() - len(slab) * e_bulk)
        / (2 * area)
        * se.EV_PER_A2_TO_J_PER_M2
    )
    assert pt_result["surface_energy_J_m2"]["1 1 1|Pt6"] == pytest.approx(
        expected, rel=1e-3
    )


@pytest.mark.unit
@pytest.mark.slow
def test_pt_facets_are_ordered_and_the_wulff_shape_adds_up(pt_result):
    gamma = {k.split("|")[0]: v for k, v in pt_result["surface_energy_J_m2"].items()}
    assert gamma["1 1 1"] < gamma["1 0 0"] < gamma["1 1 0"]
    assert pt_result["lowest_surface_energy_J_m2"] == gamma["1 1 1"]
    fractions = pt_result["wulff_area_fraction"]
    assert sum(fractions.values()) == pytest.approx(1.0)
    # EMT Pt: a truncated octahedron, (110) not on it.
    assert fractions["1 1 1"] > fractions["1 0 0"] > 0
    assert fractions["1 1 0"] == 0
    assert pt_result["n_wulff_facets"] == 2


# --- the DFT reference ------------------------------------------------------


@pytest.mark.unit
@pytest.mark.slow
def test_reference_from_labelled_frames_matches_the_model_run(pt, pt_result):
    frames = se.reference_frames(pt, _kwargs(), seed=0)
    bulk_frames = [f for f in frames if "slab_key" not in f.info]
    assert len(bulk_frames) == 1
    assert bulk_frames[0].info["relax_cell"] is True
    assert all(f.info["qoi_name"] == "surface_energy" for f in frames)
    reference = se.fit_reference(_label(frames), _kwargs())
    for key, gamma in pt_result["surface_energy_J_m2"].items():
        assert reference["surface_energy_J_m2"][key] == pytest.approx(gamma, rel=1e-3)
    assert reference["n_wulff_facets"] == pt_result["n_wulff_facets"]


@pytest.mark.unit
def test_surface_initialisation_slabs_are_reused(pt):
    """A cell-relaxed parent and its labelled init_surface slabs cover the
    reference: no frame left to label. Without relax_cell on the parent the
    bulk is still relaxed."""
    parent = pt.copy()
    parent.info.update(REF_energy=-1.0, relax_cell=True, dft_input_digest="p")
    slabs = build_slabs(parent, _kwargs())
    for slab in slabs:
        slab.info["REF_energy"] = -1.0
    frames = se.reference_frames(parent, _kwargs(), seed=0)

    existing = se.existing_points(parent, slabs, _kwargs())
    assert len(existing) == len(slabs) + 1
    assert se.remaining_frames(frames, existing) == []

    parent.info.pop("relax_cell")
    existing = se.existing_points(parent, slabs[1:], _kwargs())
    left = se.remaining_frames(frames, existing)
    assert [f.info.get("slab_key") for f in left] == [None, slabs[0].info["slab_key"]]


@pytest.mark.unit
def test_slabs_of_other_settings_are_not_reused(pt):
    """A thicker slab of the same facet (other min_slab_thickness) is not
    one reference_frames would cut."""
    parent = pt.copy()
    parent.info.update(REF_energy=-1.0, relax_cell=True)
    thick = build_slabs(parent, _kwargs(min_slab_thickness=20.0))
    for slab in thick:
        slab.info["REF_energy"] = -1.0
    assert se.existing_points(parent, thick, _kwargs()) == [parent]


@pytest.mark.unit
def test_fit_reference_needs_a_bulk_and_a_slab(pt):
    with pytest.raises(ValueError, match="need at least one of each"):
        se.fit_reference(_label([pt]), _kwargs())


# --- binaries ---------------------------------------------------------------


def _synthetic(composition, energy_per_atom, slabs) -> dict:
    """A result as run gives it, from made-up energies (cubic 4 Å cell)."""
    return se._finish(
        {
            "bulk_formula": "".join(composition),
            "bulk_composition": composition,
            "bulk_energy_per_atom": energy_per_atom,
            "lattice": (np.eye(3) * 4.0).tolist(),
            "slabs": slabs,
        },
        _kwargs(),
        elemental={},
    )


def _slab(miller, counts, energy, area=10.0) -> dict:
    termination = "".join(f"{el}{n}" for el, n in counts.items())
    return {
        "slab_key": f"{miller}|{termination}|0.0000",
        "miller_index": miller,
        "termination": termination,
        "surface_area": area,
        "counts": counts,
        "energy": energy,
        "symmetric": True,
    }


@pytest.mark.unit
def test_binary_surface_energy_is_a_line_in_the_chemical_potential():
    """NaCl from made-up energies: Na at -1.3, Cl at -1.8 eV/atom, NaCl at
    -3 eV/atom, so dH_f = -2.9 eV per formula unit and d_mu(Na) runs from
    -2.9 to 0. A Na5Cl6 slab has one Na too few: its gamma rises with
    d_mu(Na) at 1/2A per eV; a stoichiometric slab's is flat."""
    compound = _synthetic(
        {"Cl": 1, "Na": 1},
        -3.0,
        [
            _slab("1 1 1", {"Na": 5, "Cl": 6}, -31.0),
            _slab("1 0 0", {"Na": 6, "Cl": 6}, -35.0),
        ],
    )
    # Without the elements only the stoichiometric slab has a gamma.
    assert set(compound["surface_energy_J_m2"]) == {"1 0 0|Na6Cl6"}
    assert compound["chemical_potential"] is None
    results = {
        "NaCl": compound,
        "Na": _synthetic({"Na": 1}, -1.3, [_slab("1 0 0", {"Na": 4}, -4.0)]),
        "Cl": _synthetic({"Cl": 1}, -1.8, [_slab("1 0 0", {"Cl": 4}, -6.0)]),
    }
    combined = se.combine(results, dict.fromkeys(results, _kwargs()))["NaCl"]
    potential = combined["chemical_potential"]
    assert potential["element"] == "Na"
    assert potential["delta_mu_range_eV"] == pytest.approx([-2.9, 0.0])
    assert potential["delta_mu_eV"] == pytest.approx(-1.45)
    to_si = se.EV_PER_A2_TO_J_PER_M2 / 20.0
    lines = combined["surface_energy_lines_J_m2"]
    assert lines["1 1 1|Na5Cl6"][1] == pytest.approx(to_si)
    assert lines["1 0 0|Na6Cl6"] == pytest.approx([(-35.0 + 36.0) * to_si, 0.0])
    # mu(Na) = -1.3 - 1.45, mu(Cl) = -6 - mu(Na)
    mu_na = -1.3 - 1.45
    expected = (-31.0 - 5 * mu_na - 6 * (-6.0 - mu_na)) * to_si
    assert combined["surface_energy_J_m2"]["1 1 1|Na5Cl6"] == pytest.approx(expected)


@pytest.mark.unit
def test_a_binary_without_its_elements_warns():
    results = {
        "NaCl": _synthetic(
            {"Cl": 1, "Na": 1}, -3.0, [_slab("1 1 1", {"Na": 5, "Cl": 6}, -31.0)]
        )
    }
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    se.logger.addHandler(handler)
    try:
        combined = se.combine(results, {"NaCl": _kwargs()})
    finally:
        se.logger.removeHandler(handler)
    assert combined["NaCl"]["surface_energy_J_m2"] == {}
    assert [getattr(r, "event", None) for r in records] == [
        "surface_energy_no_elemental_reference"
    ]


@pytest.mark.unit
def test_three_elements_give_stoichiometric_slabs_only():
    result = _synthetic(
        {"Ba": 1, "O": 3, "Ti": 1},
        -8.0,
        [
            _slab("1 0 0", {"Ba": 2, "Ti": 2, "O": 6}, -78.0),
            _slab("1 1 0", {"Ba": 2, "Ti": 1, "O": 4}, -50.0),
        ],
    )
    assert set(result["surface_energy_J_m2"]) == {"1 0 0|Ba2Ti2O6"}
    assert result["surface_energy_lines_J_m2"] == {}


# --- comparison, settings, registry, plots ------------------------------------


@pytest.mark.unit
def test_dicts_are_compared_per_sub_key():
    model = {"surface_energy_J_m2": {"1 1 1|Pt6": 1.1, "1 0 0|Pt8": 1.3}}
    record = {"surface_energy_J_m2": {"1 1 1|Pt6": 1.0, "1 1 0|Pt12": 1.5}}
    keys = compare(model, record, se.COMPARED_KEYS)["keys"]
    assert list(keys) == ["surface_energy_J_m2[1 1 1|Pt6]"]
    assert keys["surface_energy_J_m2[1 1 1|Pt6]"]["error"] == pytest.approx(0.1)


@pytest.mark.unit
def test_slab_settings_match_surface_initialisation():
    defaults = dict(TEST_DEFAULTS["surface_energy"])
    assert defaults.pop("chemical_potential") == 0.5
    slab_keys = set(SURFACE_KWARGS_DEFAULTS) - {"enabled", "bulk_sources", "formulas"}
    assert defaults == {k: SURFACE_KWARGS_DEFAULTS[k] for k in slab_keys}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"chemical_potential": 2}, r"init_MP\.surface_energy\.chemical_potential"),
        ({"max_miller_index": 0}, r"init_MP\.surface_energy\.max_miller_index"),
        ({"max_num_of_atoms": -1}, "max_num_of_atoms"),
        ({"bulk_sources": {}}, "unknown key"),
    ],
)
def test_settings_are_checked(settings, match):
    cfg = resolve_external_property_validation_config(
        {"enabled": True, "config_types": {"init_MP": [{"surface_energy": settings}]}}
    )
    with pytest.raises(ValueError, match=match):
        validate_external_property_validation_config(cfg)


@pytest.mark.unit
def test_registered_with_its_optional_entry_points():
    qoi = resolve("external_property_qoi", "surface_energy")
    assert qoi.compared_keys == se.COMPARED_KEYS
    assert qoi.combine is se.combine
    assert qoi.remaining_frames is se.remaining_frames
    assert qoi.plot_with_references is True


@pytest.mark.unit
@pytest.mark.slow
def test_wulff_plot_with_a_reference_is_shown_in_the_report(pt_result, tmp_path):
    reference = dict(pt_result)
    reference["surface_energy_J_m2"] = {
        k: v * (1.3 if k.startswith("1 0 0") else 1.0)
        for k, v in pt_result["surface_energy_J_m2"].items()
    }
    reference.update(se._wulff(reference["lattice"], reference["surface_energy_J_m2"]))
    reference.update(source="dft", level_of_theory={"method": "PBE"})
    best = tmp_path / "plots" / "best"
    paths = se.plot(pt_result, best, references=[reference])
    assert sorted(p.name for p in paths) == [
        "surface_energy_Pt_init_MP_0.png",
        "surface_energy_wulff_Pt_init_MP_0.png",
    ]
    assert all(p.stat().st_size > 0 for p in paths)
    assert _qoi_report_plots(best) == [best / "surface_energy_wulff_Pt_init_MP_0.png"]
