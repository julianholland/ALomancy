"""Unit tests for external_property_validation/references.py -- reference
records: normalising, choosing which to compare with a model (by
dispersion), comparing, replacing on recalculation; and the Materials
Project elasticity fetch (live, integration)."""

import json
import os

import pytest

from alomancy.external_property_validation import references as refs
from alomancy.high_accuracy_evaluation.level_of_theory import LevelOfTheory

_PBE = LevelOfTheory(code="qe", method="PBE", dispersion="none")
_PBE_D3 = LevelOfTheory(code="qe", method="PBE", dispersion="D3(BJ)")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, []),
        ({"bulk_modulus_GPa": 1.0}, [{"bulk_modulus_GPa": 1.0, "source": "user"}]),
        ('{"bulk_modulus_GPa": 1.0}', [{"bulk_modulus_GPa": 1.0, "source": "user"}]),
        (
            [{"bulk_modulus_GPa": 1.0, "source": "mp"}],
            [{"bulk_modulus_GPa": 1.0, "source": "mp"}],
        ),
    ],
)
def test_normalise_records_accepts_every_stored_form(value, expected):
    assert refs.normalise_records(value) == expected


@pytest.mark.unit
@pytest.mark.parametrize("value", [3.0, [1, 2], "not json"])
def test_normalise_records_rejects_anything_else(value):
    with pytest.raises(ValueError, match=r"Pd\.qoi_eos"):
        refs.normalise_records(value, where="Pd.qoi_eos")


@pytest.mark.unit
def test_records_are_compared_with_the_model_of_matching_dispersion():
    plain = refs.make_record({}, source="dft", level=_PBE)
    d3 = refs.make_record({}, source="user", level=_PBE_D3)
    unknown = refs.make_record({}, source="user", level=None)
    records = [plain, d3, unknown]
    assert refs.comparable_records(records, model_has_dispersion=False) == [
        plain,
        unknown,
    ]
    assert refs.comparable_records(records, model_has_dispersion=True) == [d3]


@pytest.mark.unit
def test_compare_reports_errors_on_shared_keys_only():
    model = {
        "bulk_modulus_GPa": 110.0,
        "volume_per_atom": 12.0,
        "bulk_modulus_derivative": None,
        "elastic_eigenvalues_GPa": [10.0, 20.0],
    }
    record = refs.make_record(
        {
            "bulk_modulus_GPa": 100.0,
            "bulk_modulus_derivative": 4.5,
            "elastic_eigenvalues_GPa": [9.0, 21.0],
        },
        source="dft",
        level=_PBE,
    )
    out = refs.compare(
        model,
        record,
        (
            "bulk_modulus_GPa",
            "volume_per_atom",
            "bulk_modulus_derivative",
            "elastic_eigenvalues_GPa",
        ),
        committee={"bulk_modulus_GPa": {"std": 3.0}},
    )
    assert set(out["keys"]) == {"bulk_modulus_GPa", "elastic_eigenvalues_GPa"}
    b = out["keys"]["bulk_modulus_GPa"]
    assert b["error"] == pytest.approx(10.0)
    assert b["relative_error"] == pytest.approx(0.1)
    assert b["committee_std"] == 3.0
    assert out["keys"]["elastic_eigenvalues_GPa"]["error"] == [1.0, -1.0]
    assert out["source"] == "dft"
    assert out["level_of_theory_id"] == _PBE.identity_id()
    assert out["dispersion_unspecified"] is False
    json.dumps(out)


@pytest.mark.unit
def test_upsert_replaces_the_same_source_and_level_only():
    old = refs.make_record({"x": 1.0}, source="dft", level=_PBE)
    mp = refs.make_record({"x": 2.0}, source="mp", level=refs.MP_LEVEL_OF_THEORY)
    new = refs.make_record({"x": 3.0}, source="dft", level=_PBE)
    other_level = refs.make_record({"x": 4.0}, source="dft", level=_PBE_D3)
    assert refs.upsert_record([old, mp], new) == [mp, new]
    assert refs.upsert_record([old, mp], other_level) == [old, mp, other_level]


@pytest.mark.unit
def test_make_record_rejects_an_unknown_source():
    with pytest.raises(ValueError, match="source"):
        refs.make_record({}, source="literature", level=None)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("MP_API_KEY"), reason="needs MP_API_KEY")
def test_live_mp_elasticity_for_diamond_and_pd():
    records = refs.fetch_mp_elastic_records(["mp-66", "mp-2", "mp-1"])
    assert set(records) >= {"mp-66", "mp-2"}
    diamond = records["mp-66"]
    assert diamond["source"] == "mp"
    assert diamond["level_of_theory"]["dispersion"] == "none"
    assert 400 < diamond["bulk_modulus_hill_GPa"] < 470
    assert len(diamond["elastic_eigenvalues_GPa"]) == 6
    # orientation-dependent Cij are not compared, only kept
    assert "C11_GPa" not in diamond
    assert len(diamond["elastic_tensor_ieee_GPa"]) == 6
    json.dumps(records)
