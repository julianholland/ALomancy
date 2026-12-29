"""Unit tests for external_property_validation/reference_dft.py -- which
DFT references are pending, their frames, and fitting the labelled frames
into records. EMT stands in for DFT."""

import logging
from collections.abc import Iterator

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import BFGS

from alomancy.external_property_validation import reference_dft as rd
from alomancy.external_property_validation.config import (
    resolve_external_property_validation_config,
)
from alomancy.external_property_validation.references import make_record
from alomancy.high_accuracy_evaluation.level_of_theory import (
    LevelOfTheory,
    stamp_level_of_theory,
)

_LEVEL = LevelOfTheory(code="qe", method="PBE", dispersion="none")
_SEED = 803


_RECALC = {"recalculate": True}


def _cfg(recalculate=("eos", "elastic_constants")):
    """eos and elastic constants on init_MP and init_crystal; the
    *recalculate* ones recalculated on init_crystal only."""
    return resolve_external_property_validation_config(
        {
            "enabled": True,
            "config_types": {
                "init_MP": ["eos", "elastic_constants"],
                "init_crystal": [
                    {name: _RECALC if name in recalculate else {}}
                    for name in ("eos", "elastic_constants")
                ],
            },
        }
    )


def _structure(config_type, gid, a=3.88, **info):
    atoms = bulk("Pd", "fcc", a=a)
    atoms.info.update(
        config_type=config_type,
        global_db_id=gid,
        validation_name=f"Pd_{config_type}_{gid}",
        **info,
    )
    return atoms


def _dft(frames):
    """EMT as the orchestrator: GO at fixed cell when needs_relaxation,
    REF_* labels, the level of theory stamped."""
    out = []
    for frame in frames:
        frame = frame.copy()
        frame.calc = EMT()
        if frame.info.get("needs_relaxation"):
            BFGS(frame, logfile=None).run(fmax=1e-4, steps=100)
        frame.info["REF_energy"] = frame.get_potential_energy()
        frame.arrays["REF_forces"] = frame.get_forces()
        frame.info["REF_stresses"] = frame.get_stress()
        frame.calc = None
        out.append(frame)
    return stamp_level_of_theory(out, _LEVEL)


@pytest.fixture
def warnings_seen() -> Iterator[list[str]]:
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
def test_requests_cover_recalculated_config_types_only():
    structures = [_structure("init_MP", 0), _structure("init_crystal", 1)]
    requests = rd.pending_requests(
        structures, _cfg(), seed=_SEED, level_id=_LEVEL.identity_id()
    )
    assert [(r.qoi, r.parent_id) for r in requests] == [
        ("eos", 1),
        ("elastic_constants", 1),
    ]
    for request in requests:
        for frame in request.frames:
            assert frame.info["config_type"] == f"qoi_{request.qoi}"
            assert frame.info[rd.PARENT_ID_KEY] == 1
            assert frame.info[rd.REQUEST_ID_KEY] == request.request_id


@pytest.mark.unit
def test_request_id_follows_what_decides_the_result():
    cfg = _cfg()
    atoms = _structure("init_crystal", 1)
    kwargs = cfg["config_types"]["init_crystal"]["eos"]
    base = rd.request_id("eos", kwargs, atoms, _SEED, "lot-a")
    assert base == rd.request_id("eos", kwargs, atoms.copy(), _SEED, "lot-a")
    # recalculate/d3 (whether and how the model is compared) don't change the
    # reference
    assert base == rd.request_id(
        "eos", {**kwargs, "recalculate": False, "d3": True}, atoms, _SEED, "lot-a"
    )
    assert base != rd.request_id("eos", {**kwargs, "n_steps": 7}, atoms, _SEED, "lot-a")
    assert base != rd.request_id("eos", kwargs, atoms, _SEED, "lot-b")
    assert base != rd.request_id(
        "eos", kwargs, _structure("init_crystal", 1, a=3.9), _SEED, "lot-a"
    )


@pytest.mark.unit
def test_a_stored_record_of_the_same_request_is_not_recalculated():
    cfg = _cfg(recalculate=("eos",))
    atoms = _structure("init_crystal", 1)
    rid = rd.request_id(
        "eos", cfg["config_types"]["init_crystal"]["eos"], atoms, _SEED, "lot-a"
    )
    stale = make_record({"bulk_modulus_GPa": 1.0}, source="dft", level=_LEVEL)
    atoms.info["qoi_eos"] = [{**stale, "request_id": "qref-old"}]
    assert len(rd.pending_requests([atoms], cfg, seed=_SEED, level_id="lot-a")) == 1
    atoms.info["qoi_eos"] = [{**stale, "request_id": rid}]
    assert rd.pending_requests([atoms], cfg, seed=_SEED, level_id="lot-a") == []


@pytest.mark.unit
def test_labelled_frames_give_dft_records_with_their_level_of_theory():
    structures = [_structure("init_crystal", 1), _structure("init_crystal", 2, a=3.9)]
    requests = rd.pending_requests(
        structures, _cfg(), seed=_SEED, level_id=_LEVEL.identity_id()
    )
    labelled = _dft([f for r in requests for f in r.frames])

    records = rd.fit_requests(requests, labelled)

    assert set(records) == {1, 2}
    assert set(records[1]) == {"eos", "elastic_constants"}
    eos = records[1]["eos"]
    assert eos["source"] == "dft"
    assert eos["level_of_theory_id"] == _LEVEL.identity_id()
    assert eos["request_id"] == requests[0].request_id
    assert eos["n_frames"] == len(requests[0].frames)
    # EMT Pd: V0 and B0 of EMT's own minimum, whatever cell it started from
    assert records[2]["eos"]["volume_per_atom"] == pytest.approx(
        eos["volume_per_atom"], rel=1e-3
    )
    elastic = records[1]["elastic_constants"]
    assert elastic["bulk_modulus_hill_GPa"] == pytest.approx(
        eos["bulk_modulus_GPa"], rel=0.1
    )


@pytest.mark.unit
def test_a_request_short_of_frames_gets_no_record_and_warns(warnings_seen):
    cfg = _cfg(recalculate=("eos",))
    (request,) = rd.pending_requests(
        [_structure("init_crystal", 1)], cfg, seed=_SEED, level_id="lot-a"
    )
    labelled = _dft(request.frames[:3])  # the DFT filters dropped the rest
    assert rd.fit_requests([request], labelled) == {}
    assert any("no DFT eos reference" in m for m in warnings_seen)


@pytest.mark.unit
def test_frames_never_repeat_the_model_grid():
    """The reference volumes sit between the model's (same relative grid)."""
    cfg = _cfg(recalculate=("eos",))
    atoms = _structure("init_crystal", 1)
    (request,) = rd.pending_requests([atoms], cfg, seed=_SEED, level_id="lot-a")
    ratios = np.array([f.get_volume() / atoms.get_volume() for f in request.frames])
    model = np.linspace(0.9, 1.1, 9)
    assert np.min(np.abs(ratios[:, None] - model[None, :])) > 0.01


# --------------------------------------------------------------------------
# reusing labelled stretch/compress frames (eos.existing_points)
# --------------------------------------------------------------------------


def _scaled(parent, ratios, level=_LEVEL):
    """Stretch/compress frames of *parent* at these volume ratios,
    labelled (EMT) at *level*."""
    frames = []
    for ratio in ratios:
        frame = parent.copy()
        frame.info = {"config_type": "init_stretch_compress"}
        frame.set_cell(parent.cell * ratio ** (1 / 3), scale_atoms=True)
        frames.append(frame)
    return stamp_level_of_theory(_dft(frames), level)


def _labelled_parent(gid=1, level=_LEVEL):
    (parent,) = _dft([_structure("init_crystal", gid)])
    for key in ("config_type", "global_db_id", "validation_name"):
        parent.info[key] = _structure("init_crystal", gid).info[key]
    return stamp_level_of_theory([parent], level)[0]


_EOS_ONLY = {"recalculate": ("eos",)}


@pytest.mark.unit
def test_enough_stretch_frames_in_range_need_no_dft():
    parent = _labelled_parent()
    # four in volume_range (with the parent: five), two outside it
    candidates = {1: _scaled(parent, [0.92, 0.96, 1.04, 1.08, 0.6, 1.6])}
    (request,) = rd.pending_requests(
        [parent],
        _cfg(**_EOS_ONLY),
        seed=_SEED,
        level_id=_LEVEL.identity_id(),
        candidates={"eos": candidates},
    )
    assert request.frames == []
    assert len(request.existing) == 5

    (records,) = rd.fit_requests([request], []).values()
    record = records["eos"]
    assert record["n_frames"] == 0
    assert record["n_existing_frames"] == 5

    # the same B0 (within the fit's spread) as the offset grid's own DFT
    (own,) = rd.pending_requests(
        [_structure("init_crystal", 1)],
        _cfg(**_EOS_ONLY),
        seed=_SEED,
        level_id=_LEVEL.identity_id(),
    )
    (own_records,) = rd.fit_requests([own], _dft(own.frames)).values()
    assert record["bulk_modulus_GPa"] == pytest.approx(
        own_records["eos"]["bulk_modulus_GPa"], rel=0.03
    )
    assert record["volume_per_atom"] == pytest.approx(
        own_records["eos"]["volume_per_atom"], rel=1e-3
    )


@pytest.mark.unit
def test_too_few_stretch_frames_join_the_offset_grid():
    parent = _labelled_parent()
    (request,) = rd.pending_requests(
        [parent],
        _cfg(**_EOS_ONLY),
        seed=_SEED,
        level_id=_LEVEL.identity_id(),
        candidates={"eos": {1: _scaled(parent, [0.95, 1.05])}},
    )
    assert len(request.existing) == 3
    assert len(request.frames) == 10
    (records,) = rd.fit_requests([request], _dft(request.frames)).values()
    assert records["eos"]["n_frames"] == 10
    assert records["eos"]["n_existing_frames"] == 3
    assert len(records["eos"]["curve"]["volume_per_atom"]) == 13


@pytest.mark.unit
def test_a_parent_from_another_level_of_theory_is_not_reused():
    parent = _labelled_parent(level=LevelOfTheory(code="vasp", method="PBE"))
    (request,) = rd.pending_requests(
        [parent],
        _cfg(**_EOS_ONLY),
        seed=_SEED,
        level_id=_LEVEL.identity_id(),
        candidates={"eos": {1: _scaled(parent, [0.95, 1.05])}},
    )
    assert len(request.existing) == 2
    assert "REF_energy" in parent.info  # the stored structure is untouched


@pytest.mark.unit
def test_new_stretch_data_makes_a_new_request():
    parent = _labelled_parent()
    cfg = _cfg(**_EOS_ONLY)
    level_id = _LEVEL.identity_id()
    (before,) = rd.pending_requests([parent], cfg, seed=_SEED, level_id=level_id)
    (after,) = rd.pending_requests(
        [parent],
        cfg,
        seed=_SEED,
        level_id=level_id,
        candidates={"eos": {1: _scaled(parent, [0.95])}},
    )
    assert before.request_id != after.request_id
    # stored under the old id: with the new frame it is computed again
    parent.info["qoi_eos"] = [
        {
            **make_record({"bulk_modulus_GPa": 1.0}, source="dft", level=_LEVEL),
            "request_id": before.request_id,
        }
    ]
    assert rd.pending_requests([parent], cfg, seed=_SEED, level_id=level_id) == []
    assert rd.pending_requests(
        [parent],
        cfg,
        seed=_SEED,
        level_id=level_id,
        candidates={"eos": {1: _scaled(parent, [0.95])}},
    )


@pytest.mark.unit
def test_elastic_constants_reuse_nothing():
    parent = _labelled_parent()
    (request,) = rd.pending_requests(
        [parent],
        _cfg(recalculate=("elastic_constants",)),
        seed=_SEED,
        level_id=_LEVEL.identity_id(),
        candidates={"eos": {1: _scaled(parent, [0.95, 0.97, 1.03, 1.05])}},
    )
    assert request.existing == []
    assert request.frames


def _surface_cfg():
    return resolve_external_property_validation_config(
        {
            "enabled": True,
            "config_types": {"init_crystal": [{"surface_energy": _RECALC}]},
        }
    )


@pytest.mark.unit
def test_surface_initialisation_slabs_make_a_surface_reference_without_dft():
    """A cell-relaxed parent whose init_surface slabs are all labelled:
    the request has no frames and its fit uses them."""
    from alomancy.initialize.surfaces import build_slabs

    parent = _labelled_parent()
    parent.info["relax_cell"] = True
    kwargs = _surface_cfg()["config_types"]["init_crystal"]["surface_energy"]
    slabs = _dft(build_slabs(parent, kwargs))
    (request,) = rd.pending_requests(
        [parent],
        _surface_cfg(),
        seed=_SEED,
        level_id=_LEVEL.identity_id(),
        candidates={"surface_energy": {1: slabs}},
    )
    assert request.frames == []
    assert len(request.existing) == len(slabs) + 1
    (records,) = rd.fit_requests([request], []).values()
    record = records["surface_energy"]
    assert record["source"] == "dft"
    assert len(record["surface_energy_J_m2"]) == 3
    assert record["n_frames"] == 0

    # Without the slabs, they are labelled (the relaxed parent is reused);
    # without relax_cell on the parent, the bulk is relaxed too.
    (request,) = rd.pending_requests(
        [parent], _surface_cfg(), seed=_SEED, level_id=_LEVEL.identity_id()
    )
    assert len(request.frames) == len(slabs)
    parent.info.pop("relax_cell")
    (request,) = rd.pending_requests(
        [parent], _surface_cfg(), seed=_SEED, level_id=_LEVEL.identity_id()
    )
    assert len(request.frames) == len(slabs) + 1
