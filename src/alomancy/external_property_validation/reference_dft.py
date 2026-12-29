"""QoI references computed with this run's high-accuracy evaluator (DFT).

For every property with ``recalculate: true``, each validated structure
of that config_type gets a *request*: the QoI module's reference frames
(on a grid offset from the model's; see qoi/__init__.py) to label with DFT. The
labelled frames are fitted as the model's QoI is, the fit is stored as a
``source: dft`` record on the structure, and the frames go to training as
``config_type: qoi_<name>``.

A QoI that can reuse labelled frames already in the database
(``existing_points``; the EOS reuses the parent and its stretch/compress
frames, existing_data.py) fits them together with its own. When they are
enough on their own (fit_reference's minimum), the request has no frames
and is fitted without DFT. Reused frames are never added to the database
again.

A request is identified by what decides its result (QoI, its settings, the
structure's geometry, the seed, the evaluator's level of theory and the
reused frames): a
structure whose record already carries the same ``request_id`` is not
recalculated, so restarts and later loops cost nothing, while changing the
settings or the evaluator computes it again.

Pure functions; the workflow submits the DFT and writes the database
(ActiveLearningWorkflow._compute_qoi_references).
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ase import Atoms

from alomancy.external_property_validation.config import (
    PROPERTY_OPTIONS,
    properties_for,
    recalculate_pairs,
)
from alomancy.external_property_validation.references import make_record
from alomancy.external_property_validation.structures import (
    NAME_KEY,
    reference_records,
)
from alomancy.high_accuracy_evaluation.high_accuracy_calc_interface import (
    DFT_INPUT_DIGEST_KEY,
)
from alomancy.high_accuracy_evaluation.level_of_theory import (
    LEVEL_OF_THEORY_KEY,
    LevelOfTheory,
    stored_identity_id,
)
from alomancy.registry import resolve
from alomancy.utils.dataset_curation import geometry_digest

logger = logging.getLogger(__name__)

PARENT_ID_KEY = "qoi_parent_id"
REQUEST_ID_KEY = "qoi_request_id"


@dataclass
class ReferenceRequest:
    """One structure's DFT reference for one QoI."""

    qoi: str
    parent: Atoms
    kwargs: dict
    request_id: str
    frames: list[Atoms] = field(default_factory=list)
    existing: list[Atoms] = field(default_factory=list)

    @property
    def parent_id(self) -> int:
        return int(self.parent.info["global_db_id"])


def qoi_config_type(qoi: str) -> str:
    """config_type of the training frames a QoI reference adds."""
    return f"qoi_{qoi}"


def request_id(
    qoi: str,
    kwargs: dict,
    parent: Atoms,
    seed: int,
    level_id: str,
    existing: list[Atoms] | None = None,
) -> str:
    """What decides a request's result, hashed. *existing*: the reused
    frames, by DFT input digest (so new stretch data makes a new request)."""
    # recalculate/d3 decide whether and how the model is compared, not the
    # reference itself.
    settings = {k: v for k, v in kwargs.items() if k not in PROPERTY_OPTIONS}
    payload: dict[str, Any] = {
        "qoi": qoi,
        "settings": settings,
        "geometry": geometry_digest(parent),
        "seed": seed,
        "level_of_theory_id": level_id,
    }
    if existing:
        payload["existing"] = sorted(
            str(f.info.get(DFT_INPUT_DIGEST_KEY) or geometry_digest(f))
            for f in existing
        )
    text = json.dumps(
        payload,
        sort_keys=True,
        default=str,
    )
    return "qref-" + hashlib.sha256(text.encode()).hexdigest()[:12]


def pending_requests(
    structures: list[Atoms],
    cfg: dict,
    *,
    seed: int,
    level_id: str,
    candidates: dict[str, dict[int, list[Atoms]]] | None = None,
) -> list[ReferenceRequest]:
    """The requests ``recalculate`` asks for that have no record yet, each
    with the frames to label (config_type qoi_<name>, parent id and request
    id in info) and the database frames it reuses. *structures*:
    validation_structures of the recalculated config_types. *candidates*:
    {qoi: {parent global_db_id: frames it may reuse}}
    (existing_data.stretch_frames_by_parent for eos,
    surface_slabs_by_parent for surface_energy), labelled at *level_id*. A
    request whose reused frames reach the QoI's minimum has no frames to
    label; a QoI with ``remaining_frames`` labels only the frames its reused
    ones don't cover."""
    candidates = candidates or {}
    requests = []
    for config_type, qoi in recalculate_pairs(cfg):
        kwargs = properties_for(cfg, config_type)[qoi]
        module = resolve("external_property_qoi", qoi)
        for parent in structures:
            if parent.info.get("config_type") != config_type:
                continue
            existing = _existing(
                module, parent, candidates.get(qoi, {}), kwargs, level_id
            )
            rid = request_id(qoi, kwargs, parent, seed, level_id, existing)
            if any(r.get("request_id") == rid for r in reference_records(parent, qoi)):
                continue
            minimum = getattr(module, "min_reference_points", None)
            remaining = getattr(module, "remaining_frames", None)
            if minimum is not None and len(existing) >= minimum:
                frames = []
            else:
                frames = module.reference_frames(parent, kwargs, seed=seed)
                if remaining is not None:
                    frames = remaining(frames, existing)
            for frame in frames:
                frame.info["config_type"] = qoi_config_type(qoi)
                frame.info[PARENT_ID_KEY] = int(parent.info["global_db_id"])
                frame.info[REQUEST_ID_KEY] = rid
            requests.append(
                ReferenceRequest(
                    qoi=qoi,
                    parent=parent,
                    kwargs=kwargs,
                    request_id=rid,
                    frames=frames,
                    existing=existing,
                )
            )
    return requests


def _existing(
    module: Any,
    parent: Atoms,
    candidates: dict[int, list[Atoms]],
    kwargs: dict,
    level_id: str,
) -> list[Atoms]:
    """The database frames *module* reuses for *parent*: its
    ``existing_points`` of the parent (only if labelled at *level_id*) and
    its candidates. Empty for a QoI without ``existing_points``."""
    existing_points = getattr(module, "existing_points", None)
    if existing_points is None:
        return []
    own = parent
    if stored_identity_id(parent.info) != level_id:
        own = parent.copy()
        own.info.pop("REF_energy", None)
    return list(
        existing_points(
            own, candidates.get(int(parent.info["global_db_id"]), []), kwargs
        )
    )


def fit_requests(
    requests: list[ReferenceRequest], labelled: list[Atoms]
) -> dict[int, dict[str, dict]]:
    """The reference records the labelled frames give, {parent global_db_id:
    {qoi: record}}. A request whose fit fails (too few frames survived the
    DFT filters, or the fit itself) gets no record (warning
    ``external_property_validation_reference_failed``)."""
    by_request: dict[str, list[Atoms]] = {}
    for frame in labelled:
        by_request.setdefault(str(frame.info.get(REQUEST_ID_KEY)), []).append(frame)

    records: dict[int, dict[str, dict]] = {}
    for request in requests:
        new = by_request.get(request.request_id, [])
        frames = [*request.existing, *new]
        name = request.parent.info.get(NAME_KEY, request.parent.get_chemical_formula())
        try:
            values = resolve("external_property_qoi", request.qoi).fit_reference(
                frames, request.kwargs
            )
        except ValueError as exc:
            logger.warning(
                "external property validation: no DFT %s reference for %s: %s",
                request.qoi,
                name,
                exc,
                extra={
                    "event": "external_property_validation_reference_failed",
                    "data": {"structure": name, "qoi": request.qoi},
                },
            )
            continue
        record = make_record(values, source="dft", level=_frame_level(frames))
        record["request_id"] = request.request_id
        record["n_frames"] = len(new)
        record["n_existing_frames"] = len(request.existing)
        records.setdefault(request.parent_id, {})[request.qoi] = record
    return records


def _frame_level(frames: list[Atoms]) -> LevelOfTheory | None:
    """The level of theory the orchestrator stamped on the frames."""
    for frame in frames:
        text = frame.info.get(LEVEL_OF_THEORY_KEY)
        if text:
            return LevelOfTheory.from_json(str(text))
    return None


def describe(requests: list[ReferenceRequest]) -> dict[str, Any]:
    """Counts for the log: {qoi: {"structures": n, "frames": n}}."""
    summary: dict[str, Any] = {}
    for r in requests:
        entry = summary.setdefault(
            r.qoi, {"structures": 0, "frames": 0, "reused_frames": 0}
        )
        entry["structures"] += 1
        entry["frames"] += len(r.frames)
        entry["reused_frames"] += len(r.existing)
    return summary
