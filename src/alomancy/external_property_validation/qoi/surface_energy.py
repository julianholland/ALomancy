"""Surface energies and the Wulff shape of a bulk structure.

The slabs are the ones surface initialisation cuts (initialize/surfaces.py
``build_slabs``): every symmetrically distinct Miller index up to
``max_miller_index``, every termination, the central part frozen. Each is
relaxed (ions only, cell fixed) and its surface energy is

    gamma = (E_slab - sum_i n_i mu_i) / 2A

(both surfaces of a symmetric slab; an asymmetric one gives the mean of
its two). The chemical potentials mu_i come from the bulk:

- an element: mu = E_bulk per atom;
- a stoichiometric slab of a compound: sum_i n_i mu_i is the bulk energy of
  as many formula units;
- a non-stoichiometric slab of a binary A_x B_y: mu_B = E_B + d_mu, with
  mu_A from x mu_A + y mu_B = E_bulk per formula unit, and d_mu between
  dH_f / y (poor in B) and 0 (rich in B). E_A and E_B are the energies per
  atom of the elemental bulks validated alongside (``combine``), so gamma is
  a line in d_mu; ``chemical_potential`` picks the point of the range
  (0 = poor in B, 1 = rich in B) at which gamma is compared and the Wulff
  shape drawn. B is the alphabetically last element.
- compounds of three or more elements: stoichiometric slabs only.

The Wulff shape (pymatgen ``WulffShape``, on the conventional standard
cell the Miller indices refer to) takes the lowest gamma of each Miller
index. A DFT reference relaxes the same bulk (cell too) and the same slabs,
and reuses the ``init_surface`` slabs surface initialisation already
labelled for that bulk (``existing_points``).
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.units import _e

from alomancy.external_property_validation.qoi import FRAME_QOI_KEY
from alomancy.external_property_validation.relaxation import optimizer_class
from alomancy.initialize.stages import PARENT_DIGEST_KEY, parent_key
from alomancy.initialize.surfaces import build_slabs, conventional_structure
from alomancy.utils.dft_utils import RELAX_CELL_KEY

logger = logging.getLogger(__name__)

_NAME = "surface_energy"
#: eV/Å² to J/m².
EV_PER_A2_TO_J_PER_M2 = _e * 1e20
# A Wulff facet family with a smaller share of the area isn't counted.
_MIN_AREA_FRACTION = 1e-3
# info key marking the bulk reference frame (slabs carry slab_key).
_ROLE_KEY = "qoi_surface_role"

#: Result keys a reference is compared on (dicts: per sub-key).
COMPARED_KEYS = (
    "surface_energy_J_m2",
    "wulff_area_fraction",
    "n_wulff_facets",
    "lowest_surface_energy_J_m2",
)
#: ``plot`` takes the comparable reference records as well.
PLOT_WITH_REFERENCES = True
#: The plots the report shows (glob patterns in the best model's plot folder).
REPORT_PLOTS = ("surface_energy_wulff_*.png",)


# --- entry points -----------------------------------------------------------


def run(
    atoms: Atoms,
    calc: Any,
    kwargs: dict,
    *,
    seed: int,  # noqa: ARG001 -- QoI signature; nothing random
    relaxation: dict | None = None,
) -> dict:
    """Surface energies of *atoms* (a bulk already relaxed with *calc*, cell
    included): every slab of it (``build_slabs`` with *kwargs*, the resolved
    surface_energy block) relaxed with *calc* at fixed cell with the
    *relaxation* block's optimiser. Compounds' non-stoichiometric slabs get
    their gamma in ``combine``, which knows the elemental bulks."""
    if relaxation is None:
        raise ValueError("surface_energy needs the validation's relaxation block.")
    bulk = atoms.copy()
    bulk.calc = calc
    e_bulk = float(bulk.get_potential_energy()) / len(bulk)
    records = []
    optimizer = optimizer_class(relaxation["optimizer"])
    for slab in _slabs(atoms, kwargs):
        relaxed = slab.copy()
        relaxed.calc = calc
        converged = bool(
            optimizer(relaxed, logfile=None).run(
                fmax=relaxation["fmax"], steps=relaxation["steps"]
            )
        )
        record = _slab_record(relaxed, float(relaxed.get_potential_energy()))
        record["relaxed"] = converged
        records.append(record)
        relaxed.calc = None
    result = _base(atoms, e_bulk, records)
    result["structure"] = _name(atoms)
    return _finish(result, kwargs, elemental={})


def reference_frames(
    atoms: Atoms,
    kwargs: dict,
    *,
    seed: int,  # noqa: ARG001 -- QoI signature; nothing random
) -> list[Atoms]:
    """Frames to label for the reference: the bulk (ions and cell relaxed)
    and every slab cut from *atoms* (ions relaxed, centre frozen). *atoms*
    should be the DFT-relaxed bulk (init_MP is), so the slabs are cut from
    the cell the bulk frame relaxes to."""
    bulk = Atoms(
        numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=True
    )
    bulk.info.update(
        {
            FRAME_QOI_KEY: _NAME,
            _ROLE_KEY: "bulk",
            "domain": "bulk",
            "needs_relaxation": True,
            RELAX_CELL_KEY: True,
        }
    )
    slabs = _slabs(atoms, kwargs, warn=False)
    for slab in slabs:
        slab.info[FRAME_QOI_KEY] = _NAME
    return [bulk, *slabs]


def existing_points(
    parent: Atoms, candidates: list[Atoms], kwargs: dict
) -> list[Atoms]:
    """The labelled structures already in the database fit_reference can
    use: *parent* when its DFT relaxation relaxed the cell (relax_cell), and
    the *candidates* (its ``init_surface`` slabs, existing_data.py) that are
    among the slabs reference_frames would cut (same slab_key and size)."""
    points = []
    if "REF_energy" in parent.info and parent.info.get(RELAX_CELL_KEY):
        points.append(parent)
    wanted = {_identity(s) for s in _slabs(parent, kwargs, warn=False)}
    points += [
        frame
        for frame in candidates
        if "REF_energy" in frame.info
        and "slab_key" in frame.info
        and _identity(frame) in wanted
    ]
    return points


def remaining_frames(frames: list[Atoms], existing: list[Atoms]) -> list[Atoms]:
    """*frames* (reference_frames) without those *existing* already covers:
    the bulk when a relaxed bulk is among them, and each slab held."""
    have_bulk = any("slab_key" not in f.info for f in existing)
    held = {_identity(f) for f in existing if "slab_key" in f.info}
    return [
        f
        for f in frames
        if ("slab_key" in f.info and _identity(f) not in held)
        or ("slab_key" not in f.info and not have_bulk)
    ]


def fit_reference(frames: list[Atoms], kwargs: dict) -> dict:
    """The reference from labelled frames: the bulk of lowest energy per
    atom and every slab (slab_key in info). Raises ValueError without a
    labelled bulk or slab."""
    labelled = [
        f
        for f in frames
        if "REF_energy" in f.info and not f.info.get("geometry_initial", False)
    ]
    bulks = [f for f in labelled if "slab_key" not in f.info]
    slabs = [f for f in labelled if "slab_key" in f.info]
    if not bulks or not slabs:
        raise ValueError(
            f"surface_energy reference: {len(bulks)} labelled bulk(s) and "
            f"{len(slabs)} labelled slab(s); need at least one of each"
        )
    bulk = min(bulks, key=lambda f: float(f.info["REF_energy"]) / len(f))
    result = _base(
        bulk,
        float(bulk.info["REF_energy"]) / len(bulk),
        [_slab_record(s, float(s.info["REF_energy"])) for s in slabs],
    )
    return _finish(result, kwargs, elemental={})


def combine(results: dict[str, dict], kwargs: dict[str, dict]) -> dict[str, dict]:
    """*results* ({structure name: result}, one model or one reference
    source) with the binary compounds' non-stoichiometric slabs filled in
    from the elemental bulks among them (lowest energy per atom per
    element). *kwargs*: each structure's settings."""
    elemental: dict[str, float] = {}
    for result in results.values():
        composition = result.get("bulk_composition") or {}
        if len(composition) == 1:
            (element,) = composition
            energy = float(result["bulk_energy_per_atom"])
            elemental[element] = min(energy, elemental.get(element, energy))
    out = dict(results)
    lacking = []
    for name, result in results.items():
        composition = result.get("bulk_composition") or {}
        if len(composition) != 2:
            continue
        out[name] = _finish(result, kwargs[name], elemental)
        if out[name]["chemical_potential"] is None:
            lacking.append(name)
    if lacking:
        logger.warning(
            "validation surface_energy: no elemental bulk of both elements "
            "(or no stable compound) for %s: non-stoichiometric terminations "
            "get no surface energy. Validate the elemental bulks with "
            "surface_energy too.",
            ", ".join(lacking),
            extra={
                "event": "surface_energy_no_elemental_reference",
                "data": {"structures": lacking},
            },
        )
    return out


def initial_surface_energies(
    bulks: list[Atoms], slabs: list[Atoms], kwargs: dict
) -> dict[str, dict]:
    """The DFT surface energies surface initialisation gives: for each of
    *bulks* (initialize/surfaces.py surface_bulks) the result of its labelled
    *slabs* (init_surface, linked by parent_dft_input_digest), combined, at
    the middle of a binary's chemical potential range. {name: result}."""
    by_parent: dict[str, list[Atoms]] = {}
    for slab in slabs:
        by_parent.setdefault(str(slab.info.get(PARENT_DIGEST_KEY)), []).append(slab)
    settings = {**kwargs, "chemical_potential": 0.5}
    results: dict[str, dict] = {}
    for bulk in bulks:
        own = by_parent.get(parent_key(bulk), [])
        if not own:
            continue
        name = (
            f"{bulk.get_chemical_formula()}_{bulk.info.get('config_type')}_"
            f"{bulk.info.get('global_db_id')}"
        )
        try:
            result = fit_reference([bulk, *own], settings)
        except ValueError:
            continue
        result["structure"] = name
        results[name] = result
    return combine(results, dict.fromkeys(results, settings))


# --- surface energies -------------------------------------------------------


def _slabs(bulk: Atoms, kwargs: dict, *, warn: bool = True) -> list[Atoms]:
    """The slabs whose gamma can be computed: all of them, or only the
    stoichiometric ones for three or more elements."""
    slabs = build_slabs(bulk, kwargs, warn=warn)
    if len(set(bulk.get_chemical_symbols())) >= 3:
        slabs = [s for s in slabs if s.info["stoichiometric"]]
    return slabs


def _identity(slab: Atoms) -> tuple[str, int]:
    return (str(slab.info["slab_key"]), len(slab))


def _slab_record(slab: Atoms, energy: float) -> dict:
    cell = slab.cell.array
    return {
        "slab_key": str(slab.info["slab_key"]),
        "miller_index": str(slab.info["miller_index"]),
        "termination": str(slab.info["termination"]),
        "surface_area": float(np.linalg.norm(np.cross(cell[0], cell[1]))),
        "counts": dict(Counter(slab.get_chemical_symbols())),
        "energy": energy,
        "symmetric": bool(slab.info.get("symmetric_slab", True)),
    }


def _base(bulk: Atoms, energy_per_atom: float, slabs: list[dict]) -> dict:
    conventional = conventional_structure(bulk)
    composition = {
        str(el): round(float(n))
        for el, n in conventional.composition.reduced_composition.items()
    }
    return {
        "bulk_formula": conventional.composition.reduced_formula,
        "bulk_composition": composition,
        "bulk_energy_per_atom": energy_per_atom,
        "lattice": conventional.lattice.matrix.tolist(),
        "slabs": slabs,
    }


def _ratio(counts: dict[str, int], composition: dict[str, int]) -> float | None:
    """Formula units in a slab of *counts*, or None if it isn't
    stoichiometric."""
    if set(counts) != set(composition):
        return None
    units = {counts[el] / composition[el] for el in composition}
    return units.pop() if len(units) == 1 else None


def _finish(result: dict, kwargs: dict, elemental: dict[str, float]) -> dict:
    """*result* (bulk and slab energies) with the surface energies, the
    chemical potential range (binaries, given *elemental*) and the Wulff
    shape. Always computed from the slab records, so it can be redone."""
    result = dict(result)
    composition: dict[str, int] = result["bulk_composition"]
    elements = sorted(composition)
    per_fu = result["bulk_energy_per_atom"] * sum(composition.values())
    potential = _chemical_potential(result, kwargs, elemental)
    lines: dict[str, list[float]] = {}
    gammas: dict[str, float] = {}
    for slab in result["slabs"]:
        line = _gamma_line(slab, composition, elements, per_fu, potential)
        if line is None:
            continue
        label = f"{slab['miller_index']}|{slab['termination']}"
        intercept, slope = line
        delta = potential["delta_mu_eV"] if potential else 0.0
        gamma = intercept + slope * delta
        if label not in gammas or gamma < gammas[label]:
            gammas[label] = gamma
            lines[label] = [intercept, slope]
    result["chemical_potential"] = potential
    result["surface_energy_J_m2"] = gammas
    result["surface_energy_lines_J_m2"] = lines if len(elements) == 2 else {}
    result["lowest_surface_energy_J_m2"] = min(gammas.values()) if gammas else None
    result.update(_wulff(result["lattice"], gammas))
    return result


def _chemical_potential(
    result: dict, kwargs: dict, elemental: dict[str, float]
) -> dict | None:
    """A binary's range of d_mu of its alphabetically last element B and
    the point chemical_potential picks; None for other compounds, without
    both elemental energies, or for a compound above its elements."""
    composition = result["bulk_composition"]
    if len(composition) != 2 or not all(el in elemental for el in composition):
        return None
    a, b = sorted(composition)
    x, y = composition[a], composition[b]
    per_fu = result["bulk_energy_per_atom"] * (x + y)
    formation = per_fu - x * elemental[a] - y * elemental[b]
    if formation >= 0:
        return None
    low = formation / y
    fraction = float(kwargs["chemical_potential"])
    return {
        "element": b,
        "elemental_energy_per_atom": {a: elemental[a], b: elemental[b]},
        "formation_energy_eV_per_formula_unit": formation,
        "delta_mu_range_eV": [low, 0.0],
        "delta_mu_eV": low + fraction * (0.0 - low),
        "fraction": fraction,
    }


def _gamma_line(
    slab: dict,
    composition: dict[str, int],
    elements: list[str],
    per_fu: float,
    potential: dict | None,
) -> tuple[float, float] | None:
    """gamma = intercept + slope * d_mu (J/m²) of one slab, or None when it
    can't be computed (non-stoichiometric: not a binary, or no chemical
    potential range)."""
    to_si = EV_PER_A2_TO_J_PER_M2 / (2 * slab["surface_area"])
    counts = {el: int(n) for el, n in slab["counts"].items()}
    units = _ratio(counts, composition)
    if units is not None:
        return (slab["energy"] - units * per_fu) * to_si, 0.0
    if potential is None or set(counts) - set(elements):
        return None
    a, b = elements
    x, y = composition[a], composition[b]
    n_a, n_b = counts.get(a, 0), counts.get(b, 0)
    excess_b = n_b - n_a * y / x
    e_b = potential["elemental_energy_per_atom"][b]
    intercept = slab["energy"] - n_a * per_fu / x - excess_b * e_b
    return intercept * to_si, -excess_b * to_si


def _wulff(lattice: list, gammas: dict[str, float]) -> dict:
    """The Wulff shape of the lowest gamma per Miller index: area fraction
    per index and the number of facet families on it. None when a gamma
    isn't positive or pymatgen can't build it."""
    empty: dict[str, Any] = {"wulff_area_fraction": None, "n_wulff_facets": None}
    lowest = _lowest_per_index(gammas)
    if not lowest or min(lowest.values()) <= 0:
        return empty
    try:
        shape = _wulff_shape(lattice, lowest)
    except Exception as exc:
        logger.warning("validation surface_energy: no Wulff shape: %s", exc)
        return empty
    fractions = {
        _miller_label(hkl): float(f) for hkl, f in shape.area_fraction_dict.items()
    }
    return {
        "wulff_area_fraction": fractions,
        "n_wulff_facets": sum(f > _MIN_AREA_FRACTION for f in fractions.values()),
    }


def _lowest_per_index(gammas: dict[str, float]) -> dict[str, float]:
    lowest: dict[str, float] = {}
    for label, gamma in gammas.items():
        miller = label.split("|")[0]
        lowest[miller] = min(gamma, lowest.get(miller, gamma))
    return lowest


def _wulff_shape(lattice: list, lowest: dict[str, float]) -> Any:
    from pymatgen.analysis.wulff import WulffShape
    from pymatgen.core import Lattice

    millers = [tuple(int(i) for i in m.split()) for m in lowest]
    return WulffShape(Lattice(lattice), millers, list(lowest.values()))


def _miller_label(hkl: tuple[int, ...]) -> str:
    return " ".join(str(int(i)) for i in hkl)


def _name(atoms: Atoms) -> str:
    return str(atoms.info.get("validation_name", atoms.get_chemical_formula()))


# --- plots ------------------------------------------------------------------


def plot(
    result: dict, out_dir: Path, references: list[dict] | None = None
) -> list[Path]:
    """The Wulff shape of the model and of each reference (*references*:
    the comparable records) side by side, every visible facet labelled with
    its Miller index; and gamma per termination (binaries with a chemical
    potential range: gamma against d_mu). Returns the files written."""
    import matplotlib.pyplot as plt

    from alomancy.analysis.colors import setup_alomancy_style

    setup_alomancy_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = result["structure"]
    shown = [("model", result)] + [
        (_source_label(r), r) for r in (references or []) if r.get("lattice")
    ]
    paths = []
    shapes = [(label, r) for label, r in shown if r.get("wulff_area_fraction")]
    if shapes:
        colours = _family_colours([r for _, r in shapes])
        fig = plt.figure(figsize=(4.5 * len(shapes), 4.8))
        for i, (label, r) in enumerate(shapes):
            ax = fig.add_subplot(1, len(shapes), i + 1, projection="3d")
            _draw_wulff(ax, r, colours)
            ax.set_title(
                f"{label}\n"
                + ", ".join(
                    f"({m.replace(' ', '')}) {100 * f:.0f} %"
                    for m, f in sorted(
                        r["wulff_area_fraction"].items(), key=lambda kv: -kv[1]
                    )
                    if f > _MIN_AREA_FRACTION
                ),
                fontsize=9,
            )
        fig.suptitle(f"{name}: Wulff shape")
        fig.tight_layout()
        paths.append(out_dir / f"surface_energy_wulff_{name}.png")
        fig.savefig(paths[-1], dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    if result.get("chemical_potential"):
        _draw_lines(ax, shown)
    else:
        _draw_bars(ax, shown)
    ax.set_title(f"{name}: surface energies")
    fig.tight_layout()
    paths.append(out_dir / f"surface_energy_{name}.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def _source_label(record: dict) -> str:
    level = record.get("level_of_theory") or {}
    method = level.get("method") if isinstance(level, dict) else None
    return f"{record.get('source', 'reference')}" + (f" ({method})" if method else "")


def _family_colours(results: list[dict]) -> dict[str, Any]:
    from alomancy.analysis.colors import PALETTE

    families = sorted({m for r in results for m in r["wulff_area_fraction"]})
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(families)}


def _hkl_text(hkl: tuple[int, ...]) -> str:
    return "$(" + "".join(rf"\bar{{{abs(i)}}}" if i < 0 else str(i) for i in hkl) + ")$"


def _draw_wulff(ax: Any, result: dict, colours: dict[str, Any]) -> None:
    """The Wulff shape seen from one side: the facets facing the viewer
    (the shape is convex, so they never hide one another), their outlines,
    and each one's Miller index; a legend of gamma per index."""
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import (  # type: ignore[import-untyped]
        Poly3DCollection,
    )

    lowest = _lowest_per_index(result["surface_energy_J_m2"])
    shape = _wulff_shape(result["lattice"], lowest)
    elev, azim = 20.0, 35.0
    view = np.array(
        [
            np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
            np.cos(np.radians(elev)) * np.sin(np.radians(azim)),
            np.sin(np.radians(elev)),
        ]
    )
    ax.computed_zorder = False
    labels = []
    for facet in shape.facets:
        triangles = np.array(facet.points)
        facing = float(np.asarray(facet.normal) @ view)
        if not len(triangles) or facing <= 0:
            continue
        family = _miller_label(facet.miller)
        ax.add_collection3d(
            Poly3DCollection(
                triangles,
                facecolor=colours.get(family, "lightgrey"),
                edgecolor="none",
                alpha=0.35 + 0.6 * facing,
                zorder=1,
            )
        )
        outline = np.array(shape.get_line_in_facet(facet))
        for start in range(0, len(outline) - 1, 2):
            ax.plot(*outline[start : start + 2].T, color="k", lw=0.6, zorder=2)
        if facing > 0.25:
            labels.append((triangles.reshape(-1, 3).mean(axis=0), tuple(facet.miller)))
    for centre, hkl in labels:
        ax.text(*centre, _hkl_text(hkl), fontsize=7, ha="center", va="center", zorder=3)
    span = float(np.abs(np.array(shape.wulff_pt_list)).max())
    for axis in ("x", "y", "z"):
        getattr(ax, f"set_{axis}lim")(-span, span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.legend(
        handles=[
            Patch(
                color=colours.get(m, "lightgrey"),
                label=f"{_hkl_text(tuple(int(i) for i in m.split()))} {gamma:.2f} J/m²",
            )
            for m, gamma in sorted(lowest.items(), key=lambda kv: kv[1])
        ],
        loc="lower center",
        fontsize=7,
        ncol=min(len(lowest), 3),
        frameon=False,
    )


def _draw_bars(ax: Any, shown: list[tuple[str, dict]]) -> None:
    labels = sorted({k for _, r in shown for k in r.get("surface_energy_J_m2") or {}})
    width = 0.8 / max(len(shown), 1)
    x = np.arange(len(labels))
    from alomancy.analysis.colors import PALETTE

    for i, (label, r) in enumerate(shown):
        gammas = r.get("surface_energy_J_m2") or {}
        ax.bar(
            x + (i - (len(shown) - 1) / 2) * width,
            [gammas.get(k, np.nan) for k in labels],
            width,
            label=label,
            color=PALETTE[i % len(PALETTE)],
        )
    ax.set_xticks(x, [k.replace("|", "\n") for k in labels], rotation=0, fontsize=8)
    ax.set_ylabel("Surface energy (J/m²)")
    ax.legend()


def _draw_lines(ax: Any, shown: list[tuple[str, dict]]) -> None:
    from alomancy.analysis.colors import PALETTE

    potential = shown[0][1]["chemical_potential"]
    low, high = potential["delta_mu_range_eV"]
    mu = np.linspace(low, high, 50)
    labels = sorted(shown[0][1].get("surface_energy_lines_J_m2") or {})
    styles = ["-", "--", ":", "-."]
    for j, (source, r) in enumerate(shown):
        lines = r.get("surface_energy_lines_J_m2") or {}
        for i, label in enumerate(labels):
            if label not in lines:
                continue
            intercept, slope = lines[label]
            ax.plot(
                mu,
                intercept + slope * mu,
                styles[j % len(styles)],
                color=PALETTE[i % len(PALETTE)],
                label=f"{label.replace('|', ' ')} ({source})",
            )
    ax.axvline(potential["delta_mu_eV"], color="grey", ls=":", lw=1)
    ax.set_xlabel(f"Δμ({potential['element']}) (eV)")
    ax.set_ylabel("Surface energy (J/m²)")
    ax.legend(fontsize=7)
