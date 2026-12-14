"""Equation of state: E(V) of a relaxed structure under isotropic strain,
fitted for the equilibrium volume, energy, bulk modulus B0 and its pressure
derivative B'. Optionally refitted on random volume windows, to show how
much B0 and V0 depend on the strain range chosen.

The cell shape is kept (c/a of hcp is not re-optimised at each volume) and
atoms are scaled with the cell: the E(V) curve of the libAtoms testing
framework. Every quantity is per atom, so structures with different cells
compare directly.

A DFT reference is the same fit on frames labelled at the volumes of
``offset_grid`` (between the model's points).
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.eos import EquationOfState
from ase.units import GPa

from alomancy.external_property_validation.qoi import (
    FRAME_QOI_KEY,
    model_grid,
    offset_grid,
)

logger = logging.getLogger(__name__)

# EOS forms whose ASE parameters are [E0, B0, B', V0]: only these give B'.
_EOS_WITH_BP = ("murnaghan", "birch", "birchmurnaghan", "vinet", "pouriertarantola")
# A random window reaches at least this fraction of the way from V0 to each
# end of volume_range, so it always brackets the minimum with some width.
_MIN_WINDOW_REACH = 0.25
# Fewer labelled points than this can't fit a 4-parameter EOS reliably.
MIN_REFERENCE_POINTS = 5

_NAME = "eos"
_RATIO_KEY = "qoi_volume_ratio"

#: Result keys a reference is compared on (energies are not: a reference
#: from another code or setup has another energy zero).
COMPARED_KEYS = ("volume_per_atom", "bulk_modulus_GPa", "bulk_modulus_derivative")

_FAILED_FIT: dict[str, Any] = {
    "volume_per_atom": None,
    "energy_per_atom": None,
    "bulk_modulus_GPa": None,
    "bulk_modulus_derivative": None,
    "fit_rms_meV_per_atom": None,
    "minimum_in_range": False,
}


def run(
    atoms: Atoms,
    calc: Any,
    kwargs: dict,
    *,
    seed: int,
    relaxation: dict | None = None,  # noqa: ARG001 -- QoI signature
) -> dict:
    """E(V) of *atoms* (already relaxed with *calc*) and its fit.

    *kwargs*: the resolved test.eos block (volume_range as [min, max] of
    V/V0, n_steps, eos_type, n_random_windows, random_seed_steps; None
    means *seed*, i.e. general.seed). *relaxation* is unused: the cell
    shape is kept and atoms move with it.

    Returns a JSON-serialisable dict; volumes in Angstrom^3/atom, energies
    in eV/atom, moduli in GPa."""
    n_atoms = len(atoms)
    eos_type = kwargs["eos_type"]
    lo, hi = kwargs["volume_range"]

    volumes, energies = _energy_curve(
        atoms, calc, model_grid(lo, hi, kwargs["n_steps"])
    )
    fit = _fit(volumes, energies, eos_type)
    if not fit["minimum_in_range"]:
        logger.warning(
            "validation eos: no fitted minimum of %s inside the sampled "
            "volumes; the structure is not at the model's equilibrium, or "
            "volume_range is too narrow.",
            _name(atoms),
            extra={
                "event": "validation_eos_minimum_outside",
                "data": {"structure": _name(atoms)},
            },
        )

    result: dict[str, Any] = {
        "structure": _name(atoms),
        "n_atoms": n_atoms,
        "eos_type": eos_type,
        **fit,
        "curve": {
            "volume_per_atom": _floats(volumes),
            "energy_per_atom": _floats(energies),
        },
        "windows": [],
    }
    # Equilibrium cell: the relaxed one rescaled to the fitted volume.
    if fit["volume_per_atom"] is not None:
        scale = (fit["volume_per_atom"] * n_atoms / atoms.get_volume()) ** (1 / 3)
        lengths = atoms.cell.lengths() * scale
        result["cell_lengths"] = _floats(lengths)
        if _is_cubic(atoms):
            result["lattice_constant"] = float(lengths[0])

    n_windows = kwargs.get("n_random_windows") or 0
    if n_windows:
        window_seed = kwargs.get("random_seed_steps")
        rng = np.random.default_rng(seed if window_seed is None else window_seed)
        result["windows"] = _random_windows(
            atoms, calc, (lo, hi), kwargs["n_steps"], eos_type, n_windows, rng
        )
    return result


def reference_frames(
    atoms: Atoms,
    kwargs: dict,
    *,
    seed: int,  # noqa: ARG001 -- QoI signature; the grid is deterministic
) -> list[Atoms]:
    """Frames to label with DFT for the reference E(V): *atoms* scaled to
    each volume of offset_grid (never one the model is evaluated on).
    Single points: no relaxation."""
    lo, hi = kwargs["volume_range"]
    cell = atoms.get_cell()
    frames = []
    for ratio in offset_grid(lo, hi, kwargs["n_steps"]):
        frame = Atoms(
            symbols=atoms.get_chemical_symbols(),
            positions=atoms.get_positions(),
            cell=cell,
            pbc=atoms.get_pbc(),
        )
        frame.set_cell(cell * ratio ** (1 / 3), scale_atoms=True)
        frame.info[FRAME_QOI_KEY] = _NAME
        frame.info[_RATIO_KEY] = float(ratio)
        frame.info["needs_relaxation"] = False
        frames.append(frame)
    return frames


def existing_points(
    parent: Atoms, candidates: list[Atoms], kwargs: dict
) -> list[Atoms]:
    """The labelled frames already in the database that fit_reference can
    use for *parent*: the parent itself and the *candidates* (its
    stretch/compress frames, existing_data.py) whose volume ratio to the
    parent lies in volume_range. Every one is assumed labelled at the
    evaluator's level of theory (the caller filters)."""
    lo, hi = kwargs["volume_range"]
    v_parent = parent.get_volume()
    tolerance = 1e-6
    points = [parent] if "REF_energy" in parent.info else []
    points += [
        frame
        for frame in candidates
        if "REF_energy" in frame.info
        and lo - tolerance <= frame.get_volume() / v_parent <= hi + tolerance
    ]
    return points


def fit_reference(frames: list[Atoms], kwargs: dict) -> dict:
    """The reference fit from labelled reference_frames (REF_energy): the
    same fit as run's. Raises ValueError with too few labelled points (a
    frame the DFT filters dropped or that failed is simply missing)."""
    labelled = [f for f in frames if "REF_energy" in f.info]
    if len(labelled) < MIN_REFERENCE_POINTS:
        raise ValueError(
            f"eos reference: {len(labelled)} labelled volume(s), need at least "
            f"{MIN_REFERENCE_POINTS}"
        )
    labelled.sort(key=lambda f: f.get_volume())
    volumes = np.array([f.get_volume() / len(f) for f in labelled])
    energies = np.array([float(f.info["REF_energy"]) / len(f) for f in labelled])
    fit = _fit(volumes, energies, kwargs["eos_type"])
    if fit["volume_per_atom"] is None:
        raise ValueError("eos reference: the fit failed")
    return {
        "eos_type": kwargs["eos_type"],
        **fit,
        "curve": {
            "volume_per_atom": _floats(volumes),
            "energy_per_atom": _floats(energies),
        },
    }


def plot(result: dict, out_dir: Path) -> list[Path]:
    """E(V) with its fit and, when random windows were run, B0 and V0
    against the window width. Returns the files written."""
    import matplotlib.pyplot as plt

    from alomancy.analysis.colors import (
        ALOMANCY_PURPLE,
        PALETTE,
        setup_alomancy_style,
    )

    setup_alomancy_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = result["structure"]
    v = np.asarray(result["curve"]["volume_per_atom"])
    e = np.asarray(result["curve"]["energy_per_atom"])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(v, e, "o", color=ALOMANCY_PURPLE, label="model")
    if result["volume_per_atom"] is not None:
        eos = EquationOfState(v, e, eos=result["eos_type"])
        eos.fit()
        parameters = getattr(eos, "eos_parameters", None)
        if parameters is not None:
            dense = np.linspace(v.min(), v.max(), 200)
            ax.plot(
                dense,
                eos.func(dense, *parameters),
                color=PALETTE[1],
                label=f"{result['eos_type']} fit",
            )
        ax.axvline(result["volume_per_atom"], color="grey", ls=":", lw=1)
        ax.set_title(
            f"{name}: V0 = {result['volume_per_atom']:.3f} Å³/atom, "
            f"B0 = {result['bulk_modulus_GPa']:.1f} GPa"
        )
    else:
        ax.set_title(f"{name}: EOS fit failed")
    ax.set_xlabel("Volume (Å³/atom)")
    ax.set_ylabel("Energy (eV/atom)")
    ax.legend()
    fig.tight_layout()
    paths = [out_dir / f"eos_{name}.png"]
    fig.savefig(paths[0], dpi=150)
    plt.close(fig)

    windows = [w for w in result["windows"] if w["bulk_modulus_GPa"] is not None]
    if windows:
        width = [w["v_max"] - w["v_min"] for w in windows]
        fig, (ax_b, ax_v) = plt.subplots(1, 2, figsize=(10, 4))
        ax_b.plot(
            width, [w["bulk_modulus_GPa"] for w in windows], "o", color=ALOMANCY_PURPLE
        )
        ax_v.plot(width, [w["volume_per_atom"] for w in windows], "o", color=PALETTE[1])
        if result["bulk_modulus_GPa"] is not None:
            ax_b.axhline(result["bulk_modulus_GPa"], color="grey", ls=":", lw=1)
            ax_v.axhline(result["volume_per_atom"], color="grey", ls=":", lw=1)
        for axis, label in ((ax_b, "B0 (GPa)"), (ax_v, "V0 (Å³/atom)")):
            axis.set_xlabel("window width (V_max/V0 - V_min/V0)")
            axis.set_ylabel(label)
            axis.ticklabel_format(axis="y", useOffset=False)
        fig.suptitle(f"{name}: EOS fit on {len(windows)} random volume windows")
        fig.tight_layout()
        paths.append(out_dir / f"eos_windows_{name}.png")
        fig.savefig(paths[-1], dpi=150)
        plt.close(fig)
    return paths


# --------------------------------------------------------------------------


def _energy_curve(
    atoms: Atoms, calc: Any, ratios: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Volumes and energies per atom at V/V_ref = *ratios* (isotropic
    scaling, atoms moved with the cell). *atoms* is not modified."""
    strained = atoms.copy()
    strained.calc = calc
    cell = atoms.get_cell()
    n_atoms = len(atoms)
    volumes, energies = [], []
    for ratio in ratios:
        strained.set_cell(cell * ratio ** (1 / 3), scale_atoms=True)
        volumes.append(strained.get_volume() / n_atoms)
        energies.append(strained.get_potential_energy() / n_atoms)
    strained.calc = None
    return np.asarray(volumes), np.asarray(energies)


def _fit(volumes: np.ndarray, energies: np.ndarray, eos_type: str) -> dict:
    """Fit per-atom *volumes*/*energies*; the _FAILED_FIT values when the
    fit fails or gives no finite minimum."""
    try:
        eos = EquationOfState(volumes, energies, eos=eos_type)
        v0, e0, b0 = eos.fit()
    except (RuntimeError, ValueError) as exc:
        logger.warning("validation eos: %s fit failed: %s", eos_type, exc)
        return dict(_FAILED_FIT)
    if not np.all(np.isfinite([v0, e0, b0])):
        return dict(_FAILED_FIT)
    parameters = getattr(eos, "eos_parameters", None)
    return {
        "volume_per_atom": float(v0),
        "energy_per_atom": float(e0),
        "bulk_modulus_GPa": float(b0 / GPa),
        "bulk_modulus_derivative": (
            float(parameters[2])
            if parameters is not None and eos_type in _EOS_WITH_BP
            else None
        ),
        "fit_rms_meV_per_atom": (
            float(
                np.sqrt(np.mean((energies - eos.func(volumes, *parameters)) ** 2))
                * 1000
            )
            if parameters is not None  # sj has no parametric func
            else None
        ),
        "minimum_in_range": bool(volumes.min() <= v0 <= volumes.max()),
    }


def _random_windows(
    atoms: Atoms,
    calc: Any,
    volume_range: tuple[float, float],
    n_steps: int,
    eos_type: str,
    n_windows: int,
    rng: np.random.Generator,
) -> list[dict]:
    """The fit on *n_windows* random [V_min, V_max] (as V/V_ref) inside
    *volume_range*, each bracketing V_ref."""
    lo, hi = volume_range
    reach_lo = 1 - _MIN_WINDOW_REACH * (1 - lo)
    reach_hi = 1 + _MIN_WINDOW_REACH * (hi - 1)
    windows = []
    for _ in range(n_windows):
        v_min = float(rng.uniform(lo, reach_lo))
        v_max = float(rng.uniform(reach_hi, hi))
        volumes, energies = _energy_curve(
            atoms, calc, np.linspace(v_min, v_max, n_steps)
        )
        fit = _fit(volumes, energies, eos_type)
        windows.append(
            {
                "v_min": v_min,
                "v_max": v_max,
                "volume_per_atom": fit["volume_per_atom"],
                "bulk_modulus_GPa": fit["bulk_modulus_GPa"],
                "bulk_modulus_derivative": fit["bulk_modulus_derivative"],
            }
        )
    return windows


def _is_cubic(atoms: Atoms) -> bool:
    lengths, angles = atoms.cell.lengths(), atoms.cell.angles()
    return bool(np.allclose(lengths, lengths[0]) and np.allclose(angles, 90))


def _name(atoms: Atoms) -> str:
    return str(atoms.info.get("validation_name", atoms.get_chemical_formula()))


def _floats(values: np.ndarray) -> list[float]:
    return [float(x) for x in values]
