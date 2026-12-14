"""Elastic constants: the 6x6 stiffness tensor C of a relaxed structure from
the stress-strain relation, plus the moduli derived from it.

Each of the six Voigt strains (xx, yy, zz, yz, xz, xy) is applied at
n_points values in [-strain, +strain]; with relax_ions the atoms relax at
fixed cell at every strain (internal relaxation, needed when the cell has
more than one atom per lattice site, e.g. hcp or diamond). The slope of
each stress component against the strain is one column of C. Fitting a
line rather than dividing stress by strain keeps the residual stress of
the relaxed structure out of C.

Shear strains are engineering strains (Voigt gamma = 2 epsilon), so C44,
C55, C66 come out in the usual convention. Moduli in GPa; the derived bulk
modulus is directly comparable with the EOS one.

The individual Cij depend on how the cell is oriented; the moduli and the
eigenvalues of C in Mandel notation (``elastic_eigenvalues_GPa``) do not,
so those are what a reference computed in another orientation (Materials
Project's IEEE standard frame) is compared on.

A DFT reference is the same fit on frames labelled at the strains of
``offset_grid`` (between the model's points); with relax_ions they are
geometry optimisations at fixed cell.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.units import GPa

from alomancy.external_property_validation.qoi import (
    FRAME_QOI_KEY,
    model_grid,
    offset_grid,
)
from alomancy.external_property_validation.relaxation import optimizer_class

logger = logging.getLogger(__name__)

_NAME = "elastic_constants"
_VOIGT_KEY = "qoi_voigt"
_STRAIN_KEY = "qoi_strain"

_VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")
# Voigt index -> the tensor elements its strain sets.
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
# Voigt -> Mandel weights (shear rows/columns times sqrt 2): C in Mandel
# notation is a proper tensor, so its eigenvalues don't depend on the
# orientation of the cell.
_MANDEL = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
# Fewer strains per direction than this give no meaningful slope.
_MIN_REFERENCE_POINTS = 3

_REPORTED = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (3, 3), (4, 4), (5, 5))

#: Result keys a reference is compared on (a reference record holds those
#: it has: Materials Project's no Cij, which are orientation dependent).
COMPARED_KEYS = (
    *(f"C{i + 1}{j + 1}_GPa" for i, j in _REPORTED),
    "bulk_modulus_voigt_GPa",
    "bulk_modulus_reuss_GPa",
    "bulk_modulus_hill_GPa",
    "shear_modulus_voigt_GPa",
    "shear_modulus_reuss_GPa",
    "shear_modulus_hill_GPa",
    "youngs_modulus_GPa",
    "poisson_ratio",
    "elastic_eigenvalues_GPa",
)


def run(
    atoms: Atoms,
    calc: Any,
    kwargs: dict,
    *,
    seed: int,  # noqa: ARG001 -- QoI signature; the test is deterministic
    relaxation: dict,
) -> dict:
    """C and its moduli for *atoms* (already relaxed with *calc*).

    *kwargs*: the resolved test.elastic_constants block (strain: maximum
    strain, n_points, relax_ions). *relaxation*: the validation's
    relaxation block (fmax, steps, optimizer), used for the internal
    relaxation at each strain.

    Returns a JSON-serialisable dict, moduli in GPa."""
    strains = model_grid(-kwargs["strain"], kwargs["strain"], kwargs["n_points"])
    relax_ions = bool(kwargs["relax_ions"]) and len(atoms) > 1

    # stresses[j, k] = Voigt stress (GPa) under strain j at strains[k].
    stresses = np.array(
        [
            [_stress(atoms, calc, j, eps, relax_ions, relaxation) for eps in strains]
            for j in range(6)
        ]
    )
    result = {
        "structure": _name(atoms),
        "n_atoms": len(atoms),
        "relax_ions": relax_ions,
        **tensor_result([strains] * 6, list(stresses), atoms),
        "stress_strain": {"strain": strains.tolist(), "stress_GPa": stresses.tolist()},
    }
    if not result["mechanically_stable"]:
        logger.warning(
            "external property validation elastic_constants: %s is mechanically "
            "unstable (smallest eigenvalue of C %.1f GPa).",
            _name(atoms),
            result["min_eigenvalue_GPa"],
            extra={
                "event": "external_property_validation_elastic_unstable",
                "data": {"structure": _name(atoms)},
            },
        )
    return result


def tensor_result(
    strains: list[np.ndarray], stresses: list[np.ndarray], atoms: Atoms
) -> dict[str, Any]:
    """C, its moduli and checks from the stress (GPa, Voigt, one row per
    strain value) along each of the six Voigt strains: column j of C is
    the slope of every stress component against strain j."""
    raw = np.empty((6, 6))
    for j in range(6):
        raw[:, j] = np.polyfit(np.asarray(strains[j]), np.asarray(stresses[j]), 1)[0]
    asymmetry = float(np.max(np.abs(raw - raw.T)))
    c = (raw + raw.T) / 2

    eigenvalues = np.linalg.eigvalsh(c)
    mandel = np.linalg.eigvalsh(c * np.outer(_MANDEL, _MANDEL))
    result: dict[str, Any] = {
        **{f"C{i + 1}{j + 1}_GPa": float(c[i, j]) for i, j in _REPORTED},
        **_moduli(c),
        "elastic_eigenvalues_GPa": [float(x) for x in np.sort(mandel)],
        "mechanically_stable": bool(np.all(eigenvalues > 0)),
        "min_eigenvalue_GPa": float(eigenvalues.min()),
        "asymmetry_GPa": asymmetry,
        "elastic_tensor_GPa": c.tolist(),
    }
    if _is_cubic(atoms):
        result["zener_anisotropy"] = float(2 * c[3, 3] / (c[0, 0] - c[0, 1]))
    return result


def invariants_from_tensor(c: Any) -> dict[str, Any]:
    """The orientation-independent part of a 6x6 C (GPa, Voigt): the moduli
    and the Mandel eigenvalues. For a reference given in another frame than
    the validated cell (Materials Project's IEEE standard orientation)."""
    c = np.asarray(c, dtype=float)
    c = (c + c.T) / 2
    mandel = np.linalg.eigvalsh(c * np.outer(_MANDEL, _MANDEL))
    return {
        **_moduli(c),
        "elastic_eigenvalues_GPa": [float(x) for x in np.sort(mandel)],
    }


def reference_frames(
    atoms: Atoms,
    kwargs: dict,
    *,
    seed: int,  # noqa: ARG001 -- QoI signature; the grid is deterministic
) -> list[Atoms]:
    """Frames to label with DFT for the reference C: *atoms* under each
    Voigt strain at the values of offset_grid (never one the model is
    evaluated on). With relax_ions (and more than one atom) each is a
    geometry optimisation at fixed cell."""
    strains = offset_grid(-kwargs["strain"], kwargs["strain"], kwargs["n_points"])
    relax_ions = bool(kwargs["relax_ions"]) and len(atoms) > 1
    frames = []
    for j in range(6):
        for eps in strains:
            frame = Atoms(
                symbols=atoms.get_chemical_symbols(),
                positions=atoms.get_positions(),
                cell=atoms.get_cell(),
                pbc=atoms.get_pbc(),
            )
            frame.set_cell(
                atoms.get_cell() @ (np.eye(3) + _strain_matrix(j, eps)),
                scale_atoms=True,
            )
            frame.info[FRAME_QOI_KEY] = _NAME
            frame.info[_VOIGT_KEY] = j
            frame.info[_STRAIN_KEY] = float(eps)
            frame.info["needs_relaxation"] = relax_ions
            frames.append(frame)
    return frames


def fit_reference(frames: list[Atoms], kwargs: dict) -> dict:  # noqa: ARG001
    """The reference C from labelled reference_frames (REF_stresses, eV/A^3
    Voigt as ASE gives it): the same fit as run's. Raises ValueError when a
    strain direction has fewer than three labelled points."""
    strains: list[np.ndarray] = []
    stresses: list[np.ndarray] = []
    for j in range(6):
        points = sorted(
            (
                (float(f.info[_STRAIN_KEY]), np.asarray(f.info["REF_stresses"]) / GPa)
                for f in frames
                if f.info.get(_VOIGT_KEY) == j and "REF_stresses" in f.info
            ),
            key=lambda p: p[0],
        )
        if len(points) < _MIN_REFERENCE_POINTS:
            raise ValueError(
                f"elastic_constants reference: {len(points)} labelled point(s) "
                f"with stress for strain {_VOIGT[j]}, need at least "
                f"{_MIN_REFERENCE_POINTS}"
            )
        strains.append(np.array([p[0] for p in points]))
        stresses.append(np.array([p[1] for p in points]))
    return tensor_result(strains, stresses, frames[0])


def plot(result: dict, out_dir: Path) -> list[Path]:
    """C as an annotated heatmap, and the stress-strain lines its columns
    are fitted from. Returns the files written."""
    import matplotlib.pyplot as plt

    from alomancy.analysis.colors import PALETTE, setup_alomancy_style

    setup_alomancy_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = result["structure"]
    c = np.asarray(result["elastic_tensor_GPa"])

    fig, ax = plt.subplots(figsize=(6, 5))
    limit = np.max(np.abs(c))
    image = ax.imshow(c, cmap="RdBu_r", vmin=-limit, vmax=limit)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", fontsize=8)
    labels = [str(i + 1) for i in range(6)]
    ax.set_xticks(range(6), labels)
    ax.set_yticks(range(6), labels)
    fig.colorbar(image, ax=ax, label="C (GPa)")
    title = f"{name}: B_H = {result['bulk_modulus_hill_GPa']:.1f} GPa"
    if not result["mechanically_stable"]:
        title += " (unstable)"
    ax.set_title(title)
    fig.tight_layout()
    paths = [out_dir / f"elastic_tensor_{name}.png"]
    fig.savefig(paths[0], dpi=150)
    plt.close(fig)

    strains = np.asarray(result["stress_strain"]["strain"])
    stresses = np.asarray(result["stress_strain"]["stress_GPa"])
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    for j, ax in enumerate(axes.flat):
        for i in range(6):
            ax.plot(
                strains,
                stresses[j, :, i],
                "o-",
                ms=3,
                color=PALETTE[i % len(PALETTE)],
                label=rf"$\sigma_{{{_VOIGT[i]}}}$",
            )
        ax.set_title(f"strain {_VOIGT[j]}")
        ax.set_xlabel("strain")
        ax.set_ylabel("stress (GPa)")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{name}: stress-strain")
    fig.tight_layout()
    paths.append(out_dir / f"elastic_stress_strain_{name}.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------


def _strain_matrix(voigt: int, eps: float) -> np.ndarray:
    """The 3x3 strain tensor of Voigt component *voigt* at *eps*
    (engineering shear: gamma = eps, tensor elements eps/2)."""
    strain = np.zeros((3, 3))
    i, j = _VOIGT_PAIRS[voigt]
    if i == j:
        strain[i, i] = eps
    else:
        strain[i, j] = strain[j, i] = eps / 2
    return strain


def _stress(
    atoms: Atoms,
    calc: Any,
    voigt: int,
    eps: float,
    relax_ions: bool,
    relaxation: dict,
) -> np.ndarray:
    """Voigt stress (GPa) of *atoms* under strain *eps* along Voigt
    component *voigt*. *atoms* is not modified."""
    strained = atoms.copy()
    strained.set_constraint()  # a symmetry constraint would fight the strain
    strained.set_cell(
        atoms.get_cell() @ (np.eye(3) + _strain_matrix(voigt, eps)), scale_atoms=True
    )
    strained.calc = calc
    if relax_ions:
        optimizer_class(relaxation["optimizer"])(strained, logfile=None).run(
            fmax=relaxation["fmax"], steps=relaxation["steps"]
        )
    stress: np.ndarray = strained.get_stress(voigt=True) / GPa
    strained.calc = None
    return stress


def _moduli(c: np.ndarray) -> dict[str, float | None]:
    """Elastic moduli from the stiffness matrix C (GPa).

    Voigt assumes uniform strain and uses C (bulk, shear_v); Reuss assumes uniform stress
    and uses its inverse (bulk,shear_r). Hill averages the two estimates (bulk, shear_h). Young's modulus
    and Poisson's ratio are derived from the Hill moduli.

    For cubic crystals, the Voigt and Reuss bulk moduli coincide.
    """
    bulk_v = (c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[1, 2] + c[0, 2])) / 9
    shear_v = (
        c[0, 0]
        + c[1, 1]
        + c[2, 2]
        - (c[0, 1] + c[1, 2] + c[0, 2])
        + 3 * (c[3, 3] + c[4, 4] + c[5, 5])
    ) / 15
    moduli: dict[str, float | None] = {
        "bulk_modulus_voigt_GPa": float(bulk_v),
        "shear_modulus_voigt_GPa": float(shear_v),
        "bulk_modulus_reuss_GPa": None,
        "shear_modulus_reuss_GPa": None,
        "bulk_modulus_hill_GPa": None,
        "shear_modulus_hill_GPa": None,
        "youngs_modulus_GPa": None,
        "poisson_ratio": None,
    }
    try:
        s = np.linalg.inv(c)  # compliance matrix
    except np.linalg.LinAlgError:
        return moduli
    bulk_r = 1 / (s[0, 0] + s[1, 1] + s[2, 2] + 2 * (s[0, 1] + s[1, 2] + s[0, 2]))
    shear_r = 15 / (
        4 * (s[0, 0] + s[1, 1] + s[2, 2])
        - 4 * (s[0, 1] + s[1, 2] + s[0, 2])
        + 3 * (s[3, 3] + s[4, 4] + s[5, 5])
    )
    bulk_h, shear_h = (bulk_v + bulk_r) / 2, (shear_v + shear_r) / 2
    moduli.update(
        bulk_modulus_reuss_GPa=float(bulk_r),
        shear_modulus_reuss_GPa=float(shear_r),
        bulk_modulus_hill_GPa=float(bulk_h),
        shear_modulus_hill_GPa=float(shear_h),
        youngs_modulus_GPa=float(9 * bulk_h * shear_h / (3 * bulk_h + shear_h)),
        poisson_ratio=float((3 * bulk_h - 2 * shear_h) / (2 * (3 * bulk_h + shear_h))),
    )
    return moduli


def _is_cubic(atoms: Atoms) -> bool:
    lengths, angles = atoms.cell.lengths(), atoms.cell.angles()
    return bool(np.allclose(lengths, lengths[0]) and np.allclose(angles, 90))


def _name(atoms: Atoms) -> str:
    return str(atoms.info.get("validation_name", atoms.get_chemical_formula()))
