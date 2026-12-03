"""Elastic constants: the 6x6 stiffness tensor C of a relaxed structure from
the stress-strain relation, plus the moduli derived from it.

Each of the six Voigt strains (xx, yy, zz, yz, xz, xy) is applied at
n_points values in [-strain, +strain]; with relax_ions the atoms relax at
fixed cell at every strain (internal relaxation, needed when the cell has
more than one atom per lattice site, e.g. hcp). The slope of each stress
component against the strain is one column of C. Fitting a line rather
than dividing stress by strain keeps the residual stress of the relaxed
structure out of C.

Shear strains are engineering strains (Voigt gamma = 2 epsilon), so C44,
C55, C66 come out in the usual convention. Moduli in GPa; the derived bulk
modulus is directly comparable with the EOS one.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import FIRE
from ase.units import GPa

logger = logging.getLogger(__name__)

_VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")
# Voigt index -> the tensor elements its strain sets.
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

# relaxation criteria
_ION_FMAX = 1e-3
_ION_STEPS = 200


_REPORTED = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (3, 3), (4, 4), (5, 5))


def run(atoms: Atoms, calc: Any, kwargs: dict, *, seed: int) -> dict:  # noqa: ARG001
    """C and its moduli for *atoms* (already relaxed with *calc*).

    *kwargs*: the resolved validation.test.elastic_constants block (strain:
    maximum strain, n_points, relax_ions). *seed* is unused: the test is
    deterministic.

    Returns a JSON-serialisable dict, moduli in GPa."""
    strains = np.linspace(-kwargs["strain"], kwargs["strain"], kwargs["n_points"])
    relax_ions = bool(kwargs["relax_ions"]) and len(atoms) > 1

    # stresses[j, k] = Voigt stress (GPa) under strain j at strains[k].
    stresses = np.array(
        [
            [_stress(atoms, calc, j, eps, relax_ions) for eps in strains]
            for j in range(6)
        ]
    )
    raw = np.empty((6, 6))
    for j in range(6):
        # One column per applied strain: the slope of every stress component.
        raw[:, j] = np.polyfit(strains, stresses[j], 1)[0]
    asymmetry = float(np.max(np.abs(raw - raw.T)))
    c = (raw + raw.T) / 2  

    eigenvalues = np.linalg.eigvalsh(c)
    stable = bool(np.all(eigenvalues > 0))
    if not stable:
        logger.warning(
            "validation elastic_constants: %s is mechanically unstable "
            "(smallest eigenvalue of C %.1f GPa).",
            _name(atoms),
            eigenvalues.min(),
            extra={
                "event": "validation_elastic_unstable",
                "data": {"structure": _name(atoms)},
            },
        )

    result: dict[str, Any] = {
        "structure": _name(atoms),
        "n_atoms": len(atoms),
        "relax_ions": relax_ions,
        **{f"C{i + 1}{j + 1}_GPa": float(c[i, j]) for i, j in _REPORTED},
        **_moduli(c),
        "mechanically_stable": stable,
        "min_eigenvalue_GPa": float(eigenvalues.min()),
        "asymmetry_GPa": asymmetry,
        "elastic_tensor_GPa": c.tolist(),
        "stress_strain": {"strain": strains.tolist(), "stress_GPa": stresses.tolist()},
    }
    if _is_cubic(atoms):
        result["zener_anisotropy"] = float(2 * c[3, 3] / (c[0, 0] - c[0, 1]))
    return result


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


def _stress(
    atoms: Atoms, calc: Any, voigt: int, eps: float, relax_ions: bool
) -> np.ndarray:
    """Voigt stress (GPa) of *atoms* under strain *eps* along Voigt
    component *voigt*. *atoms* is not modified."""
    strain = np.zeros((3, 3))
    i, j = _VOIGT_PAIRS[voigt]
    if i == j:
        strain[i, i] = eps
    else:  # engineering shear: gamma = eps, tensor elements eps/2
        strain[i, j] = strain[j, i] = eps / 2

    strained = atoms.copy()
    strained.set_constraint()  # a symmetry constraint would fight the strain
    strained.set_cell(atoms.get_cell() @ (np.eye(3) + strain), scale_atoms=True)
    strained.calc = calc
    if relax_ions:
        FIRE(strained, logfile=None).run(fmax=_ION_FMAX, steps=_ION_STEPS)
    stress = strained.get_stress(voigt=True) / GPa
    strained.calc = None
    return stress


def _moduli(c: np.ndarray) -> dict[str, float | None]:
    """Compute elastic moduli from the stiffness matrix C (GPa).

    Voigt assumes uniform strain and uses C (bulk, shear_v); Reuss assumes uniform stress
    and uses its inverse (bulk,shear_r). Hill averages the two estimates (bulk, shear_h). Young's modulus
    and Poisson's ratio are derived from the Hill moduli.

    For cubic crystals, the Voigt and Reuss bulk moduli coincide.
    """
    bulk_v = (c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[1, 2] + c[0, 2])) / 9      #voigt volume module
    shear_v = (
        c[0, 0]
        + c[1, 1]
        + c[2, 2]
        - (c[0, 1] + c[1, 2] + c[0, 2])
        + 3 * (c[3, 3] + c[4, 4] + c[5, 5])
    ) / 15      #modulo di taglio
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
        s = np.linalg.inv(c)            #matrice di cedevolezza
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
