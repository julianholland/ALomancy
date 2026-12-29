"""The workflow figure in docs/tutorials/molecules_on_surfaces.md.

The user's input (bulk element, molecule, target structures) at the top
feeds one structure of each initialisation block. Every structure comes
from ALomancy's own generators, run locally with no DFT and no model:

- the initial structures from the blocks that
  examples/configs/committee_mace_ezga_surface_adsorbates.yaml turns on (fcc
  Pd from ASE stands in for the Materials Project structure);
- the EZGA candidate from examples/surface_adsorbates/pd_bromobenzene.py
  (two top-layer vacancies, a Pd adatom and a bromobenzene on Pd(111));
- the high-uncertainty candidate is that structure changed by hand (a
  second bromobenzene, the adatom pressed into the top layer, the C-Br
  bond stretched, the top layer rattled), to show the kind of geometry
  the committee disagrees on.

The initial structures are each scaled to fill their box (bulk-like
cells drawn as conventional cubic cells); the EZGA candidate and the
high-SD structure share one scale so they compare. The boxes use
ALomancy's brand colours (analysis/palette.py).

    python docs/scripts/surface_adsorbates_workflow.py

writes docs/_static/surface_adsorbates/workflow.png.
"""

import os
import runpy
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read
from ase.visualize.plot import plot_atoms
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from alomancy.analysis.palette import ALOMANCY_PURPLE, DIAGONAL_COLOR, STAGE2_COLOR
from alomancy.initialize.crystals import create_crystal_atoms_list
from alomancy.initialize.molecules import (
    create_molecule_atoms_list,
    create_molecule_cluster_atoms_list,
)
from alomancy.initialize.rattle import create_rattle_atoms_list
from alomancy.initialize.singles_dimers_trimers import (
    create_dimer_atoms_list,
    create_single_atoms_list,
    create_trimer_atoms_list,
)
from alomancy.initialize.stretch_and_compress import (
    create_stretch_compress_atoms_list,
)
from alomancy.initialize.surfaces import build_slabs, resolve_surface_kwargs
from alomancy.utils.adsorbates import add_adsorbates
from alomancy.utils.molecules import build_molecule

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples" / "surface_adsorbates" / "pd_bromobenzene.py"
OUT = ROOT / "docs" / "_static" / "surface_adsorbates" / "workflow.png"
LOGO = ROOT / "docs" / "_static" / "alomancy_logo.png"
BROMOBENZENE = "smiles-c1ccc(Br)cc1"

# ALomancy's brand colours (analysis/palette.py).
INK = DIAGONAL_COLOR  # text and arrows
MUTED = "#6B7280"
EDGE = ALOMANCY_PURPLE
TINT = "#F3EEFB"  # light brand tint: the steps
DFT = "#E0F2F7"  # light tint of the cyan complement: DFT labelling
SELECT = "#FDF1E1"  # light tint of the amber: selection
FINAL = STAGE2_COLOR  # dark brand violet: the end of the run

# The canvas runs from y = 0 to TOP; the user input sits above y = 1.
TOP = 1.2
MIN_SPAN = 6.0  # Å: an isolated atom is not drawn as a disc filling the box


def at(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    """Canvas coordinates as a figure rectangle."""
    return (x, y / TOP, w, h / TOP)


def initial_structures() -> list[tuple[str, str, Atoms, str]]:
    """(label, config_type, structure, view rotation) for one structure of
    each initialisation block the example turns on."""
    pd = bulk("Pd", "fcc", a=3.89)
    pd.info["config_type"] = "init_MP"
    pd.info["dft_input_digest"] = "figure"
    # The conventional cubic cell, for the bulk-like thumbnails: the
    # primitive fcc cell draws as a skewed box with the atoms in a corner.
    cubic = bulk("Pd", "fcc", a=3.89, cubic=True)
    cubic.info.update(pd.info)
    [isolated] = create_single_atoms_list("Br")
    dimer = create_dimer_atoms_list("Pd", "Br", 10)[6]
    trimer = create_trimer_atoms_list("C", "H", "Br", 5)[3]
    [bcc] = create_crystal_atoms_list(["Pd"], ["bcc"])
    # The generated primitive cell, drawn as its conventional cubic cell.
    bcc = bulk("Pd", "bcc", a=2 * bcc.cell.lengths()[0] / np.sqrt(3), cubic=True)
    stretched = create_stretch_compress_atoms_list(cubic.repeat(2), 0.2, 5)[-1]
    rattled = create_rattle_atoms_list(cubic.repeat(2), None, 5, 803)[0]
    pd111 = next(
        s
        for s in build_slabs(pd, resolve_surface_kwargs({"enabled": True}))
        if s.info["miller_index"] == "1 1 1"
    )
    [molecule] = create_molecule_atoms_list(BROMOBENZENE, 10.0)
    cluster = create_molecule_cluster_atoms_list(
        {BROMOBENZENE: 1}, [1.0, 1.5], 2, 1, 1.5, 1000, seed=803
    )[0]
    return [
        ("Isolated atom", "IsolatedAtom", isolated, ""),
        ("Dimer", "dimer", dimer, "-20x,30y"),
        ("Trimer", "trimer", trimer, "-20x,30y"),
        ("Bulk (Materials\nProject)", "init_MP", cubic.repeat(2), "-10x,20y"),
        ("Other crystal\n(bcc Pd)", "init_crystal", bcc.repeat(2), "-10x,20y"),
        ("Stretched /\ncompressed", "stretch", stretched, "-10x,20y"),
        ("Rattled", "rattle", rattled, "-10x,20y"),
        ("Slab, Pd(111)", "init_surface", pd111.repeat((3, 3, 1)), "-75x,10y"),
        ("Molecule", "init_molecule", molecule, "-40x,20y"),
        ("Molecule cluster", "init_molecule_cluster", cluster, "-30x,30y"),
    ]


def ezga_candidate() -> Atoms:
    """Pd(111) with two top-layer vacancies, a Pd adatom and a
    bromobenzene, from the local demo script."""
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            runpy.run_path(str(DEMO), run_name="__main__")
            structures = read("pd_bromobenzene.xyz", ":")
        finally:
            os.chdir(here)
    return next(
        a
        for a in structures
        if a.info.get("adsorbates") == "2 vacancies, 1 adatom, 1 bromobenzene"
    )


def distorted(atoms: Atoms) -> Atoms:
    """*atoms* pushed far from anything in the training set: a second
    bromobenzene, tilted, the adatom pressed down into the top layer
    (1.0 Å above it), the first C-Br bond stretched to 2.8 Å, the top Pd
    layer rattled and the cell sheared by 4 %."""
    rng = np.random.default_rng(803)
    out = next(
        a
        for _ in range(20)
        if (
            a := add_adsorbates(
                atoms,
                build_molecule(BROMOBENZENE),
                1,
                rng,
                orientation="random",
                surface_elements=["Pd"],
            )
        )
        is not None
    )
    out.set_constraint()
    symbols = np.array(out.get_chemical_symbols())
    pd = np.flatnonzero(symbols == "Pd")
    z = out.positions[:, 2]
    surface = z[pd][np.argsort(z[pd])[-20]]
    top_layer = pd[(z[pd] > surface - 0.5) & (z[pd] < surface + 0.5)]
    out.positions[top_layer] += rng.normal(0.0, 0.2, (len(top_layer), 3))
    adatom = pd[np.argmax(z[pd])]
    out.positions[adatom, 2] = surface + 1.0
    br = int(np.flatnonzero(symbols == "Br")[0])
    carbons = np.flatnonzero(symbols == "C")[:6]
    c = carbons[np.argmin(out.get_distances(br, carbons, mic=True))]
    bond = out.positions[br] - out.positions[c]
    out.positions[br] = out.positions[c] + 2.8 * bond / np.linalg.norm(bond)
    cell = out.cell.array.copy()
    cell[1] += 0.04 * cell[0]
    out.set_cell(cell, scale_atoms=True)
    return out


def box(ax, x, y, w, h, text, colour, size=11, weight="normal", text_colour=INK):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=colour,
            edgecolor=EDGE,
            linewidth=1.3,
            transform=ax.transData,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=text_colour,
        weight=weight,
        transform=ax.transData,
    )


def arrow(ax, start, end, curve=0.0, colour=INK, width=1.4):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=width,
            color=colour,
            connectionstyle=f"arc3,rad={curve}",
            transform=ax.transData,
            shrinkA=2,
            shrinkB=2,
        )
    )


def thumbnail(fig, rect, atoms, rotation, title=None, cell=True, span=None):
    """*atoms* drawn in *rect*, scaled to fill it; with *span* (Å), every
    thumbnail drawn with it shows the same length per inch, so sizes
    compare."""
    ax = fig.add_axes(rect)
    plot_atoms(atoms, ax, rotation=rotation, radii=0.75, show_unit_cell=int(cell))
    ax.set_axis_off()
    width, height = rect[2] * fig.get_figwidth(), rect[3] * fig.get_figheight()
    # Everything drawn, atoms and cell lines (plot_atoms' own limits can
    # cut the cell off).
    (x0, y0), (x1, y1) = ax.dataLim.get_points()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if span is None:
        # Fill the box: the larger extent, relative to the box, sets the scale.
        span = max(x1 - x0, (y1 - y0) * width / height, MIN_SPAN) * 1.08
    half_x = span / 2
    half_y = half_x * height / width
    ax.set_xlim(cx - half_x, cx + half_x)
    ax.set_ylim(cy - half_y, cy + half_y)
    if title:
        ax.set_title(title, fontsize=9.5, color=INK, pad=3)
    return ax


def top_layers(atoms: Atoms, keep: float = 3.0) -> Atoms:
    """*atoms* without the Pd more than *keep* Å below the highest full
    layer: the part of the slab the mutations change, seen clearly."""
    symbols = np.array(atoms.get_chemical_symbols())
    z = atoms.positions[:, 2]
    pd = symbols == "Pd"
    surface = np.sort(z[pd])[-20]
    out: Atoms = atoms[~pd | (z > surface - keep)]
    out.set_constraint()
    return out


def main() -> None:
    fig = plt.figure(figsize=(16, 10 * TOP))
    canvas = fig.add_axes((0, 0, 1, 1))
    canvas.set_axis_off()
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, TOP)

    # What the user asks for.
    box(canvas, 0.38, 1.06, 0.24, 0.12, "", "white")
    canvas.text(
        0.5,
        1.152,
        "User input",
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        color=INK,
    )
    canvas.text(
        0.5,
        1.098,
        "bulk elements: Pd\nmolecules: bromobenzene\n"
        "target structures: adsorbates on a slab",
        ha="center",
        va="center",
        fontsize=10,
        family="monospace",
        color=INK,
        linespacing=1.4,
    )

    # One structure of each initialisation block, feeding the set.
    width = 0.096
    for i, (label, _config_type, atoms, rotation) in enumerate(initial_structures()):
        x = 0.01 + i * 0.0985
        thumbnail(
            fig,
            at(x, 0.80, width, 0.15),
            atoms,
            rotation,
            title=label,
            cell=atoms.pbc.all(),
        )
        arrow(canvas, (0.5, 1.06), (x + width / 2, 1.0), colour=MUTED, width=0.9)
        arrow(canvas, (x + width / 2, 0.795), (0.5, 0.715), colour=MUTED, width=0.9)
    box(
        canvas,
        0.38,
        0.645,
        0.24,
        0.07,
        "Initial training set\n(label with DFT)",
        DFT,
        weight="bold",
    )

    # The loop: train, check, explore, select, label, train again.
    box(canvas, 0.015, 0.405, 0.13, 0.11, "", TINT)
    canvas.text(
        0.08,
        0.477,
        "Train MLIP\ncommittee",
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        color=INK,
    )
    canvas.text(
        0.08,
        0.428,
        "with or without foundation\nmodel fine-tuning",
        ha="center",
        va="center",
        fontsize=8,
        color=MUTED,
    )
    arrow(canvas, (0.40, 0.645), (0.09, 0.515), curve=0.15)

    diamond = np.array([(0.235, 0.53), (0.295, 0.46), (0.235, 0.39), (0.175, 0.46)])
    canvas.add_patch(
        Polygon(
            diamond,
            closed=True,
            facecolor="white",
            edgecolor=EDGE,
            linewidth=1.3,
            transform=canvas.transData,
        )
    )
    canvas.text(
        0.235,
        0.46,
        "Converged?",
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        color=INK,
    )
    arrow(canvas, (0.145, 0.46), (0.175, 0.46))

    box(
        canvas,
        0.17,
        0.24,
        0.13,
        0.08,
        "Final model",
        FINAL,
        weight="bold",
        text_colour="white",
    )
    arrow(canvas, (0.235, 0.39), (0.235, 0.32))
    canvas.text(0.245, 0.345, "yes", fontsize=11, color=MUTED)

    box(
        canvas,
        0.33,
        0.365,
        0.18,
        0.19,
        "\n\nadd / remove bromobenzene\n"
        "add a Pd adatom\n"
        "remove top-layer Pd\n"
        "rattle (centre fixed)\n"
        "strain the cell",
        TINT,
        size=10.5,
    )
    canvas.text(
        0.42,
        0.515,
        "EZGA mutations",
        ha="center",
        fontsize=11,
        weight="bold",
        color=INK,
    )
    arrow(canvas, (0.295, 0.46), (0.33, 0.46))
    canvas.text(0.302, 0.472, "no", fontsize=11, color=MUTED)

    candidate = ezga_candidate()
    thumbnail(
        fig,
        at(0.52, 0.35, 0.18, 0.22),
        top_layers(candidate),
        "-78x,8y",
        title="EZGA candidate",
        cell=False,
        span=20.0,
    )
    arrow(canvas, (0.51, 0.46), (0.53, 0.46))

    box(
        canvas,
        0.73,
        0.42,
        0.15,
        0.08,
        "Keep high-SD\nstructures",
        SELECT,
        weight="bold",
    )
    arrow(canvas, (0.70, 0.46), (0.73, 0.46))

    thumbnail(
        fig,
        at(0.715, 0.06, 0.18, 0.22),
        top_layers(distorted(candidate)),
        "-78x,8y",
        title="High-SD structure",
        cell=False,
        span=20.0,
    )
    arrow(canvas, (0.805, 0.42), (0.805, 0.315))

    box(canvas, 0.40, 0.12, 0.15, 0.08, "Label with DFT", DFT, weight="bold")
    arrow(canvas, (0.72, 0.16), (0.55, 0.16))
    # Back to training: left along the bottom, then up into the train box.
    canvas.add_patch(
        FancyArrowPatch(
            (0.40, 0.16),
            (0.08, 0.405),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.4,
            color=INK,
            connectionstyle="angle,angleA=180,angleB=90,rad=12",
            transform=canvas.transData,
            shrinkA=2,
            shrinkB=2,
        )
    )

    logo = fig.add_axes(at(0.915, 0.02, 0.07, 0.112))
    logo.imshow(plt.imread(LOGO))
    logo.set_axis_off()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
