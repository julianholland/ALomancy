# Initialization settings

The `initialization` section builds the starting training and test sets on a cold
start. This page describes every block it takes; read it when you choose which
structures a new run starts from.

## How initialization works

On a cold start (no `general.start_from`), initialization builds the starting
training set before loop 0. Each block makes one kind of structure: Materials Project
crystals, dimers, trimers, amorphous cells, molecules, common crystal structures, and
stretched/compressed and rattled copies of the target structures.

- Each block is namespaced under its own `*_kwargs` key and has its own `enabled`
  flag, so you can turn it off without zeroing its count. `enabled` defaults to
  `true`, except for `rattle_target_structures` and the two molecule blocks.
- Everything initialization makes is labelled by DFT through the
  `high_accuracy_evaluation` section (its evaluator and `hpc`), then split into train
  and test by [`general.dataset_kwargs`](general.md#dataset_kwargs).
- On a restart, only the structures still missing from the database are made again.
- Initialization runs in stages. Copies built from another structure wait for that
  structure's DFT result: stretch/compress and rattle copies of the target structures
  are made in a second stage, from their relaxed geometries. Stage 1 writes to
  `results/initialization/`, stage 2 to `results/initialization_stage_2/`. A
  restart resumes in the stage it stopped in.
- An empty `initialization: {}` runs every default. The two molecule blocks are off
  unless you turn them on and name their molecules.

To start from your own data instead, see
[Start from existing data](../../how-to/start_from_existing_data.md).

## All settings

The block below shows every setting with example values; where one differs from the
default, its comment gives the default. Each block is described in its own section
below.

```yaml
initialization:
  max_time: "2H"                       # not used: generation runs locally
  hpc: "my_hpc"                        # not used: generation runs locally

  read_generated_file: null            # use your own extxyz file instead

  isolated_atom_kwargs:
    enabled: true
    break_symmetry: true               # default

  dimer_kwargs:
    enabled: true
    num_of_dimers_per_combo: 20        # default 10
    distance_range: [0.5, 2.0]

  trimer_kwargs:
    enabled: true
    num_of_trimers_per_combo: 10       # default 5

  amorphous_kwargs:
    enabled: true
    num_of_amorphous_structures: 100   # total
    num_of_atoms_per_amorphous: 20     # atoms per cell
    density_range: [1.75, 2.25]        # g/cm^3, [min, max]; default [1.0, 1.0]
    composition_list: null             # null: random mixes of general.elements

  mp_kwargs:
    enabled: true
    max_num_of_atoms: 50               # default 20
    mp_max_energy_above_hull: 0.1      # eV/atom; 0 keeps only stable phases

  molecule_kwargs:                     # off by default
    enabled: true
    molecules: ["CO", "CO2", "O2"]     # required when enabled
    vacuum: 10.0                       # Å around the molecule

  molecules_in_box_kwargs:             # off by default
    enabled: true
    box_compositions:                  # required when enabled
      - molecules: {"CO": 2, "CO2": 1}   # CO:CO2 2:1
        density_range: [0.8, 1.1]      # g/cm^3, [min, max]
        num_of_molecules: 24           # per box, split by the ratio
        num_of_structures: 4           # 4 boxes, random densities in 0.8-1.1
      - molecules: {"CO": 1}           # pure CO
        density_range: [0.5, 0.5]
        num_of_molecules: 16
        num_of_structures: 1
    min_distance: 1.5                  # Å between atoms of different molecules
    max_attempts_per_molecule: 1000    # placements tried before giving up

  stretch_compress_targets_kwargs:
    enabled: true
    num_of_stretch_compress_per_target: 5  # evenly spaced scalings
    max_lattice_deformation: 0.2           # +/-20 % on the lattice vectors

  rattle_target_structures:            # off by default
    enabled: false
    num_of_rattled_per_target: 5
    rattle_standard_deviation: 0.05    # Å; default 3% of the nearest-neighbour distance

  crystal_structures_kwargs:
    enabled: true
    elements: null                     # null: the metals in general.elements
    structures: [fcc, bcc, hcp, sc, diamond, a15, omega]
    lattice_constants: {}              # e.g. {Pt: {fcc: 3.97, hcp: {a: 2.80, c: 4.57}}}
    volume_per_atom: {}                # e.g. {Pt: 15.5} (Å^3/atom) for Pt's other structures

  surface_kwargs:                      # off by default
    enabled: false
    bulk_sources:
      materials_project: true          # needs mp_kwargs enabled
      config_types: []                 # database structures to cut slabs from
    formulas: null                     # e.g. ["Pd"]: only these bulks; null for all
    max_miller_index: 1
    min_slab_thickness: 10.0           # Å, atom to atom
    vacuum: 15.0                       # Å
    freeze_centre: true
    freeze_fraction: 0.333             # the central third of the slab
    max_num_of_atoms: 750              # larger slabs are left out; null for no cap
```

## `max_time` and `hpc`

Generation runs on the local machine (no remote job), so `initialization.max_time` and
`initialization.hpc` are accepted for symmetry with the other sections but not used
for anything. The DFT labels run on the `high_accuracy_evaluation` profile.

## `read_generated_file`

Skips generation and uses your own structures instead: an extxyz file, with its path
relative to `results/initialization/`. Default: `null`. If the file is missing or
empty, ALomancy falls back to generating the structures as configured.

## `isolated_atom_kwargs`

One isolated atom per element in `general.elements`, in a box at least 15 Å wide. Their
DFT energies are the per-element reference energies used by the trainer and for
formation energies in the plots and filters, so keep this block on.

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Make the isolated atoms. |
| `break_symmetry` | `true` | Compute each atom in its non-spherical ground state: a box with three different edges (15 × 16 × 17 Å), symmetry off, and Gaussian smearing of 0.01 eV. `false` uses a cubic box with symmetry on and the dataset's smearing, as before version 1.6. |

With symmetry on and the usual smearing, an atom with a partly filled shell (C, O, Si,
the transition metals) shares its electrons equally among its degenerate orbitals, so it
comes out spherical, at a higher energy than its ground state. QE and VASP were affected.
FHI-aims already computed a free atom with no box and no symmetry; with
`break_symmetry` it also gets the 0.01 eV smearing. ORCA needs no change.

Set `break_symmetry: false` in a run whose isolated atoms were computed before 1.6 and
that will add a new element, so all its reference energies are computed the same way.
Atoms already in the database are never re-computed.

## `dimer_kwargs`

Two-atom structures for every element pair, at evenly spaced separations. They teach
the model short-range repulsion.

| Key | Default | Meaning |
|---|---|---|
| `num_of_dimers_per_combo` | `10` | Dimers per element pair |
| `distance_range` | `[0.5, 2.0]` | Separations, as multiples of the sum of the two covalent radii (Pt-Pt: 1.36 to 5.44 Å) |

## `trimer_kwargs`

Three-atom structures for every element triple, on a grid of the two bond lengths
over the same range as the dimers.

| Key | Default | Meaning |
|---|---|---|
| `num_of_trimers_per_combo` | `5` | Trimers per element triple |
| `distance_range` | `[0.5, 2.0]` | Bond lengths, as multiples of the sum of the covalent radii |

Dimers and trimers are far from equilibrium, so they are usually listed in
[`general.train_filter.exempt_config_types`](general.md#exempt_config_types).

## `amorphous_kwargs`

Random amorphous cells: atoms placed at random at a given density, then pushed apart
with a Lennard-Jones relaxation so no two overlap. Placement, compositions and
densities are seeded by [`general.seed`](general.md#seed).

| Key | Default | Meaning |
|---|---|---|
| `num_of_amorphous_structures` | `100` | Cells in total |
| `num_of_atoms_per_amorphous` | `20` | Atoms per cell |
| `density_range` | `[1.0, 1.0]` | `[min, max]` in g/cm³; each cell's density is random within it |
| `composition_list` | `null` | Fixed compositions (below); `null` gives random mixes of `general.elements` |

`composition_list` is a list of cells, each a list of exactly
`num_of_atoms_per_amorphous` symbols, such as `[["Li", "Li", "S", ...], ...]`. The
list is repeated or sampled to reach the total.

`amorphous_kwargs.densities_list` is deprecated: use `density_range` (see
[Deprecations](../deprecations.md)).

### Densities for heavy elements

Densities are in g/cm³, so the same number is very sparse for heavy elements: Pt at
the default 1 g/cm³ fills 14× its atoms' van der Waals volume, and
[`high_accuracy_evaluation.max_vdw_volume_ratio`](high_accuracy_evaluation.md#max_vdw_volume_ratio)
(default 10) would drop every such cell before DFT.

- When the whole `density_range` is that sparse, the run stops when the workflow is
  built.
- When part of it is, ALomancy warns (`init_density_too_low`).
- It also warns about densities packing atoms tighter than any solid
  (`init_density_too_high`).

Each message names the g/cm³ window to use (Pt: about 15–21). Random amorphous mixes
are checked as an even mix of `general.elements`.

## `mp_kwargs`

Known crystals from the Materials Project that contain only `general.elements`. Needs
the `MP_API_KEY` environment variable to be set.

| Key | Default | Meaning |
|---|---|---|
| `max_num_of_atoms` | `20` | Skip larger structures |
| `mp_max_energy_above_hull` | `0.1` | eV/atom; `0` keeps only stable phases |

Materials Project structures include 1-atom primitive cells (elemental ground states
such as fcc Pt). Their DFT relaxation also relaxes the cell, since the Materials
Project lattice comes from a different level of theory. Each structure records its
`mp_id` and `mp_energy_above_hull`.

## `molecule_kwargs`

Single molecules in vacuum, with `config_type` `init_molecule`. Off by default.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turn the block on |
| `molecules` | none | Required when enabled; the molecules to make |
| `vacuum` | `10.0` | Å around the molecule |

The block makes one structure per molecule at its equilibrium geometry, in a cubic
cell of its largest extent plus `vacuum`.

A molecule is a SAGE formula (`"CO"`, `"H2O"`) or `"smiles-<SMILES>"`
(`"smiles-CCO"`). A formula SAGE has no preset for (CH4) is written as SMILES
(`"smiles-C"`). Every element must be in `general.elements`.

For bond-length scans, list `init_molecule` in
`general.dataset_kwargs.target_config_types`: the
[stretch/compress](#stretch_compress_targets_kwargs) and
[rattle](#rattle_target_structures) blocks then distort the molecules too.

## `molecules_in_box_kwargs`

Periodic boxes of molecules, such as liquids and mixtures, with `config_type`
`init_molecules_in_box`. Off by default.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turn the block on |
| `box_compositions` | none | Required when enabled; a list of compositions (below) |
| `min_distance` | `1.5` | Å between atoms of different molecules |
| `max_attempts_per_molecule` | `1000` | Placements tried before giving up |

Each `box_compositions` entry gives:

- `molecules`: the molecules and their ratio, such as `{"CO": 2, "CO2": 1}` for
  CO:CO2 2:1;
- `density_range`: `[min, max]` in g/cm³;
- `num_of_molecules`: molecules per box, split by the ratio;
- `num_of_structures`: how many boxes to make, each at a random density within
  `density_range` and sized so the density is exact.

The molecules are given random rotations and positions (seeded with `general.seed`)
and kept `min_distance` apart; they are relaxed by DFT, like the amorphous cells.

### Checks on molecules and boxes

- Molecule names, every `density_range` and the box settings are checked when the
  workflow is built, so a bad name fails at startup, not after DFT has started.
- A box too small for its largest molecule, or one that can't be packed in
  `max_attempts_per_molecule` tries, raises naming the composition and density: lower
  the density or `min_distance`, or raise `num_of_molecules`.
- On a restart, molecules and boxes are counted per chemical formula, so only the
  missing ones are made again.

### Example: molecules and a water-methanol mixture

This needs C, H and O in `general.elements`. Listing `init_molecule` in the target
config types stretches, compresses and rattles the molecules too (bond-length scans):

```yaml
general:
  elements: ["C", "H", "O"]
  dataset_kwargs:
    # Stretch/compress and rattle the molecules too (bond-length scans).
    target_config_types: ["init_MP", "init_amorphous", "init_molecule"]
    test_ratio: 0.1
initialization:
  molecule_kwargs:
    enabled: true
    molecules: ["CO", "smiles-O", "smiles-CCO"]   # SAGE formula or SMILES
  molecules_in_box_kwargs:
    enabled: true
    box_compositions:
      - molecules: {"smiles-O": 2, "smiles-CO": 1}   # water:methanol 2:1
        density_range: [0.8, 1.1]                    # g/cm^3
        num_of_molecules: 24
        num_of_structures: 4                         # random densities in range
```

## `stretch_compress_targets_kwargs`

Isotropic strains of every target structure generated here: those whose `config_type`
is in `general.dataset_kwargs.target_config_types`, such as `init_MP`,
`init_amorphous` or `init_molecule`. They cover the equation of state around each
one; on a molecule in vacuum they scale the bonds. They are made in the second stage,
from each target's DFT-relaxed geometry. A target whose DFT failed gets none. The
scaling of exactly 1 is skipped, since it would repeat the relaxed target, so an odd
count makes one frame fewer (the default 5 makes 4).

| Key | Default | Meaning |
|---|---|---|
| `num_of_stretch_compress_per_target` | `5` | Evenly spaced scalings per target (a scaling of 1 is skipped) |
| `max_lattice_deformation` | `0.2` | ±20 % on the lattice vectors |

## `rattle_target_structures`

Randomly displaced copies of the same target structures. Off by default. They add
off-equilibrium forces around each starting geometry.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turn the block on |
| `num_of_rattled_per_target` | `5` | Rattled copies per target |
| `rattle_standard_deviation` | 3% of the nearest-neighbour distance | Displacement, in Å |

A 1-atom cell (fcc metals) is rattled as a 2×2×2 supercell, since moving its only atom
would only translate it.

## `crystal_structures_kwargs`

Builds each chosen element in the common crystal structures, so the model sees an
element's competing phases and not only the ground state Materials Project returns.
It matters most when few bulk structures are available (see
[Train a single bulk metal from a cold start](../../tutorials/bulk_metal_cold_start.md)).
Every structure has `config_type: init_crystal`, with `crystal_structure` (such as
`bcc`) and `lattice_source` in its info.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Turn the block off with `false` |
| `elements` | `null` | The elements to build; `null` means the metals in `general.elements` |
| `structures` | all seven | Which crystal structures to build |
| `lattice_constants` | `{}` | Per element and structure, such as `{Pt: {fcc: 3.97, hcp: {a: 2.80, c: 4.57}}}` |
| `volume_per_atom` | `{}` | Å³ per atom, per element, such as `{Pt: 15.5}` |

### Defaults

With no settings the block is on and:

- Builds every **metal** in `general.elements`: alkali, alkaline-earth, transition,
  lanthanide, actinide and post-transition metals (Al, Ga, In, Sn, Tl, Pb, Bi, Po).
  Non-metals and metalloids (B, C, Si, Ge, As, Sb, Te, ...) are left out, and a run
  without metals builds nothing.
- Builds **all seven structures** for each element, at **ASE's reference lattice**
  (see [Lattice constants](#lattice-constants)).
- Labels them as **single points**: they are never relaxed, and never go through
  [`force_ceiling`](high_accuracy_evaluation.md#force_ceiling).
- **Keeps them in training**: `init_crystal` is always exempt from
  `general.train_filter`, added to (not replaced by) your `exempt_config_types`, since
  the unstable phases sit far above the ground state by design.
- Does **not** make them test targets. List `init_crystal` in
  `general.dataset_kwargs.target_config_types` to test on them; they are then also
  stretched, compressed and rattled like any target type.

The block is off by default, and can't be enabled, with an evaluator that has no
periodic boundary conditions (ORCA). Initialization only runs again while no AL loop
has finished, so enabling the block, or upgrading, doesn't change a run that is
already past it.

### Choosing the elements

`elements: null` (the default) means the metals in `general.elements`. Give a list to
choose them yourself; every one must be in `general.elements`, and non-metals are
allowed when listed explicitly (such as `["Si"]` to build silicon in these structures
too). `enabled: false` turns the block off.

### Choosing the crystal structures

`structures` lists which of these to build (default: all), each as a primitive cell:

| Name | Structure | Atoms |
|---|---|---:|
| `fcc` | face-centred cubic | 1 |
| `bcc` | body-centred cubic | 1 |
| `hcp` | hexagonal close-packed; c/a from the element's reference if its reference crystal is hcp (Ti: 1.588), else the ideal 1.633 | 2 |
| `sc` | simple cubic | 1 |
| `diamond` | diamond | 2 |
| `a15` | A15 (β-W) | 8 |
| `omega` | ω phase (hexagonal, c/a 0.62, as in Ti and Zr) | 3 |

### Lattice constants

For each element and structure, the first of these that is set wins:

1. `lattice_constants[element][structure]`: the lattice constant a in Å (the
   conventional cubic a for fcc, bcc, sc, diamond and A15). For `hcp` and `omega`,
   either a (c then follows from the c/a above) or `{a: ..., c: ...}`.
2. `volume_per_atom[element]`: Å³ per atom, applied to every structure of that element
   without its own lattice constant.
3. **ASE's reference crystal** (`ase.data.reference_states`): the element's own
   reference structure keeps its reference lattice constant, and every other
   structure is scaled to the same volume per atom. For Pt (reference fcc, 3.92 Å,
   15.06 Å³/atom): bcc a = 3.11 Å, hcp a = 2.77 Å, sc a = 2.47 Å.

The run's log lists every structure's lattice constant and its source (`reference`,
`equal_volume` or `user`) when the workflow is built.

- ASE's reference values are experimental, so a DFT functional's own lattice can
  differ by 1–3%; set `lattice_constants` or `volume_per_atom` to start from yours.
- Elements with no reference data in ASE (Pm, Fr, Ra, Pu, Am and heavier) need one of
  the two, or the run stops at start-up naming them.
- Magnetic metals (Fe, Co, Ni) need spin polarisation in the evaluator settings.

### Example: Ti and Cu

Ti and Cu in four structures, Cu's fcc at its own lattice constant, Ti's hcp at a
given a and c, and Ti's other structures at a set volume per atom:

```yaml
general:
  elements: ["Ti", "Cu", "O"]

initialization:
  amorphous_kwargs:
    density_range: [4.0, 7.0]
  crystal_structures_kwargs:
    elements: ["Ti", "Cu"]
    structures: [fcc, bcc, hcp, omega]
    lattice_constants:
      Cu: {fcc: 3.63}
      Ti: {hcp: {a: 2.93, c: 4.65}}
    volume_per_atom:
      Ti: 17.4
```

## `surface_kwargs`

Slabs cut from the run's DFT-relaxed bulk structures, with `config_type`
`init_surface`. Off by default. They take three stages:

1. The bulk structures are relaxed, cell included.
2. The slabs are cut from the relaxed bulks and relaxed with their centre frozen.
3. If `init_surface` is in `general.dataset_kwargs.target_config_types`, the
   stretch/compress and rattle blocks make copies of the relaxed slabs.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turn the block on |
| `bulk_sources.materials_project` | `true` | Cut from the Materials Project structures: for each element the one with the lowest DFT energy per atom, and every compound on the hull (energy above hull 0). Needs `mp_kwargs` enabled |
| `bulk_sources.config_types` | `[]` | Also cut from every database structure of these `config_type`s (for example imported through `general.start_from`). A relaxed copy, `init_surface_bulk`, is made first |
| `formulas` | `null` | Cut slabs only from the bulks with these formulas, for example `["Pd"]` when `general.elements` also holds a molecule's elements. Formulas compare reduced (`NaCl` and `Na4Cl4` are the same). `null` for every bulk |
| `max_miller_index` | `1` | Every symmetrically distinct Miller index up to this |
| `min_slab_thickness` | `10.0` | Å between the lowest and highest atom |
| `vacuum` | `15.0` | Å of vacuum above the slab |
| `freeze_centre` | `true` | Freeze the central atoms during the relaxation, so the slab's middle stays bulk-like |
| `freeze_fraction` | `0.333` | Share of the slab's thickness that is frozen (at least one layer) |
| `max_num_of_atoms` | `750` | Slabs with more atoms are left out, with a warning naming each one. `null` for no cap. The evaluator's own size limit still applies |

Every termination of each Miller index is made, in the smallest in-plane cell.
Where possible both surfaces of a slab are the same, and both terminations of a
polar surface are kept, for example Na- and Cl-terminated NaCl(111). Slabs are
periodic in x and y only (`pbc` true, true, false), with the surface normal along z.
The DFT input gets a dipole correction along z: VASP `LDIPOL`/`IDIPOL = 3`,
Quantum ESPRESSO `tefield` with `dipfield`, FHI-aims `use_dipole_correction`. VASP
and FHI-aims pad the vacuum to 10 Å on each side, as for any non-periodic direction.
Frozen atoms keep their full DFT forces in the training data; the freezing only
applies during the relaxation.

Each slab records `miller_index` (for example `"1 1 1"`), `termination` (its
formula), `surface_area` (Å²), `stoichiometric` and `symmetric_slab`. Surfaces need
an evaluator with periodic boundary conditions; with ORCA, enabling this block
raises.

## `amorphous_cluster_kwargs` and `molecule_cluster_kwargs`

Non-periodic counterparts of `amorphous_kwargs` and `molecules_in_box_kwargs`, for an
evaluator without periodic boundary conditions (ORCA). With such an evaluator, the
periodic blocks (`amorphous_kwargs`, `mp_kwargs`, `molecules_in_box_kwargs`) are off
by default and these two are on. With a periodic evaluator they are off by default
and can be turned on too: the clusters then run in their vacuum box at the Gamma
point, as isolated molecules do.

- `amorphous_cluster_kwargs`: amorphous clusters, set with
  `num_of_amorphous_clusters`, `num_of_atoms_per_cluster` and `density_range`;
- `molecule_cluster_kwargs`: clusters of molecules, built only when you give
  `cluster_compositions` (entries as in `box_compositions`).

Enabling `amorphous_kwargs`, `mp_kwargs` or `molecules_in_box_kwargs` yourself with
such an evaluator raises, naming the replacement. See
[Label structures with ORCA](../../how-to/label_with_orca.md) for an example.

## Target structures and the test set

[`general.dataset_kwargs.target_config_types`](general.md#dataset_kwargs) decides which
structures are stretched, compressed and rattled. Those stretched, compressed and
rattled copies can go to the test set too, so a single bulk structure (such as fcc Pt
from Materials Project) plus its copies gives a test set.

Before any initialization DFT, ALomancy counts the structures that can go to the test
set:

- With fewer than 2 the run stops, since one always stays in training and the test set
  would be empty.
- With fewer than 5 it warns (`few_target_structures`).

Both suggest what to add: rattled copies, more stretch/compress, more target types, or
`start_from` structures.
