# Add surfaces to the training set

A model trained only on bulk structures, clusters and molecules has never seen a
surface. This page shows how to add slabs of your bulk structures to the initial
training set, read their DFT surface energies, and check the model's surface energies
and Wulff shape against them. Every setting is described in
[`surface_kwargs`](../reference/configuration/initialization.md#surface_kwargs).

## Turn on surfaces

Surfaces are off by default. With Materials Project as the bulk source, the slabs are
cut from the stable structures
[`mp_kwargs`](../reference/configuration/initialization.md#mp_kwargs) fetches: for
each element the one with the lowest DFT energy per atom, and every compound on the
convex hull.

```yaml
general:
  elements: ["Pt"]
  dataset_kwargs:
    target_config_types: ["init_MP", "init_amorphous"]

initialization:
  surface_kwargs:
    enabled: true
```

Initialisation then runs in stages, each one a DFT batch that starts when the one
before has finished:

1. The Materials Project bulks are relaxed, cell included.
2. Slabs are cut from the relaxed bulks: every symmetrically distinct Miller index up
   to `max_miller_index` (default 1), and every termination of each. Each slab is
   at least 10 Å thick, in the smallest cell in the surface plane, with 15 Å of
   vacuum. Its central third is frozen while the outer layers relax.

The slabs have the config type `init_surface`. They are periodic in the surface plane
only, and every DFT code applies a dipole correction along the surface normal. For Pt
at the default Miller index this gives three slabs: (111) with 6 atoms, (100) with 8
and (110) with 12.

## Cut slabs from your own bulk structures

To cut slabs from structures you bring, import them with
[`general.start_from`](start_from_existing_data.md) under a config type of their own,
and name it in `bulk_sources.config_types`:

```yaml
general:
  elements: ["Pt"]
  start_from:
    xyz: "data/pt_bulk.xyz"           # its structures carry config_type=my_bulk
initialization:
  surface_kwargs:
    enabled: true
    bulk_sources:
      materials_project: false
      config_types: ["my_bulk"]
```

Each of them is first relaxed again, cell included, as a copy with the config type
`init_surface_bulk`, so the slabs fit the relaxed lattice of your DFT settings.

## Make slabs test targets

Slabs go to the training set unless `init_surface` is in
[`general.dataset_kwargs.target_config_types`](../reference/configuration/general.md#dataset_kwargs).
Listing it makes the slabs targets: some go to the test set, and the
[stretched and rattled copies](../reference/configuration/initialization.md#stretch_compress_targets_kwargs)
are made of them in a third stage.

```yaml
general:
  elements: ["Pt"]
  dataset_kwargs:
    target_config_types: ["init_MP", "init_surface"]
initialization:
  surface_kwargs:
    enabled: true
```

## Control the number of slabs

The number of slabs grows quickly with the Miller index and with the size of a
compound's cell. Pt at `max_miller_index: 2` gives six slabs, the largest with 24 atoms, and a compound
gives a slab for every termination of each Miller index. Slabs with more than
`max_num_of_atoms` (default 750) atoms are left out, with a warning naming each one.
Your evaluator's own atom limit applies as well.

```yaml
general:
  elements: ["Pt"]
initialization:
  surface_kwargs:
    enabled: true
    max_miller_index: 2
    max_num_of_atoms: 200
```

## Read the DFT surface energies

After the last stage, `results/initialization/surface_energies.json` holds, for each
bulk, the surface energy of every termination in J/m², the Wulff shape built from the
lowest one of each Miller index, and the share of its area each Miller index takes.
With [`general.plots`](../reference/configuration/general.md#plots) on, the Wulff
shapes and the surface energies are drawn in `results/initialization/plots/`. The
file is written again at each start, from the database, without new DFT.

The surface energy of a slab whose composition differs from its bulk's, such as
Na-terminated NaCl(111), depends on the chemical potential. For a binary compound
the file gives it as a line over the whole range, and the plot draws it against Δμ.
For compounds of three or more elements only slabs with the bulk's composition get a
surface energy.

## Validate the model on surface energies

Add `surface_energy` to the
[external property validation](validate_external_properties.md) of the bulks, with
`recalculate: true` for a DFT reference:

```yaml
general:
  external_property_validation:
    enabled: true
    config_types:
      init_MP: [{surface_energy: {recalculate: true}}]
```

The model cuts the same slabs from its own relaxed bulk and relaxes them. The DFT
reference reuses the slabs surface initialisation labelled, so with the same slab
settings it costs no new DFT. Each loop's report shows the model's Wulff shape next to
the reference's, every facet labelled with its Miller index, and compares the surface
energies facet by facet. For a binary compound, list its elements' bulks too
(`init_MP` holds both), since they set its chemical potential range.

## Cut slabs from some of the bulks only

With Materials Project as the source, every stable bulk of `general.elements` gets
slabs. For molecules on a metal, `general.elements` holds the molecule's elements
too, and Materials Project has crystals of them (graphite, solid bromine, PdBr₂).
`formulas` keeps only the bulks you name; formulas compare reduced, so `NaCl` and
`Na4Cl4` are the same bulk.

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
initialization:
  mp_kwargs:
    enabled: true
  surface_kwargs:
    enabled: true
    formulas: ["Pd"]
```

## Put molecules on the surfaces with EZGA

[EZGA](../tutorials/explore_with_ezga.md) can explore molecules on the slabs: it starts
from the `init_surface` slabs, adds, removes and moves molecules with the loop's
best model, and the committee sends the most uncertain structures to DFT. The
complete config for bromobenzene on Pd is
`examples/configs/committee_mace_ezga_surface_adsorbates.yaml`, and
[Explore molecules on a metal surface with EZGA](../tutorials/molecules_on_surfaces.md)
walks through it, with the reason for each setting. To see the
structures it starts from without DFT or a model, run
`examples/surface_adsorbates/pd_bromobenzene.py`: it cuts Pd(100), (110) and (111),
widens them, puts one or two bromobenzenes on each, takes one off again, and makes
Pd vacancies and an adatom in the top layer of Pd(111), then writes the structures
and a picture of them.

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
initialization:
  mp_kwargs:
    enabled: true
  surface_kwargs:
    enabled: true
    formulas: ["Pd"]
  molecule_kwargs:
    enabled: true
    molecules: ["smiles-c1ccc(Br)cc1"]   # bromobenzene in vacuum
  molecule_cluster_kwargs:               # bromobenzene dimers and trimers
    enabled: true
    cluster_compositions:
      - molecules: {"smiles-c1ccc(Br)cc1": 1}
        num_of_molecules: 2
        density_range: [1.0, 1.5]
        num_of_structures: 5
      - molecules: {"smiles-c1ccc(Br)cc1": 1}
        num_of_molecules: 3
        density_range: [1.0, 1.5]
        num_of_structures: 5
structure_generation:
  generator: "ezga"
  num_of_structures_to_generate: 200
  structure_selection_kwargs:
    selectable_configs: ["init_surface"]
  ezga_kwargs:
    structure_selection_kwargs:
      num_of_seeds: 3
      min_cell_width: 11.0
    atom_mutation_elements: []
    extra_mutation_funcs:
      - type: alomancy.structure_generation.ezga.generate_structures.mutation_add_adsorbate
        molecule: "smiles-c1ccc(Br)cc1"
        orientation: "flat"
        surface_elements: ["Pd"]
        max_molecules: 2
      - type: alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove_molecule
        molecule: "smiles-c1ccc(Br)cc1"
        fragments: true
```

- **Molecules among themselves.** `molecule_cluster_kwargs` adds clusters of two and
  three bromobenzenes in vacuum to the initial training set, so the model sees how
  the molecules interact with each other, not only with the surface. Each cluster
  sits in a cube about 20 Å across (24 or 36 atoms); like the lone molecule, it runs
  at the Gamma point only.

- **The seeds are the slabs.** `selectable_configs: ["init_surface"]` lets only the
  slabs seed EZGA, plus the structures earlier loops picked, which by then carry
  molecules.
- **Widen the seeds.** The slabs are in their smallest cells, about 3 Å across,
  too small for a molecule. `min_cell_width` repeats each seed in the surface plane
  until it is at least that wide: 11 Å makes Pd(111) 5×5 (150 atoms).
- **Add whole molecules.** `mutation_add_adsorbate` puts one molecule at a random
  point of the surface, every atom at least `height` (default 2 Å) above the
  surface atoms beneath it. `orientation: "flat"` lays a planar molecule
  parallel to the surface; the default, `"random"`, turns it any way.
  `surface_elements: ["Pd"]` keeps every molecule on the Pd surface, never on top of
  another molecule. If the vacuum above the molecules would drop below
  `min_vacuum` (default 10 Å), the cell is made taller.
- **At most two molecules.** `max_molecules: 2` stops the add once a structure holds
  two bromobenzenes. It counts copies by composition (6 C, 5 H and 1 Br each), so a
  molecule that has come apart still counts. The molecule's elements must therefore
  appear nowhere else in the structure. For an adatom, or a molecule that shares
  elements with the surface, bound the size with `max_atoms` instead.
- **Remove whole molecules.** `bounded_mutation_remove_molecule` takes one off
  again. It finds molecules as connected groups of the molecule's elements, so it
  still finds them after relaxation. A molecule that dissociated is no longer one
  group: with a MACE-MP relaxation of two bromobenzenes on Pd(111), one C–Br bond
  broke (2.0 → 3.5 Å). `fragments: true` lets it remove such pieces (the C6H5 or the
  Br) as well as whole molecules.
- **Single atoms stay put.** `atom_mutation_elements: []` turns off the default
  single-atom add, remove and swap mutations, which would take C, H and Br atoms out
  of the molecules. The rattle and strain mutations still apply to every atom.

EZGA's candidates keep their seed's settings: periodic in the surface plane only,
and the dipole correction on, which a molecule on one side of a slab needs.

## Change the top layer of the slab, not its centre

The surface itself can change too: Pd adatoms, and vacancies in the top layer.
EZGA constraints choose which atoms a mutation may touch.
`alomancy.structure_generation.ezga.constraints.slab_layers` selects a region of the
slab by height: `top` (the top `n` layers, default 1, and any adatoms above them),
`bottom`, `outer` (both) or `centre` (the rest). It counts only the slab's
`elements` and only layers at least half full, so a molecule or an adatom on top
never becomes "the top layer". `invert: true` selects every other atom instead.

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
structure_generation:
  generator: "ezga"
  num_of_structures_to_generate: 200
  structure_selection_kwargs:
    selectable_configs: ["init_surface"]
  ezga_kwargs:
    structure_selection_kwargs:
      min_cell_width: 11.0
    atom_mutation_elements: []
    atom_mutation_constraints:          # the default rattle: all but the centre
      - type: alomancy.structure_generation.ezga.constraints.slab_layers
        region: centre
        elements: ["Pd"]
        invert: true
    simulator:
      calculator:
        constraints:                    # the model relaxation freezes the centre
          - type: alomancy.structure_generation.ezga.constraints.slab_layers
            region: centre
            elements: ["Pd"]
    extra_mutation_funcs:
      - type: alomancy.structure_generation.ezga.generate_structures.mutation_add_adsorbate
        molecule: "Pd"                  # an element symbol: one adatom
        surface_elements: ["Pd"]
      - type: alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove
        species: "Pd"
        constraints:                    # a vacancy in the top layer only
          - type: alomancy.structure_generation.ezga.constraints.slab_layers
            region: top
            elements: ["Pd"]
```

- **Adatoms.** `mutation_add_adsorbate` with an element symbol adds a single atom,
  2 Å above the top layer. With `surface_elements` it goes on the top full layer,
  never on another adatom or a molecule.
- **Vacancies.** `bounded_mutation_remove` with the `top` constraint removes only
  atoms of the top layer (or adatoms). Once more than half of the top layer is gone,
  the layer below counts as the top one, so `min_atoms` is worth setting for long
  searches.
- **The centre stays as it is.** `atom_mutation_constraints` puts its constraints on
  the default rattle (and on the default single-atom add, remove and swap, when
  `atom_mutation_elements` names elements). With `region: centre, invert: true`
  the rattle moves the molecules and the outer layers, never the centre.
  `simulator.calculator.constraints` freezes the centre while the model relaxes
  each structure. The default 2 % cell strain still deforms the whole slab, centre
  included; write `mutation_funcs` in full to leave it out.
- **Molecules can be limited the same way.** `bounded_mutation_remove_molecule`
  and `bounded_mutation_add` take `constraints` too. A molecule is removed only if
  every one of its atoms passes them.

The slab's frozen centre isn't kept in the database, so when DFT relaxes a
candidate every atom moves.

## Check the dipole correction on your cluster

The dipole correction is set per code: VASP `LDIPOL` with `IDIPOL = 3`, QE `tefield`
and `dipfield` along z, FHI-aims `use_dipole_correction`. Before a production run,
label one small slab with your code and check its output for the correction. With
FHI-aims, check that your version accepts the keyword as ALomancy writes it.
