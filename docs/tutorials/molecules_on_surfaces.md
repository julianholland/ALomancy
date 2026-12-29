# Explore molecules on a metal surface with EZGA

This tutorial walks through a complete run for bromobenzene on palladium surfaces:
Quantum ESPRESSO labels, a 3-model MACE committee, and EZGA, a genetic algorithm, as
the generator. Each loop, EZGA starts from Pd slabs. It adds, removes and moves
bromobenzenes, adds Pd adatoms and makes vacancies in the top layer, while the
middle of the slab stays bulk-like.

The complete config is
`examples/configs/committee_mace_ezga_surface_adsorbates.yaml`. This page goes
through it a section at a time and explains why each setting, and each constraint,
is there. Read [Explore structures with EZGA](explore_with_ezga.md) first if you
haven't used EZGA.

## How the run fits together

![A workflow: the user input (bulk element Pd, molecule bromobenzene, target structures adsorbates on a slab) gives ten initial structures (an isolated Br atom, a Pd–Br dimer, a C–H–Br trimer, fcc Pd bulk, bcc Pd, a stretched and a rattled Pd cell, a Pd(111) slab, a bromobenzene molecule and a bromobenzene pair), which feed the initial training set. A loop follows: train an MLIP committee, with or without foundation-model fine-tuning, and check whether it has converged; if it has, it is the final model; if not, run EZGA's mutations, which give a Pd(111) slab with vacancies, an adatom and a bromobenzene, keep the high-SD structures, such as a distorted copy with a second bromobenzene and the adatom pressed into the surface, label them with DFT, and train again.](../_static/surface_adsorbates/workflow.png)

The run has two parts:

1. **The initial training set.** Each initialisation block makes one kind of
   structure, shown above with one example each. DFT labels them in stages: the bulk
   is relaxed first, then the slabs are cut from it, then the copies are made.
2. **The loop.** The committee is trained and checked for convergence. Until it has
   converged, EZGA builds candidates from the slabs with the best model. The committee's disagreement (SD) picks the structures DFT
   labels next, and they join the training set.

The high-SD structure in the figure is the EZGA candidate changed by hand: a second
bromobenzene, the adatom pressed into the top layer and the C–Br bond stretched. It
is an example of the strained geometries that early, rough models produce and the
committee disagrees on. ALomancy doesn't stop on its own when the model converges: the run ends
after `general.num_of_al_loops` loops. Read the test errors and committee SD across
loops in the [report](../reference/reports.md), and stop the run, or add loops, when
they level off.

## What the run builds

![Four Pd slabs seen from above and from the side: Pd(111) with one flat bromobenzene, Pd(110) with two in random orientations, Pd(100) after one of two bromobenzenes was removed, and Pd(111) with two top-layer vacancies, a Pd adatom and a bromobenzene](../_static/surface_adsorbates/pd_bromobenzene.png)

The picture shows the kinds of structure EZGA makes, built without DFT or a model by
`examples/surface_adsorbates/pd_bromobenzene.py`. Run it to see the structures on
your own machine:

```console
$ cd examples/surface_adsorbates
$ python pd_bromobenzene.py
Pd(111): 6 atoms in the smallest cell, 150 at least 11 Å across
Pd(110): 12 atoms in the smallest cell, 144 at least 11 Å across
Pd(100): 8 atoms in the smallest cell, 192 at least 11 Å across
Pd(111) with a changed top layer: 100 central Pd atoms, as before (100)
Wrote 11 structures to pd_bromobenzene.xyz and pd_bromobenzene.png
```

Open the structures with `ase gui pd_bromobenzene.xyz`.

## Before you start

- **The EZGA setup.** You need a GPU HPC profile for training and EZGA, a CPU HPC
  profile for DFT, and the same ALomancy version on the HPC as on your machine (see
  [Before you start](explore_with_ezga.md#before-you-start) in the EZGA tutorial).
- **Materials Project.** The Pd bulk comes from Materials Project, so set
  `MP_API_KEY`.
- **The dipole correction.** Every slab is labelled with a dipole correction along
  z. Check once that your QE build applies it (see
  [Check the dipole correction on your cluster](../how-to/add_surfaces.md#check-the-dipole-correction-on-your-cluster)).

## Build the initial training set

The model has to know three things before EZGA starts: the Pd bulk and its surfaces,
the bromobenzene molecule, and how bromobenzenes interact with each other.

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
  dataset_kwargs:
    target_config_types: ["init_MP", "init_surface"]
initialization:
  amorphous_kwargs:
    enabled: false
  mp_kwargs:
    enabled: true
  surface_kwargs:
    enabled: true
    formulas: ["Pd"]
  rattle_target_structures:
    enabled: true
  molecule_kwargs:
    enabled: true
    molecules: ["smiles-c1ccc(Br)cc1"]
  molecule_cluster_kwargs:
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
```

- **No amorphous cells.**
  [`amorphous_kwargs`](../reference/configuration/initialization.md#amorphous_kwargs)
  is off, since random Pd–C–H–Br mixtures look like nothing the run explores.
- **Slabs from Pd only.** With `general.elements` holding C, H and Br, Materials
  Project also returns graphite, H₂, Br₂ and PdBr₂ crystals.
  [`surface_kwargs.formulas`](../reference/configuration/initialization.md#surface_kwargs)
  cuts slabs from Pd alone. The slabs are Pd(100), (110) and (111), relaxed with
  their central third frozen (`freeze_centre`, on by default) so the middle of each
  slab stays bulk-like.
- **Slabs as test targets.** Listing `init_surface` in
  [`target_config_types`](../reference/configuration/general.md#dataset_kwargs)
  stretches and compresses the relaxed slabs as well as the bulks, and lets them go
  to the test set (see [Make slabs test targets](../how-to/add_surfaces.md#make-slabs-test-targets)).
- **Rattled copies.**
  [`rattle_target_structures`](../reference/configuration/initialization.md#rattle_target_structures)
  is off by default. Here it adds 5 rattled copies of each relaxed bulk and slab, so
  the model sees forces away from the minimum before EZGA starts.
- **The molecule alone.**
  [`molecule_kwargs`](../reference/configuration/initialization.md#molecule_kwargs)
  adds one bromobenzene in vacuum, so its own bonds are learnt before it meets
  the surface.
- **Molecules together.**
  [`molecule_cluster_kwargs`](../reference/configuration/initialization.md#amorphous_cluster_kwargs-and-molecule_cluster_kwargs)
  adds dimers and trimers in vacuum. With two molecules per slab, the model needs
  their contacts with each other as well as with Pd. Each cluster sits in a cube about
  20 Å across, labelled at the Gamma point like the lone molecule.

## Choose the seeds

EZGA's seeds are the structures each loop starts from.

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
structure_generation:
  generator: "ezga"
  structure_selection_kwargs:
    selectable_configs: ["init_surface"]
  ezga_kwargs:
    structure_selection_kwargs:
      num_of_seeds: 3
      min_cell_width: 11.0
    atom_mutation_elements: []
```

- **Slabs only.** `selectable_configs: ["init_surface"]` lets the slabs seed EZGA,
  plus the structures earlier loops picked, which by then carry molecules (see
  [`structure_selection_kwargs`](../reference/configuration/structure_generation.md#structure_selection_kwargs)).
- **One seed per facet.** There are three facets, so `num_of_seeds: 3`.
- **Room for two molecules.** The slabs are cut in their smallest cell, under 4 Å
  across, while a bromobenzene is about 6.5 Å long. `min_cell_width: 11.0` repeats
  each seed until it is at least 11 Å across, enough for a molecule and its periodic
  image to sit apart: Pd(111) becomes 5×5 (150 atoms).

## Decide which atoms each mutation may touch

A mutation changes a structure: it adds, removes or moves atoms. Without limits,
EZGA's default mutations act on any atom, which a slab with molecules on it can't
take. Each limit below exists for one reason.

| Setting | Limits | Why |
|---|---|---|
| `atom_mutation_elements: []` | No default single-atom add, remove or swap | Single C, H or Br atoms taken out of a molecule leave radicals |
| `atom_mutation_constraints` | The default rattle skips the central Pd layers | The centre stays bulk-like, as in the initial slabs |
| `simulator.calculator.constraints` | The model relaxation freezes the central Pd layers | The same, during EZGA's relaxation |
| `surface_elements: ["Pd"]` | Molecules and adatoms land on the top Pd layer | No molecule on top of another molecule |
| `max_molecules: 2` | At most two bromobenzenes per structure | A coverage the DFT budget can afford |
| `fragments: true` | Removal also takes pieces of a broken molecule | Molecules dissociate on Pd |
| `region: top` on the Pd removal | Vacancies only in the top layer | The bottom surface and the centre stay intact |

### Keep the single-atom mutations off the molecules

`atom_mutation_elements: []` turns off EZGA's default add, remove and swap of single
atoms. With molecules in the config they would pull C, H or Br atoms out of a
bromobenzene. The Pd changes come from the two explicit mutations below instead (see
[Set the mutations](explore_with_ezga.md#set-the-mutations)).

### Keep the centre of the slab bulk-like

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
structure_generation:
  generator: "ezga"
  ezga_kwargs:
    atom_mutation_elements: []
    atom_mutation_constraints:
      - type: alomancy.structure_generation.ezga.constraints.slab_layers
        region: centre
        elements: ["Pd"]
        invert: true
    simulator:
      calculator:
        constraints:
          - type: alomancy.structure_generation.ezga.constraints.slab_layers
            region: centre
            elements: ["Pd"]
```

The initial slabs were relaxed with their centre frozen, so that the middle of the
slab behaves like the bulk. EZGA keeps to the same rule in both places where atoms
could move:

- **The rattle.** `atom_mutation_constraints` applies to the default rattle. With
  `region: centre, invert: true` it selects every atom except the central Pd, so the
  outer layers and the molecules still move.
- **The relaxation.** `simulator.calculator.constraints` freezes the central Pd while
  the model relaxes each structure (see [The calculator](explore_with_ezga.md#the-calculator)).

`slab_layers` measures the layers of `elements: ["Pd"]` only, and counts only layers
at least half full. A molecule or an adatom on top therefore never becomes "the top
layer", and the centre is the same set of atoms in every candidate (see
[Change the top layer of the slab, not its centre](../how-to/add_surfaces.md#change-the-top-layer-of-the-slab-not-its-centre)).

### Put molecules on the surface, at most two

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
structure_generation:
  generator: "ezga"
  ezga_kwargs:
    atom_mutation_elements: []
    extra_mutation_funcs:
      - type: alomancy.structure_generation.ezga.generate_structures.mutation_add_adsorbate
        molecule: "smiles-c1ccc(Br)cc1"
        orientation: "flat"
        surface_elements: ["Pd"]
        max_molecules: 2
      - type: alomancy.structure_generation.ezga.generate_structures.mutation_add_adsorbate
        molecule: "smiles-c1ccc(Br)cc1"
        surface_elements: ["Pd"]
        max_molecules: 2
      - type: alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove_molecule
        molecule: "smiles-c1ccc(Br)cc1"
        fragments: true
```

- **Flat and any orientation.** Aromatic rings adsorb flat on Pd, so one add places
  the ring parallel to the surface. The other turns it any way, so the model also
  sees tilted and upright molecules.
- **On the surface.** `surface_elements: ["Pd"]` places every molecule 2 Å above the
  top full Pd layer, never stacked on another molecule. Stacks would make the training
  set about multilayers, which this run doesn't study.
- **At most two.** `max_molecules: 2` stops the adds once a structure holds two
  bromobenzenes. Both adds count every bromobenzene in the structure, so the cap is
  two in total. Molecules are counted by composition (6 C, 5 H and 1 Br each), so a
  molecule that has come apart still counts.
- **Remove molecules and their pieces.** Bromobenzene can lose its Br on Pd: in a
  MACE-MP relaxation of two bromobenzenes on Pd(111), one C–Br bond stretched from
  2.0 to 3.5 Å. Seeds from earlier loops are DFT-relaxed, so they can carry such
  pieces. `fragments: true` lets the removal take the C6H5 or the Br, not only whole
  molecules.

### Let the top layer of Pd change

```yaml
general:
  elements: ["Pd", "C", "H", "Br"]
structure_generation:
  generator: "ezga"
  ezga_kwargs:
    atom_mutation_elements: []
    extra_mutation_funcs:
      - type: alomancy.structure_generation.ezga.generate_structures.mutation_add_adsorbate
        molecule: "Pd"
        surface_elements: ["Pd"]
        max_atoms: 250
      - type: alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove
        species: "Pd"
        constraints:
          - type: alomancy.structure_generation.ezga.constraints.slab_layers
            region: top
            elements: ["Pd"]
```

- **Adatoms.** An element symbol as the molecule adds one Pd atom on the top layer.
  Adatoms are a common surface defect, and low-coordinated sites often bind
  molecules more strongly than flat terraces. `max_atoms: 250` bounds the size; `max_molecules` can't, since the
  adatoms are Pd like the slab.
- **Vacancies in the top layer.** The `top` constraint lets the removal take only
  top-layer Pd (or adatoms). The bottom surface stays a clean reference and the
  centre stays bulk-like.

## Know what the constraints don't cover

- **The cell strain.** EZGA's default strain of up to 2 % stretches the whole cell,
  centre included. It is a uniform deformation, so the centre's layers stay evenly
  spaced. To leave it out, write `mutation_funcs` in full (see
  [Molecules with every mutation written out](explore_with_ezga.md#molecules-with-every-mutation-written-out)).
- **The DFT relaxation.** The database doesn't keep constraints, so when DFT
  relaxes a candidate, every atom moves.
- **Vacancies over many generations.** Once more than half of the top layer is gone,
  the layer below counts as the top one. Set `min_atoms` on the removal if your search
  runs long.

## Label the candidates and run

```yaml
high_accuracy_evaluation:
  evaluator: "qe"
  max_time: "1H"
  max_go_time: "6H"
  force_ceiling: 100.0
  hpc: "my_cpu_hpc"
```

- **Long geometry optimisations.**
  [`max_go_time`](../reference/configuration/high_accuracy_evaluation.md#max_go_time)
  of 6 hours gives the slab relaxations of the initial training set time to finish.
  The single points of the loops keep the 1-hour `max_time`.
- **Keep the high-force geometries.**
  [`force_ceiling`](../reference/configuration/high_accuracy_evaluation.md#force_ceiling)
  `100.0` (the default, in eV/Å) relaxes a candidate with DFT only until its largest
  force is at most 100 eV/Å. The strained adsorption geometries of the first loops'
  rough models stay in the training set, where the model learns from them, instead
  of being relaxed away.

Then start the run:

```console
$ alomancy run committee_mace_ezga_surface_adsorbates.yaml
```

To estimate EZGA's walltime and the number of DFT jobs, see
[Estimate the cost](explore_with_ezga.md#estimate-the-cost).

## Next steps

- [Validate the model on surface energies](../how-to/add_surfaces.md#validate-the-model-on-surface-energies)
  compares the model's Wulff shape of Pd with DFT.
- [Put molecules on the surfaces with EZGA](../how-to/add_surfaces.md#put-molecules-on-the-surfaces-with-ezga)
  lists the settings of each mutation, for another molecule or metal.
