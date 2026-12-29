# Explore with EZGA and HiSE

This tutorial sets up a full active-learning run that explores with EZGA
(`ezga-lib`, a genetic algorithm) instead of molecular dynamics. Follow it when
you want a loop's candidates to come from a structure search rather than MD.

The run uses EZGA's hierarchical supercell escalation (HiSE) and finishes each
search with a short MD burst, following the EZGA wiki's *Active Learning for
MLIPs* example. The complete config is
`examples/configs/committee_mace_ezga_hise.yaml`; every block below comes from it.

## What EZGA does in a loop

Each loop trains a committee, generates candidates, scores them and sends the
most uncertain to DFT. With `structure_generation.generator: "ezga"`, only the
generation step changes:

1. **Seeds.** ALomancy picks `num_of_seeds` diverse structures from the training
   set and saves them to `ezga_seeds.xyz`.
2. **Search.** One job on `structure_generation.hpc` runs EZGA with the loop's
   best model. EZGA mutates the population, relaxes every new structure with the
   model and keeps the best by its objective (energy per atom by default),
   generation after generation. EZGA drops structures it has already seen.
3. **HiSE stages.** With a `hise:` block, the search runs in stages. Each stage
   starts from the previous one's population, tiled into the next supercell.
   Here the stages are a wide search in the training cells, the same tiled
   2×1×1, then two generations tiled 2×2×1 with a short MD burst.
4. **Candidates.** ALomancy reads EZGA's database from the last stage. It takes
   only the structures that stage generated, newest generations first, up to
   `num_of_structures_to_generate`.
5. **As usual from here.** The bond filter, committee scoring, selection and DFT
   run as they do after MD.

## Before you start

- **HPC profiles.** You need a GPU HPC profile for training and EZGA, and a CPU
  HPC profile for DFT; create them with `alomancy add-hpc` (see
  [Set up an HPC system](../how-to/set_up_an_hpc.md)). EZGA relaxes every
  structure with the model, so give it a GPU.
- **HPC install.** EZGA runs on the HPC, so the HPC install must be the same
  ALomancy version as your machine. After upgrading, run `alomancy upgrade-hpc`.
- **EZGA version.** ALomancy pins `ezga-lib>=1.2,<1.3`. It is installed with
  ALomancy, locally and by `alomancy upgrade-hpc`.

## Write the config

```yaml
general:
  al_workflow: "committee_uncertainty"
  elements: ["Cu", "O"]
  num_of_al_loops: 10
  num_of_structures_per_loop: 25     # selected for DFT each loop
  verbose: 1
  dataset_kwargs:
    target_config_types: ["init_MP", "init_amorphous"]
    test_ratio: 0.1
  committee_uncertainty_kwargs:
    num_of_models_in_committee: 3    # minimum 3

initialization:
  max_time: "2H"
  hpc: "my_cpu_hpc"
  amorphous_kwargs:
    num_of_amorphous_structures: 50
    num_of_atoms_per_amorphous: 10   # small seeds: 2x2x1 makes them 40 atoms
    density_range: [5.0, 7.0]

training:
  trainer: "mace"
  max_time: "5H"
  hpc: "my_gpu_hpc"
  mace_kwargs:
    max_num_epochs: "dynamic"        # resolved from the training-set size

structure_generation:
  generator: "ezga"
  num_of_structures_to_generate: 250 # candidates the committee scores per loop
  max_time: "12H"                    # walltime of the one EZGA job
  hpc: "my_gpu_hpc"                  # EZGA relaxes with the model: use a GPU
  structure_selection_kwargs:        # which training structures may seed EZGA
    selectable_configs: ["init_MP", "init_amorphous"]  # (+ every earlier loop's picks)
  ezga_kwargs:                       # EZGA's own config, plus ALomancy's keys
    structure_selection_kwargs:
      num_of_seeds: 8                # diverse training structures to start from
    hise:
      supercells: [[1, 1, 1], [2, 1, 1], [2, 2, 1]]  # a new cell each stage
      overrides:                     # one value per stage
        max_generations: [20, 10, 2]
        multiobjective.size: [100, 100, 250]
        simulator.calculator:        # ase_calculator settings, over the defaults
          - {}
          - {}
          - {nvt_steps: 40, T: [300, 600]}

high_accuracy_evaluation:
  evaluator: "qe"
  max_time: "30m"
  max_go_time: "4H"
  force_ceiling: 100.0
  hpc: "my_cpu_hpc"
```

Run it:

```console
$ alomancy run committee_mace_ezga_hise.yaml
```

The rest of this page explains the `structure_generation` section. The other
sections are described in the [configuration reference](../reference/configuration/index.md):
[General settings](../reference/configuration/general.md),
[initialization](../reference/configuration/initialization.md),
[training](../reference/configuration/training.md) and
[high-accuracy evaluation](../reference/configuration/high_accuracy_evaluation.md).
Every `structure_generation` key is listed in the
[structure generation settings](../reference/configuration/structure_generation.md).

## Choose the seeds

`structure_generation.structure_selection_kwargs` filters which training
structures may seed any generator: `selectable_configs`, `chem_formula_list` and
`atom_number_range`. Structures picked in earlier loops, by any workflow, are always
eligible (see
[`structure_selection_kwargs`](../reference/configuration/structure_generation.md#structure_selection_kwargs)).
Without `selectable_configs`, isolated atoms, dimers and trimers from
initialization could become seeds.

`ezga_kwargs.structure_selection_kwargs.num_of_seeds` (default 8) caps how many of
them start the search. They are chosen for diversity with `general.seed`, so a
restart picks the same ones. Set `enforce_chemical_diversity: true` to prefer
distinct formulas. `min_cell_width` (Å, off by default) repeats each seed along its
periodic cell vectors until it is at least that wide, so that molecules fit on a
slab cut in its smallest cell (see
[Put molecules on the surfaces with EZGA](../how-to/add_surfaces.md#put-molecules-on-the-surfaces-with-ezga)).

## Configure EZGA through `ezga_kwargs`

`ezga_kwargs` is EZGA's own config. Anything EZGA's YAML file accepts goes under
`ezga_kwargs`, with EZGA's own names: `max_generations`, `multiobjective`,
`population`, `thermostat`, `variation`, `mutation_funcs`, `crossover_funcs`,
`evaluator`, `simulator`, `hise`, `convergence` and so on. EZGA checks the config
when the workflow is built, so a typo or an unknown mutation fails at startup,
not hours into the run.

ALomancy adds keys of its own, removed before EZGA sees the config:
`structure_selection_kwargs` (see [Choose the seeds](#choose-the-seeds)),
`local`, and `atom_mutation_elements`, `atom_mutation_constraints` and
`extra_mutation_funcs` (see [Set the mutations](#set-the-mutations)). `local: true` runs EZGA in the driver process instead of as a job, for
tests and small runs.

ALomancy sets these itself, and setting them raises an error:

| Setting | Why |
|---|---|
| `output_path` | Each loop's search has its own directory |
| `resume` | Every search starts fresh; ALomancy restarts a crashed one |
| `rng` | Seeded from `general.seed` |
| `population.dataset_path` | The seeds come from the training set |
| `population.db_path`, `db_ro_path`, `storage` | ALomancy reads the candidates from EZGA's database |
| The model in `simulator.calculator` | Always the loop's best model |

### The calculator

`simulator.calculator` holds settings for EZGA's `ase_calculator`, which ALomancy
wraps around the loop's best model on the HPC node:

- `fmax` and `steps_max` for the relaxation
- `nvt_steps`, `T` and `md_timestep_fs` for MD
- `constant_volume` to relax the cell too

Here it is left at the defaults (`fmax` 0.05, `steps_max` 100, FIRE). ALomancy
rejects any setting `ase_calculator` doesn't have.

### Defaults

Leave a section out and ALomancy fills it in. The defaults follow the EZGA wiki's
active-learning example:

| Setting | Default |
|---|---|
| `multiobjective.size` | 100, with `composition_repulsion_weight` 1.0 |
| `max_generations` | Enough for twice `num_of_structures_to_generate` (at least 5) |
| `thermostat` | `initial_temperature` 0.05, constant |
| `population` | `filter_duplicates` on, `collision_factor` 0.6 |
| `variation` | Mutation rate 1.0, no crossover |
| `simulator.calculator` | `fmax` 0.05, `steps_max` 100, FIRE |
| `mutation_funcs` | Rattle and strain over `general.elements`; an add and a remove per element of `atom_mutation_elements` (default `general.elements`); a swap for every pair of those elements; then `extra_mutation_funcs` (see [Set the mutations](#set-the-mutations)) |
| `evaluator` | Composition feature over `general.elements`; energy per atom as the objective |

Your values are merged over these. A dict merges key by key, so
`simulator: {calculator: {steps_max: 20}}` keeps `fmax`. A list replaces the
default, so `mutation_funcs` is either all yours or all the defaults. If
`structure_selection_kwargs.atom_number_range` is set, it also bounds the default
add and remove mutations, except with HiSE (see
[Estimate the cost](#estimate-the-cost)).

## Set the mutations

There are three ways to set EZGA's mutations, shown below. Molecules are always
named explicitly: as a formula SAGE knows (`"CO"`, `"H2O"`) or as SMILES
(`"smiles-C"` for methane, `"smiles-OB(O)c1ccccc1"` for phenylboronic acid).
Every element of a molecule must be in `general.elements`.

Mutation entries are EZGA `mutation_funcs` entries: a `type` (the factory's
import path) and its arguments. ALomancy's own factories, all in
`alomancy.structure_generation.ezga.generate_structures`, are:

- `bounded_mutation_add` (`species`, `max_atoms`, `bound`, `slab`,
  `collision_tolerance`, `constraints`): adds atoms. With a molecule it rarely finds
  a place (methane on Pd(111) never did), so add molecules with
  `mutation_add_adsorbate`
- `bounded_mutation_remove` (`species`, `min_atoms`, `constraints`)
- `mutation_add_adsorbate` (`molecule`, `orientation`, `height`,
  `surface_elements`, `max_atoms`, `max_molecules`, `collision_tolerance`,
  `min_vacuum`, `max_tries`): puts one whole molecule, or with an element symbol one adatom, on
  top of a slab
  (see [Explore molecules on a metal surface with EZGA](molecules_on_surfaces.md))
- `bounded_mutation_remove_molecule` (`molecule`, `min_atoms`, `constraints`,
  `fragments`): removes one whole molecule, or with `fragments: true` a piece of a
  dissociated one

`constraints` is a list of EZGA constraints: an atom is a candidate for the
mutation only if every one of them holds. EZGA's own are in
`ezga.variation.mutation` (`component_is_in_range`, `species_is`, ...).
`alomancy.structure_generation.ezga.constraints.slab_layers` selects the top,
bottom, outer or central layers of a slab, unaffected by molecules on top (see
[Change the top layer of the slab, not its centre](../how-to/add_surfaces.md#change-the-top-layer-of-the-slab-not-its-centre)).
`atom_mutation_constraints` puts constraints on the default rattle, add, remove and
swap mutations, and `simulator.calculator.constraints` freezes the atoms they select
while the model relaxes.

### No molecules: the automatic mutations

Write nothing about mutations. For `general.elements: ["Cu", "O"]` ALomancy makes:

- A rattle (0.05 Å) and a cell strain (2 %) over Cu and O
- A bounded add and a bounded remove for Cu and for O
- Swaps Cu→O and O→Cu
- The composition feature over Cu and O
- Energy per atom as the objective

`structure_selection_kwargs.atom_number_range` bounds the adds and removes (not
with HiSE).

```yaml
general:
  elements: ["Cu", "O"]
structure_generation:
  generator: "ezga"
  num_of_structures_to_generate: 200
  structure_selection_kwargs:
    atom_number_range: [8, 40]
  ezga_kwargs:
    local: true
```

### Molecules on top of the automatic mutations

For methane on a Pd surface `general.elements` is `[Pd, H, C]`, but H and C
should only move as CH4. `atom_mutation_elements: ["Pd"]` gives Pd alone the
single-atom add, remove and swap mutations (rattle, strain and the composition
feature still cover every element), and `extra_mutation_funcs` is appended to the
defaults.

Molecules in `extra_mutation_funcs` without `atom_mutation_elements` stop the run
at startup: the default would add and remove H and C as single atoms.

```yaml
general:
  elements: ["Pd", "H", "C"]
structure_generation:
  generator: "ezga"
  num_of_structures_to_generate: 200
  ezga_kwargs:
    local: true
    atom_mutation_elements: ["Pd"]
    extra_mutation_funcs:
      - type: "alomancy.structure_generation.ezga.generate_structures.mutation_add_adsorbate"
        molecule: "smiles-C"       # CH4
        surface_elements: ["Pd"]   # on the Pd surface of a slab
        max_atoms: 60
      - type: "alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove_molecule"
        molecule: "smiles-C"
        min_atoms: 20
```

### Molecules with every mutation written out

`mutation_funcs` replaces the defaults entirely, so list everything you want,
including the rattle, strain and Pd mutations. It can't be combined with
`atom_mutation_elements` or `extra_mutation_funcs` (startup error).

```yaml
general:
  elements: ["Pd", "H", "C"]
structure_generation:
  generator: "ezga"
  num_of_structures_to_generate: 200
  ezga_kwargs:
    local: true
    mutation_funcs:
      - {type: "ezga.variation.mutation.mutation_rattle", std: 0.05, species: ["Pd", "H", "C"]}
      - {type: "ezga.variation.mutation.mutation_random_strain", max_strain: 0.02}
      - {type: "alomancy.structure_generation.ezga.generate_structures.bounded_mutation_add", species: ["Pd"], max_atoms: 60}
      - {type: "alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove", species: "Pd", min_atoms: 20}
      - {type: "alomancy.structure_generation.ezga.generate_structures.mutation_add_adsorbate", molecule: "smiles-C", surface_elements: ["Pd"], max_atoms: 60}
      - {type: "alomancy.structure_generation.ezga.generate_structures.bounded_mutation_remove_molecule", molecule: "smiles-C", min_atoms: 20}
```

```{warning}
ALomancy doesn't look at the seeds or the `initialization` section for molecules.
If your seeds hold molecules (for example from
`initialization.molecules_in_box_kwargs`) but EZGA gets no molecule mutations, set
`atom_mutation_elements` yourself, or the defaults add and remove the molecules'
elements one atom at a time.
```

## Escalate the supercell with HiSE

`hise.supercells` lists one supercell per stage, each larger than the last. Each
stage starts from the previous one's structures, tiled into its cell.
`hise.overrides` sets a value per stage, one list entry per stage. The config
above gives:

| Stage | Supercell | Generations | Population | Calculator |
|---|---|---|---|---|
| 1 | 1×1×1 | 20 | 100 | Relax |
| 2 | 2×1×1 | 10 | 100 | Relax |
| 3 | 2×2×1 | 2 | 250 | 40 MD steps at 300–600 K, then relax |

- **Why stages.** The first stage explores compositions cheaply in small cells.
  The second refines in larger cells. The last, in the largest cell, adds thermal
  distortions, which gives the committee force-rich structures to choose from.
- **Per-stage calculators.** `simulator.calculator` in `overrides` takes one dict
  per stage. It is merged over the top-level `simulator.calculator` settings and
  wrapped around the model like it. `T: [300, 600]` spreads the MD temperature
  over that range across the population.
- **Candidates come from the last stage only.** Its database also holds the
  earlier stages' structures, but ALomancy reads only the ones that stage
  generated.

## Make enough structures

Only the last stage is read, so its `max_generations × multiobjective.size` must
cover `num_of_structures_to_generate`. Here that is 2 × 250 = 500 for 250
candidates.

- **Below 1×**, the run won't start.
- **Below 2×**, it warns (`ezga_few_structures_configured`).

EZGA often makes fewer structures than that product. It drops duplicates, and
full relaxations of small cells often fall back into minima it has already
found, so keep the margin. If a loop still gets fewer than twice
`general.num_of_structures_per_loop` candidates, it logs
`few_candidates_generated`.

When there are more than `num_of_structures_to_generate`, ALomancy takes the
newest generations whole. Only the oldest generation it needs is sampled
(seeded), so the candidates come from as late in the search as possible.

## Estimate the cost

**Model evaluations.** A loop's search is about Σ generations × population model
evaluations: 20 × 100 + 10 × 100 + 2 × 250 = 3,500, each up to 100 relaxation
steps. Set `structure_generation.max_time` to cover it. If you aren't sure, run a
loop with `local: true` on a small case first.

**DFT cost.** Supercell escalation multiplies atom counts, and DFT cost with them.
The candidates come from the 2×2×1 stage, so they have four times their seed's
atoms. That is why the amorphous structures here are 10 atoms
(`initialization.amorphous_kwargs.num_of_atoms_per_amorphous`, default 20): they
become 40-atom DFT structures. Choose `supercells`, and the seed sizes, for the
cells you want to pay DFT for.

With HiSE, `atom_number_range` only filters the seeds: the default add and remove
mutations are unbounded, because the range is sized for the seeds and the stages
tile beyond it. Setting both logs `ezga_atom_range_seeds_only` at startup. To
bound atom counts per stage, write your own `mutation_funcs`.

## Read the results

For loop `N`, in `results/al_loop_N/structure_generation/`:

```text
ezga_seeds.xyz               the seeds (reused on restart)
ezga/
  initial_population.xyz     the seeds as EZGA read them
  supercell_1_1_1/           stage 1: EZGA's database, generation/, workflow.log
  supercell_2_1_1/           stage 2
  supercell_2_2_1/           stage 3
  ezga_candidates.xyz        the candidates, written last
```

Each candidate carries `ezga_generation` and `ezga_operation` (the mutation that
made it). It also carries `ezga_energy`, the model's energy and not a DFT label.
The committee's scores and picks follow as after MD.

The loop report has a **Structure generation: EZGA** section with:

- The seeds, generations run, structures generated and candidates taken
- The oldest generation used
- The main settings

The events table counts `ezga_summary`, and `ezga_restarted` if a search had to
start over. See the [report reference](../reference/reports.md) for the rest of
the report.

## Restart a run

`ezga_candidates.xyz` marks the search as done, so a restart after it reuses the
candidates.

If the run stopped mid-search, the next start moves the unfinished `ezga/`
directory to `ezga.failed_<date>` and runs the search again from the same seeds.
EZGA adds to an existing database rather than replacing it, so starting over in
place would mix two searches.

If the job fails, or the search generates nothing, the loop stops with an error
and nothing is cached. Restarting retries the search.

## Fix common errors at startup

| Message | Fix |
|---|---|
| `ezga_kwargs must not set: ...` | Remove the named setting; ALomancy sets it (see [Configure EZGA through `ezga_kwargs`](#configure-ezga-through-ezga_kwargs)). |
| `ezga_kwargs is now EZGA's own config ... Removed keys` | A 1.0.3 key (`population_size`, `mutation_operators`, `min_atoms`, `max_atoms`); the message names its new place (see [Deprecations](../reference/deprecations.md)). |
| `EZGA makes about ... structures, fewer than ... num_of_structures_to_generate` | Raise the last stage's `max_generations` or `multiobjective.size`. |
| `... not in general.elements` | A mutation or feature names a species the run doesn't have. |
| `unknown ase_calculator settings` | A typo in `simulator.calculator` or a stage's calculator override. |
| A pydantic error from EZGA | A key EZGA doesn't know, or a wrong type, in its own config. |
