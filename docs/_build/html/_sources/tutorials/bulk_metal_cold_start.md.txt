# Train a single bulk metal from a cold start

This tutorial builds a complete run for one metallic element, Pt, with no existing
data: VASP labels and a 5-model MACE committee. Follow it when your system has few
known bulk structures, and you want the model to see the element's competing crystal
phases from the start.

## Why one metal needs extra structures

A run for one metallic element with no existing data has very few bulk structures to
start from. Materials Project usually holds only the ground state and one or two
polymorphs. Their stretched, compressed and rattled copies then make up the whole bulk
part of the training and test sets, and the model never sees the element's competing
crystal phases until MD wanders into them.

[`initialization.crystal_structures_kwargs`](../reference/configuration/initialization.md#crystal_structures_kwargs)
fills that gap:

- **What it adds**: every chosen element in each common crystal structure (fcc, bcc,
  hcp, simple cubic, diamond, A15 and ω), as small primitive cells labelled
  single-point. It is on by default for the metals in `general.elements`, and the
  start-up log lists each structure's lattice constant and where it came from.
- **Lattice constants**: the element's own ASE reference structure keeps its reference
  lattice constant (fcc Pt: 3.92 Å), and every other structure gets the same volume
  per atom (bcc Pt: 3.11 Å, hcp Pt: 2.77 Å). `lattice_constants` (per structure) and
  `volume_per_atom` (per element) override this, for example to start from your
  functional's own lattice (see
  [Lattice constants](../reference/configuration/initialization.md#lattice-constants)).
- **Train filter**: `init_crystal` is always kept in training, since the unstable
  phases are far above the ground state by design.

## Make sure there is a test set

Listing `init_crystal` (and `init_MP`) in
[`general.dataset_kwargs.target_config_types`](../reference/configuration/general.md#dataset_kwargs)
makes the crystals test-eligible too, and stretches, compresses and rattles them.

- 1-atom cells such as fcc and bcc are rattled as 2×2×2 supercells, since rattling a
  single atom only translates it.
- This gives a test set even when Materials Project returns a single structure.
- With fewer than 2 structures that could go to the test set, the run stops before any
  DFT; with fewer than 5 it warns (see
  [Target structures and the test set](../reference/configuration/initialization.md#target-structures-and-the-test-set)).

## Pick an amorphous density for a heavy metal

Densities are in g/cm³, so heavy metals need high values (bulk Pt is 21.45 g/cm³). A
range entirely too sparse, such as the default 1 g/cm³ for Pt, stops the run at
start-up (see
[Densities for heavy elements](../reference/configuration/initialization.md#densities-for-heavy-elements)).
This config uses `density_range: [15.0, 21.0]`.

## Write the config

The config below is for Pt with VASP labels and a 5-model MACE committee:

```yaml
general:
  al_workflow: "committee_uncertainty"
  elements: ["Pt"]
  num_of_al_loops: 1
  num_of_structures_per_loop: 50
  verbose: 1
  log_file: "results/alomancy.log"
  db_path: "results/global_database"
  dataset_kwargs:
    target_config_types: ["init_MP", "init_rattle", "init_crystal"]
    test_ratio: 0.1
  committee_uncertainty_kwargs:
    num_of_models_in_committee: 5
  train_filter:
    exempt_config_types: ["init_dimer", "init_trimer"]

initialization:
  hpc: "raven_cpu"
  max_time: "2H"
  mp_kwargs:
    max_num_of_atoms: 20
    mp_max_energy_above_hull: 0.11
  dimer_kwargs:
    num_of_dimers_per_combo: 10
    distance_range: [0.5, 2.0]
  trimer_kwargs:
    num_of_trimers_per_combo: 5
    distance_range: [0.5, 2.0]
  amorphous_kwargs:
    num_of_amorphous_structures: 100
    num_of_atoms_per_amorphous: 20
    density_range: [15.0, 21.0]
  stretch_compress_targets_kwargs:
    num_of_stretch_compress_per_target: 20
    max_lattice_deformation: 0.2
  rattle_target_structures:
    enabled: true
    num_of_rattled_per_target: 5
  crystal_structures_kwargs:
    enabled: true
    structures: [fcc, bcc, hcp, sc, diamond, a15, omega]

training:
  trainer: "mace"
  hpc: "raccoon_gpu"
  max_time: "5H"

structure_generation:
  generator: "md"
  hpc: "raccoon_gpu"
  max_time: "10H"
  num_of_structures_to_generate: 500

high_accuracy_evaluation:
  evaluator: "vasp"
  hpc: "raven_cpu"
  max_time: "30m"
  vasp_kwargs:
    encut: 400
    ediff: 1.0e-6
    prec: "Accurate"
    gga: "RP"
    ivdw: 11
    ismear: 0
    sigma: 0.1
    kspacing: 0.15
    kgamma: true
    lreal: false
    algo: "Normal"
    nelm: 200
    ncore: 18
```

## Understand the other settings

- **Dimers and trimers** span 0.5–2.0 × the sum of the two covalent radii
  (1.36–5.44 Å for Pt-Pt). They are listed in
  [`train_filter.exempt_config_types`](../reference/configuration/general.md#exempt_config_types)
  because their short-range forces are large by design.
- **Materials Project** structures include 1-atom primitive cells, so fcc Pt (mp-126)
  is fetched.
- **VASP**: [`kspacing` and `kgamma`](../reference/configuration/high_accuracy_evaluation.md#vasp_kwargs)
  set the k-point density and centring that ALomancy uses to write each structure's
  KPOINTS. Non-periodic axes (isolated atoms, dimers, trimers) get one k-point.
  `lreal: false` suits the 1–3-atom structures in vacuum, and `algo: "Normal"` with
  `nelm: 200` avoids most SCF failures on them. See
  [Label structures with VASP](../how-to/label_with_vasp.md) for the HPC profile.
- **HPC profiles**: `raven_cpu` and `raccoon_gpu` are named profiles from
  `~/.alomancy/hpc_config.yaml`; replace them with your own (see
  [Set up an HPC system](../how-to/set_up_an_hpc.md)). Set
  `max_num_of_concurrent_jobs` in each profile so DFT jobs run in parallel.

## Run it

`num_of_al_loops: 1` is for a first test; raise it for a production run. Start the
run from Python with `ALomancy("config.yaml").run()` (see
[Run a config from Python](../reference/configuration/index.md#run-a-config-from-python)).
