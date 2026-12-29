# External property validation settings

External property validation checks properties computed with the model, such as the
equation of state (EOS) and elastic constants, against reference values stored on
database structures. This page describes every setting of
`general.external_property_validation`; for a walkthrough with an example run and its
output, see [Validate external properties](../../how-to/validate_external_properties.md).

## Settings of the whole section

The section is off by default. The block below shows every setting at its default:

```yaml
general:
  external_property_validation:
    enabled: false              # off by default
    running_for: final          # final | every_loop
    device: auto                # where the models run on the node: auto (cuda if there), cpu, cuda
    committee_uncertainty: true # best model + every fit of its loop (mean, std)
    config_types: {}            # required when enabled: {config_type: [property, ...]}
    reference_fmax: 0.01        # eV/Å, DFT ion relaxation of recalculated elastic frames
    relaxation:                 # model relaxation (cell + ions, symmetry kept) before each property
      fmax: 0.001               # eV/Å
      steps: 400
      optimizer: FIRE
    d3_settings:                # used by properties with d3: true
      damping: bj               # zero | bj | zerom | bjm
      xc: pbe
      cutoff: 21.167            # Å (40 Bohr)
```

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turn the validation on |
| `running_for` | `final` | `final`: only the last loop's plots are made; `every_loop`: validate after each loop and plot each error across the loops |
| `device` | `auto` | Where the models run on the node: `auto` (CUDA if there), `cpu` or `cuda` |
| `committee_uncertainty` | `true` | Validate the best model and every fit of its loop (mean, std) |
| `config_types` | `{}` | Required when enabled; see [`config_types`](#config_types) |
| `reference_fmax` | `0.01` | eV/Å; DFT ion relaxation of recalculated elastic frames |
| `relaxation` | `fmax: 0.001`, `steps: 400`, `optimizer: FIRE` | Model relaxation (cell and ions, symmetry kept) before each property |
| `d3_settings` | `damping: bj`, `xc: pbe`, `cutoff: 21.167` | D3 settings for properties with `d3: true`; `damping` is `zero`, `bj`, `zerom` or `bjm`; `cutoff` in Å (40 Bohr) |

## `config_types`

For each config type you want to check, list the properties to validate on it. A
property is either a name, which uses all of its defaults, or
`{name: {setting: value}}` to change only what you list:

```text
config_types:
  init_MP: [eos, {elastic_constants: {strain: 0.02}}]
```

Starting frames of geometry optimisations and duplicates are skipped.

## Properties and their settings

Besides its own settings, every property takes two switches:

- `recalculate` (default `false`): compute this property's reference with the run's
  DFT (`high_accuracy_evaluation`) before the first loop. Without it, references
  already on the structures are used (see [References](#references)).
- `d3` (default `false`): also run the property with D3 dispersion added to the model,
  reported as `best+D3`. Use it for structures bound by dispersion, such as graphite.

| Property | Setting | Default | Meaning |
|---|---|---|---|
| `eos` | `volume_range` | `[0.9, 1.1]` | Volumes as fractions of the relaxed V0 |
| | `n_steps` | `9` | Points on that range; odd and at least 5, so one sits on V0 |
| | `eos_type` | `birchmurnaghan` | Any ASE EOS form (`murnaghan`, `vinet`, ...) |
| | `n_random_windows` | `null` | Also refit on this many random sub-ranges (reported, not compared) |
| | `random_seed_steps` | `null` | Seed of those windows; `null` uses `general.seed` |
| `elastic_constants` | `strain` | `0.01` | Largest strain (±), at most 0.05 |
| | `n_points` | `5` | Strains per Voigt direction, at least 3 |
| | `relax_ions` | `true` | Relax the atoms at each strain (no effect on one-atom cells) |
| `surface_energy` | `max_miller_index` | `1` | Every symmetrically distinct Miller index up to this |
| | `min_slab_thickness` | `10.0` | Å between the lowest and highest atom |
| | `vacuum` | `15.0` | Å of vacuum above the slab |
| | `freeze_centre` | `true` | Freeze the slab's central atoms while it relaxes |
| | `freeze_fraction` | `0.333` | Share of the thickness that is frozen |
| | `max_num_of_atoms` | `750` | Leave out larger slabs; `null` for no cap |
| | `chemical_potential` | `0.5` | Where in a binary compound's chemical potential range surface energies are compared: `0` poor and `1` rich in the alphabetically last element |

The EOS gives V0, B0 and B'. Elastic constants give the full C, the Voigt/Reuss/Hill
bulk and shear moduli, Young's modulus, Poisson's ratio and the eigenvalues of C.

`surface_energy` cuts the same slabs as
[`surface_kwargs`](initialization.md#surface_kwargs) (the slab settings have the same
defaults) from the model-relaxed bulk and relaxes them with the model, cell fixed. It
gives the surface energy of every termination, the lowest per Miller index, and the
Wulff shape built from those: the share of its area each Miller index takes and the
number of facet families on it. The report shows the model's Wulff shape next to each
reference's, with every facet labelled with its Miller index.

- For an element, the bulk energy per atom sets the chemical potential.
- A stoichiometric slab of a compound uses the bulk energy per formula unit.
- A non-stoichiometric slab of a binary compound, such as Na-terminated NaCl(111),
  depends on the chemical potential. Its surface energy is reported as a line over the
  whole range, from poor to rich in one element, and compared at `chemical_potential`.
  The range comes from the elemental bulks, so list them for `surface_energy` too: for
  Materials Project data, `init_MP: [surface_energy]` covers the compounds and the
  elements. Without both elements, only the stoichiometric slabs get a surface energy
  (warning `surface_energy_no_elemental_reference`).
- For compounds of three or more elements, only stoichiometric slabs are computed.

## References

Each structure holds its references as `atoms.info["qoi_<property>"]`, a list of
records, each with a `source` and the level of theory it was computed at. A property
is compared only where a reference exists. Without one, the model's value is still
reported and an `external_property_validation_no_reference` warning is logged.

The sources are:

- `mp`: structures from `mp_kwargs` keep their `mp_id`, and their Materials Project
  elastic constants are stored at the start of the run (needs `MP_API_KEY`). MP gives
  the tensor in its own orientation, so the comparison uses the moduli and the
  eigenvalues of C, which don't depend on orientation. MP serves no EOS data.
- `dft`: from `recalculate: true`. The DFT frames sit between the points the model is
  evaluated on, so the model is never validated on its own training data. They join
  the training set as config type `qoi_<property>`. A reference is not computed again
  unless its settings, the structure or the evaluator change.
  - For `eos`, labelled stretch/compress frames of the same structure (from
    [`stretch_compress_targets_kwargs`](initialization.md#stretch_compress_targets_kwargs),
    at the evaluator's level of theory) whose volume falls inside `volume_range` are
    reused, together with the structure itself. With five or more, no new DFT is run;
    otherwise they are fitted together with the new frames. The default ±20% stretch
    puts few points inside the range; `max_lattice_deformation: 0.03` with five or
    more points per target does.
  - For `surface_energy`, the reference relaxes the bulk (cell too) and the slabs.
    Slabs that [surface initialisation](initialization.md#surface_kwargs) already
    labelled for the same bulk are reused, and so is the bulk itself when its DFT
    relaxation included the cell (`init_MP` structures since staged initialisation).
    With the same slab settings, no new DFT is run. The structure should be the
    DFT-relaxed bulk, since the slabs are cut from it.
- `user`: any `qoi_<property>` key on an imported structure, such as
  `qoi_eos={"bulk_modulus_GPa": 170.0}` in an xyz file.

The plain model is compared with references without dispersion, and the `+D3` model
with references that include it.
