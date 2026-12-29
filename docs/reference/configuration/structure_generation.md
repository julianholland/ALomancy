# Structure generation settings

The `structure_generation` section generates the candidate structures that the
selector chooses from for labelling. This page describes each of its keys.

## `generator`

Selects the registered `structure_generator` backend:

- `"md"` (default): molecular dynamics with the trained model, set with
  [`md_kwargs`](#md_kwargs);
- `"ezga"`: genetic-algorithm search, configured as in
  [Explore with EZGA and HiSE](../../tutorials/explore_with_ezga.md).

In the `committee_uncertainty` workflow, uncertainty is measured as the force standard
deviation across the committee.

## `num_of_structures_to_generate`

The size of the candidate pool. Default: 10 × `general.num_of_structures_per_loop`.

It must be at least
[`general.num_of_structures_per_loop`](general.md#num_of_structures_per_loop) (an
error otherwise), and should be at least twice it (a warning otherwise).

## `structure_selection_kwargs`

Which training structures may seed any generator (MD runs or EZGA's starting
population). Each setting narrows the pool; leave all three out to allow every
training structure.

| Key | Default | Meaning |
|---|---|---|
| `selectable_configs` | none (any config_type) | The config_types that may seed, such as `["init_MP", "init_amorphous"]` |
| `chem_formula_list` | none (any formula) | Only these chemical formulas, such as `["C8", "C16"]` |
| `atom_number_range` | `[0, 0]` (any size) | Only structures with this many atoms, `[min, max]` inclusive |

- Structures picked and labelled in earlier loops always stay eligible when
  `selectable_configs` is set, whichever workflow picked them (`high_sd`,
  `random_selection`, `novelty_selection`). The formula and size filters still apply
  to them.
- Without `selectable_configs`, isolated atoms, dimers and trimers from
  initialization can become seeds. A minimum below 2 atoms in `atom_number_range`
  logs a warning for the same reason.
- If nothing passes the filters, the loop stops with an error naming them.

How many seeds are drawn from this pool is set by the generator:
[`md_kwargs.structure_selection_kwargs`](#md-starting-structures) for MD, and
`ezga_kwargs.structure_selection_kwargs.num_of_seeds` for EZGA, where
`ezga_kwargs.structure_selection_kwargs.min_cell_width` (Å, default `null`) also
repeats each seed until it is at least that wide across each periodic cell vector
([Put molecules on the surfaces with EZGA](../../how-to/add_surfaces.md#put-molecules-on-the-surfaces-with-ezga)).

## `md_kwargs`

MD parameters for `generator: "md"`:

| Key | Meaning |
|---|---|
| `steps` | MD steps per run. Default `20000` |
| `temperature` | Temperature, in K. Default `300` |
| `timestep_fs` | Time step, in fs. Default `0.5` |
| `friction` | Langevin friction |
| `ensemble` | `"nvt"` (default) or `"npt"`; see [`ensemble`](#ensemble) |
| `pressure` | Target pressure in GPa; only used when `ensemble` is `"npt"` |
| `snapshot_oversample` | Default `10`; see [`snapshot_oversample`](#snapshot_oversample) |
| `max_volume_ratio` | Default `3`; see [`max_volume_ratio`](#max_volume_ratio) |
| `structure_selection_kwargs` | How the MD runs' starting structures are chosen from the database; see [`md_kwargs.structure_selection_kwargs`](#md-starting-structures) |

```yaml
structure_generation:
  generator: "md"
  num_of_structures_to_generate: 500   # candidate pool; default 10x per loop
  max_time: "10H"
  md_kwargs:
    steps: 20000
    temperature: 1200
    timestep_fs: 0.5
    friction: 0.002
    ensemble: "npt"   # "nvt" (default, fixed cell) or "npt" (variable cell)
    pressure: 0.0      # GPa; only used when ensemble is "npt"
  hpc: 'my_gpu_hpc'
```

The same `md_kwargs` apply with
[`training.engine: "lammps"`](training.md#lammps).

### `ensemble`

- `"nvt"` (default) runs fixed-cell Langevin dynamics.
- `"npt"` runs ASE's `LangevinBAOAB` integrator with a barostat targeting `pressure`
  (GPa), letting the cell shape and volume fluctuate. This is useful when candidate
  structures should sample compressed or expanded states rather than only the seed
  cell's fixed volume.

### `snapshot_oversample`

Default: 10. Makes each MD run record that many times more snapshots than candidates
are needed.

- Every snapshot stays in `md_output_i/structure_generation.xyz` as a viewable
  trajectory, with each frame's MD step in `md_frame`.
- The candidates are the physical frames (no seed frame, no bond under 0.5 Å), spread
  evenly over each run, up to `num_of_structures_to_generate`.
- A run that goes unstable early still contributes the frames it recorded before that.

Set it to 1 for the old one-snapshot-per-candidate behaviour.

### `max_volume_ratio`

Default: 3; `null` turns it off. Stops a run's frames from becoming candidates once its
volume per atom passes that multiple of its starting structure's.

Under NPT, a model whose stress can't hold the cell together lets it grow without
bound, and DFT on such cells runs out of memory or fails. When the filter cuts a run,
the warning `md_volume_expanded` suggests a small positive `pressure` (such as 0.1 GPa)
to keep the cell compact, or `ensemble: "nvt"`.

### MD starting structures

Each loop runs one MD job per starting structure. The starting structures are drawn
at random, with a fixed seed, from the database's eligible structures:

| Key | Default | Meaning |
|---|---|---|
| `num_of_md_starts` | `10` | How many MD runs (starting structures) per loop |
| `enforce_chemical_diversity` | `false` | Pick one structure per chemical formula where possible. With more formulas than runs, rarer formulas are more likely to be picked; with fewer, every formula is used and the rest are repeats |
| `seed` | `803` | Seed of the random choice |

With fewer eligible structures than `num_of_md_starts`, structures are reused, each
copy with its own MD seed so the runs diverge, and a warning is logged.

## `mlip_relaxation`

Off by default. Relaxes every generated candidate with the loop's best model before
selection, so the committee (or random or novelty selection) chooses among relaxed
structures, the ones DFT starts from, instead of raw MD snapshots.

| Key | Default | Meaning |
|---|---|---|
| `fmax` | `0.05` | Force convergence, in eV/Å |
| `steps` | `200` | Optimiser step budget |
| `optimizer` | `"FIRE"` | `"FIRE"`, `"BFGS"` or `"LBFGS"` |

```yaml
structure_generation:
  mlip_relaxation:
    fmax: 0.05          # eV/Å (default 0.05)
    steps: 200          # optimiser step budget (default 200)
    optimizer: "FIRE"   # "FIRE" (default), "BFGS" or "LBFGS"
```

- A candidate whose relaxation fails, or ends with a bond shorter than 0.5 Å, is
  dropped (warning `mlip_relax_dropped`).
- If the whole relaxation job fails, the unrelaxed candidates are used (warning
  `mlip_relax_fallback`).
- DFT still relaxes anything whose forces exceed
  [`high_accuracy_evaluation.force_ceiling`](high_accuracy_evaluation.md#force_ceiling).
- EZGA candidates are already relaxed by EZGA, so this is meant for MD.

It adds a remote function: run `alomancy upgrade-hpc` before switching it on.
