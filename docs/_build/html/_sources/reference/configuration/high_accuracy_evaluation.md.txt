# High-accuracy evaluation settings

The `high_accuracy_evaluation` section labels the selected structures with DFT (or,
with ORCA, wavefunction methods). This page describes each of its keys, including the
settings of each evaluator.

## `evaluator`

Selects the registered `dft_evaluator` backend:

| Value | Code | How-to guide |
|---|---|---|
| `"qe"` (default) | Quantum Espresso | |
| `"vasp"` | VASP | [Label structures with VASP](../../how-to/label_with_vasp.md) |
| `"aims"` | FHI-aims | [Label structures with FHI-aims](../../how-to/label_with_fhi_aims.md) |
| `"orca"` | ORCA (molecules only) | [Label structures with ORCA](../../how-to/label_with_orca.md) |

Settings for the evaluator you didn't select (such as `qe_kwargs` while
`evaluator: "vasp"`) are reported at start-up and ignored.

## Level of theory

Every label records its level of theory. At start-up, ALomancy stops if the database
already holds labels from another code, whose energies are on another scale
([`general.allow_mixed_level_of_theory: true`](general.md#allow_mixed_level_of_theory)
turns this into a warning). It warns (`level_of_theory_mismatch`) for labels from the
same code at different settings.

## Concurrency

How many jobs run at once is controlled by `max_num_of_concurrent_jobs` on the HPC
profile (`~/.alomancy/hpc_config.yaml`, default 20), not by this section. It is a
property of the HPC system and account, not a per-workflow-phase setting. See
[Set up an HPC system](../../how-to/set_up_an_hpc.md), and
[Deprecations](../deprecations.md) for the removed `max_batch_size` fallback.

## `max_vdw_volume_ratio`

Default: 10; `null` turns it off. Keeps blown-up cells away from DFT: a periodic
structure whose volume is more than that many times its atoms' van der Waals volume is
dropped, both from the candidates before selection and from anything else about to go
to DFT, with the warning `blown_up_excluded`.

- Healthy condensed cells sit near 1, and molecular crystals up to about 10. Cells far
  above run DFT out of memory or fail.
- If genuine low-density crystals are dropped, raise `max_vdw_volume_ratio`.
- Isolated atoms, dimers and trimers are exempt, as are the config types in
  [`vdw_exempt_config_types`](#vdw_exempt_config_types).

## `vdw_exempt_config_types`

Config types that `max_vdw_volume_ratio` never drops, such as
`["molecules_in_vacuum"]`. Tag structures that are meant to have vacuum, such as
molecules in a box, with their own `config_type` and list it here.

## `bundle_small_structures`

Off by default. Runs small single points one after another in one job instead of one
job each, cutting queue waits at the start of a run.
`{max_atoms: 3, max_per_job: 20}` puts up to 20 isolated atoms, dimers and trimers in
each job.

- A bundle's walltime is the section's `max_time`, not multiplied by the bundle's
  size, so set `max_time` to cover a whole bundle.
- A structure that fails in a bundle is submitted again on restart, on its own.

## `force_ceiling`

Default: `100.0` eV/Å. Controls how far AL-generated structures are relaxed before
their DFT labels are kept: each is relaxed until its largest force is at most the
ceiling. `null` means a single-point calculation with no relaxation. Initialization
structures are not affected.

## `max_go_time`

The walltime of a DFT job that relaxes structures (a geometry optimisation), in the
same format as `max_time`. Default: the section's `max_time`. A batch uses it when
any of its structures needs relaxing (see [`force_ceiling`](#force_ceiling)); bundles
of small single points (see
[`bundle_small_structures`](#bundle_small_structures)) never do.

## `spin_polarisation`

Decides which structures are computed spin-polarised, for every evaluator:

- `"essential"` (default): isolated atoms, dimers and trimers. Their energies set the
  isolated-atom reference energies that every structure's energy is measured from,
  and a free atom is usually open-shell (carbon is a triplet), so a spin-restricted
  atom is about 1 eV too high. That offset reaches every structure's energy per atom.
- `"all"`: every structure.
- `"none"`: no structure.

The isolated atom's moment is fixed to its ground state; dimers and trimers start
magnetic and relax. Don't set the codes' own spin keywords (QE `nspin`, VASP `ISPIN`,
FHI-aims `spin`, ...): this setting owns them.

## `qe_kwargs`

Quantum Espresso settings. `qe_kwargs.k_spacing` sets the k-point density, the same way
as [`vasp_kwargs.kspacing`](#vasp_kwargs) does for VASP.

## `vasp_kwargs`

INCAR overrides for VASP (optional), such as `encut: 600` or `ediff: 1.0e-7`.

ALomancy builds each structure's k-point grid and writes KPOINTS, so VASP ignores an
INCAR `KSPACING`. These keys set the grid instead:

| Key | Default | Meaning |
|---|---|---|
| `kspacing` | `0.15` | k-point density, in Å⁻¹ (as VASP's KSPACING) |
| `kgamma` | | `true` for Γ-centred grids |

`kpts` raises: one grid can't fit cells of different sizes. Non-periodic axes (slabs,
molecules, isolated atoms) get one k-point, even though VASP pads them with vacuum.

## `orca_kwargs`

| Key | Default | Meaning |
|---|---|---|
| `orcasimpleinput` | | The ORCA keyword line, such as `"RI-MP2 def2-TZVP def2-TZVP/C TightSCF"`. `EnGrad` (forces) and `SCFConvergenceForced` are added when missing |
| `orcablocks` | | Extra `%` blocks (optional), such as `"%scf maxiter 300 end"` |
| `max_num_of_atoms_correlated` | `20` | For correlated and multireference methods, structures with more atoms are dropped; `null` = no cap |
| `nprocs` | `node_info.ranks_per_system` | Processes, written as `%pal nprocs` |
| `maxcore` | 75% of `max_mem_per_node`, split between the processes | MB per process, written as `%maxcore` |
| `charge` | `0` | Charge of every structure, unless `atoms.info["charge"]` is set |

Your own `nprocs`/`maxcore` (or a `%pal`/`%maxcore` block or `PALn` keyword) wins, but
must fit one node of the profile, or the run stops at start-up. What these settings do
in a run is described in [Label structures with ORCA](../../how-to/label_with_orca.md).

## `aims_kwargs`

| Key | Default | Meaning |
|---|---|---|
| `species_defaults` | `"intermediate"` | `light`, `intermediate`, `tight` or `really_tight` |
| `k_spacing` | `0.15` | Å⁻¹ (or `k_grid_density`); the k-grid is set per structure |
| `xc` | `"pbe"` | Exchange-correlation functional |

Any other `control.in` keyword can go in `aims_kwargs`; `xc: "hse06 0.11"` also needs
`hse_unit: "bohr-1"`.

ALomancy's own `control.in` defaults:

- `relativistic atomic_zora scalar`, `spin none`, `occupation_type gaussian 0.01`,
  `sc_accuracy_rho 1e-6`;
- forces always, and the stress for periodic cells, all from one SCF.

Rejected at start-up:

- `k_grid`/`kpts`: one grid can't fit cells of different sizes; use `k_spacing` or
  `k_grid_density` (non-periodic axes of a slab get one k-point);
- `species_dir`: it comes from the HPC profile (`aims_species_dir`);
- `plus_u`: ASE can't write it.
