# Label structures with FHI-aims

This page shows how to label structures with FHI-aims and what its HPC profile needs.
FHI-aims is an all-electron code with no pseudopotentials: its basis and integration
grids come from the species defaults that ship with it. Every `aims_kwargs` setting
is described in
[High-accuracy evaluation settings](../reference/configuration/high_accuracy_evaluation.md#aims_kwargs).

## Select FHI-aims

Set [`high_accuracy_evaluation.evaluator`](../reference/configuration/high_accuracy_evaluation.md#evaluator)
to `"aims"`. The defaults use the `intermediate` species defaults with PBE:

```yaml
high_accuracy_evaluation:
  evaluator: "aims"
  max_time: "2H"
  aims_kwargs:
    species_defaults: "intermediate"   # default; light / intermediate / tight / really_tight
    k_spacing: 0.15                    # default, 1/Angstrom (or k_grid_density); k-grid set per structure
    xc: "pbe"                          # default; any control.in keyword can go here
  hpc:
    hpc_name: "raven"
    aims_path: "/path/to/aims.x"
    aims_species_dir: "/path/to/FHIaims/species_defaults/defaults_2020"
    node_info:
      ranks_per_system: 72
      ranks_per_node: 72
      threads_per_rank: 1
      max_mem_per_node: "240G"
    partitions: ["cpu"]
    pre_cmds: ["ulimit -s unlimited"]   # OMP_NUM_THREADS=1 is set on the aims command itself
```

The HPC keys:

- `aims_path`: the FHI-aims executable;
- `aims_species_dir`: the species defaults directory (so `species_dir` is rejected in
  `aims_kwargs`);
- `pre_cmds`: must include `ulimit -s unlimited` (below). `OMP_NUM_THREADS=1` is set on
  the aims command itself.

## Keep `ulimit -s unlimited` in `pre_cmds`

FHI-aims crashes on a small stack. `alomancy add-hpc` adds `ulimit -s unlimited` to
`pre_cmds` for you, and ALomancy warns at start-up if it's missing.

## Start from FHI-aims data only

All-electron energies are on a completely different scale from QE or VASP ones (C is
about −1030 eV/atom instead of about −155). Starting from a database labelled with
another code stops the run at start-up (see
[Level of theory](../reference/configuration/high_accuracy_evaluation.md#level-of-theory)).

## How boundary conditions are handled

- Periodic cells get a k-grid from `k_spacing`.
- Molecules and clusters run without a cell, and so do isolated atoms (the exact
  free-atom energy).
- Structures periodic along only some axes are padded with vacuum on the others.

ALomancy's own `control.in` defaults, the extra keywords you can add, and the keys
rejected at start-up (`k_grid`/`kpts`, `species_dir`, `plus_u`) are listed under
[`aims_kwargs`](../reference/configuration/high_accuracy_evaluation.md#aims_kwargs).
