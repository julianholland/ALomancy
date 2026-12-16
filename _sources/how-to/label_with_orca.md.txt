# Label structures with ORCA

This page shows how to label molecules with ORCA, and what changes in a run when the
evaluator has no periodic boundary conditions. ORCA is a molecular code: besides DFT
it runs wavefunction methods such as MP2 and coupled cluster. Every `orca_kwargs`
setting is described in
[High-accuracy evaluation settings](../reference/configuration/high_accuracy_evaluation.md#orca_kwargs).

## Select ORCA and give its keyword line

Set [`high_accuracy_evaluation.evaluator`](../reference/configuration/high_accuracy_evaluation.md#evaluator)
to `"orca"` and give the ORCA keyword line in `orca_kwargs`:

```yaml
high_accuracy_evaluation:
  evaluator: "orca"
  max_time: "2H"
  orca_kwargs:
    orcasimpleinput: "RI-MP2 def2-TZVP def2-TZVP/C TightSCF"
    orcablocks: "%scf maxiter 300 end"   # extra % blocks (optional)
    max_num_of_atoms_correlated: 20      # default; null = no cap
  hpc:
    hpc_name: "raven"
    orca_path: "/path/to/orca/orca"      # absolute path, required
    node_info:
      ranks_per_system: 16
      ranks_per_node: 72
      threads_per_rank: 1
      max_mem_per_node: "240G"
    partitions: ["cpu"]
    pre_cmds: ["module load openmpi/4.1"]  # the OpenMPI ORCA was built with

initialization:
  # With ORCA, the periodic blocks (amorphous_kwargs, mp_kwargs,
  # molecules_in_box_kwargs) are off by default and these two are on.
  amorphous_cluster_kwargs:
    num_of_amorphous_clusters: 20
    num_of_atoms_per_cluster: 6
    density_range: [0.5, 1.0]
  molecule_cluster_kwargs:
    cluster_compositions:
      - molecules: {"CO": 1}
        density_range: [0.5, 1.0]
        num_of_molecules: 3
        num_of_structures: 5
```

`EnGrad` (forces) and `SCFConvergenceForced` are added to the keyword line when
missing.

## Use only non-periodic structures

Anything with `pbc` true on any axis raises before submission.

- Initialization therefore defaults to non-periodic structures: isolated atoms,
  dimers, trimers, molecules, amorphous clusters and clusters of molecules (see
  [`amorphous_cluster_kwargs` and `molecule_cluster_kwargs`](../reference/configuration/initialization.md#amorphous_cluster_kwargs-and-molecule_cluster_kwargs);
  `molecule_cluster_kwargs` builds clusters only when you give
  `cluster_compositions`).
- Enabling `amorphous_kwargs`, `mp_kwargs` or `molecules_in_box_kwargs` yourself
  raises, naming the replacement. `crystal_structures_kwargs` is off and can't be
  enabled.
- Starting from a database that holds periodic structures raises too.

## Set the parallelism in the ORCA input

ALomancy writes `%pal nprocs` (from `node_info.ranks_per_system`) and `%maxcore` (75%
of `max_mem_per_node` split between the processes) into the ORCA input.

- To use other values, set `orca_kwargs.nprocs` / `orca_kwargs.maxcore` (MB), or write
  a `%pal`/`%maxcore` block or a `PALn` keyword yourself. Your value wins, but must
  fit one node of the profile, or the run stops at start-up.
- ORCA is started by `orca_path` without `srun` and starts its own `mpirun`, so load
  its OpenMPI in `pre_cmds`.

## Limit post-HF methods to small structures

Post-HF methods are expensive. For correlated and multireference methods (MP2,
DLPNO-CCSD(T), double hybrids, CASSCF/NEVPT2), structures with more than
`max_num_of_atoms_correlated` atoms are dropped before submission
(`too_many_atoms_for_method`).

- Initialization blocks configured to make larger structures stop the run at
  start-up.
- Coupled-cluster and multireference forces may need numerical gradients (about
  6 × atoms energy calculations each); ALomancy warns about this at start-up.

## Set charge and spin

- The spin multiplicity is the lowest the electron count allows, the ground state for
  isolated atoms (H 2, O 3), or `atoms.info["spin_multiplicity"]`.
- The charge is `orca_kwargs.charge` (default 0) or `atoms.info["charge"]`.
