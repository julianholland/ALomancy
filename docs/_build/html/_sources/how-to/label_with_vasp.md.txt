# Label structures with VASP

This page shows how to switch a run's DFT labels from Quantum Espresso to VASP, and
what the VASP profile needs. Every setting used here is described in
[High-accuracy evaluation settings](../reference/configuration/high_accuracy_evaluation.md).

## Select VASP and give its paths

Set [`high_accuracy_evaluation.evaluator`](../reference/configuration/high_accuracy_evaluation.md#evaluator)
to `"vasp"` and replace the QE-specific HPC keys with VASP's:

```yaml
high_accuracy_evaluation:
  evaluator: "vasp"
  max_time: "30m"
  vasp_kwargs:                # INCAR overrides (optional)
    encut: 600
    ediff: 1.0e-7
  hpc:
    hpc_name: "raven"
    vasp_path: "/path/to/vasp_std"
    pp_path: "/path/to/potpaw_PBE"  # sets VASP_PP_PATH before each calculation
    pseudo_dict:              # element → POTCAR suffix
      H: ""
      O: "_GW"
    node_info:
      ranks_per_system: 72
      ranks_per_node: 36
      threads_per_rank: 1
      max_mem_per_node: "90G"
    max_num_of_concurrent_jobs: 20   # jobs started at once on this HPC (default 20)
    partitions: ["cpu"]
    pre_cmds: ["module load vasp"]
```

The HPC keys:

- `vasp_path`: the VASP executable;
- `pp_path`: where the POTCAR files are (below);
- `pseudo_dict`: element to POTCAR suffix, such as `"_GW"`; `""` uses the unsuffixed
  POTCAR.

The same keys can go in a named HPC profile instead (see
[Set up an HPC system](set_up_an_hpc.md#add-dft-paths-and-pseudo_dict)).

## Point `pp_path` at the POTCAR directory

ASE's `Vasp` calculator finds POTCAR files through the `VASP_PP_PATH` environment
variable, not a constructor argument. `create_vasp_calc_object` sets
`os.environ["VASP_PP_PATH"] = hpc["pp_path"]` before building the calculator.

So `pp_path` must point at the directory *containing* `potpaw_PBE` (or `potpaw_LDA`),
matching what `module load vasp` would otherwise export. Elements without a
`pseudo_dict` entry fall back to the default (unsuffixed) POTCAR under that path. If
that directory doesn't carry a given element (such as `Pd`), VASP fails with
`No pseudopotential for <element>!`.

## Set the k-point density

ALomancy builds each structure's k-point grid and writes KPOINTS, so VASP ignores an
INCAR `KSPACING`. Set
[`vasp_kwargs.kspacing`](../reference/configuration/high_accuracy_evaluation.md#vasp_kwargs)
(Å⁻¹, as VASP's KSPACING; default 0.15) to change the density, and `kgamma: true` for
Γ-centred grids; ALomancy applies them.

- `kpts` raises: one grid can't fit cells of different sizes.
- Non-periodic axes (slabs, molecules, isolated atoms) get one k-point, even though
  VASP pads them with vacuum.
- QE takes `qe_kwargs.k_spacing` the same way.

## Switch back to Quantum Espresso

QE configs work unchanged: `evaluator: "qe"` is the default and can be omitted.

A complete run with VASP labels is in
[Train a single bulk metal from a cold start](../tutorials/bulk_metal_cold_start.md).
