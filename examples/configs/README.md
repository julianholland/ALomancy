# Example configs

Complete configs for the main ways to run ALomancy. Each one is checked by
`tests/test_example_configs.py`: it must build its workflow and resolve
every module's settings without warnings, so these stay valid as the code
changes.

| Config | Workflow | Trainer | Generator | Evaluator | Start |
|---|---|---|---|---|---|
| `committee_mace_cold_start.yaml` | committee uncertainty | MACE | MD | QE | cold start |
| `committee_sevennet.yaml` | committee uncertainty | SevenNet | MD (NPT) | QE | `start_from.xyz` |
| `random_selection_baseline.yaml` | random selection (baseline) | MACE | MD | QE | cold start |
| `novelty_selection_from_database.yaml` | novelty selection | MACE | EZGA | VASP | `start_from.database` |
| `committee_mace_ezga_hise.yaml` | committee uncertainty | MACE | EZGA with HiSE and an MD burst (walkthrough: `docs/tutorials/explore_with_ezga.md`) | QE | cold start |
| `committee_mace_ezga_surface_adsorbates.yaml` | committee uncertainty | MACE | EZGA adding bromobenzene to Pd slabs (walkthrough: `docs/tutorials/molecules_on_surfaces.md`; local demo: `examples/surface_adsorbates/pd_bromobenzene.py`) | QE | cold start, Materials Project + surfaces |
| `finetune_mace_foundation.yaml` | committee uncertainty | MACE, fine-tuned from MACE-MP medium | MD | QE | cold start |
| `committee_mace_lammps.yaml` | committee uncertainty | MACE | MD (NPT) in LAMMPS (`training.engine: lammps`; run `alomancy setup-lammps` first) | QE | cold start |

The `hpc` values name profiles in `~/.alomancy/hpc_config.yaml`; create
yours with `alomancy add-hpc` and change the names to match. Then:

```bash
alomancy run committee_mace_cold_start.yaml
```

Any setting not shown uses its default. The [configuration
reference](https://alomancy.readthedocs.io/en/latest/reference/configuration/index.html)
describes every section, and [Start from existing
data](https://alomancy.readthedocs.io/en/latest/how-to/start_from_existing_data.html)
the `start_from` modes.
