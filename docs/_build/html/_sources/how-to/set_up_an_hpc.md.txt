# Set up an HPC system

Before you write a run config, register each HPC system you'll run on with the
`alomancy add-hpc` wizard. This page walks through the wizard, shows the files it
writes, and covers clearing local job state when it gets out of sync.

## Make the HPC reachable by SSH alias

Add the HPC to `~/.ssh/config` first, so it is reachable by alias:

```text
Host raven
    HostName raven.mpcdf.mpg.de
    User jholl
```

Check it works:

```console
$ ssh raven hostname
```

## Run the wizard

After installing ALomancy, run the interactive wizard:

```console
$ alomancy add-hpc
```

The wizard configures two files:

- `~/.expyre/config.json`: the ExPyRe scheduler entry (Slurm headers, partitions,
  scratch directory);
- `~/.alomancy/hpc_config.yaml`: the ALomancy HPC profile (venv path and its
  `extras`, that is, the MLIP backend installed there, DFT binary paths, node info).

Run it once per HPC system or profile. Running `alomancy add-hpc` again adds more
profiles (such as a separate CPU profile for DFT); existing entries in both files are
preserved.

### Example walkthrough

A session registering a GPU profile on `raven` looks like this:

```console
$ alomancy add-hpc
=== ALomancy HPC Setup Wizard ===

Configures two files:
  /home/jholl/.expyre/config.json
  /home/jholl/.alomancy/hpc_config.yaml

Before continuing, make sure this HPC is reachable by SSH alias ...

--- ExPyRe System (scheduler config) ---
System name in ~/.expyre/config.json (e.g. 'raven_gpu'): raven_gpu

Available SSH hosts from ~/.ssh/config:
  1) raven
  2) draco
  3) raccoon
  Enter a number to select, or type a hostname directly.
SSH host: 1                          # picks 'raven'

GPU system? [y/N]: y

Scratch/run directory — ExPyRe will create job subdirectories here.
Use a fast scratch filesystem, not your home directory. All results
are automatically synced back to your local machine after each job.
Scratch directory path on remote, e.g. /ptmp/user/alomancy_scratch: /ptmp/jholl/alomancy_scratch

Module/setup commands — press Enter after each command.
Enter on a blank line to finish.
Examples: 'module purge'  'module load python/3.11'  'export OMP_NUM_THREADS=1'
  > module purge
  > module load cuda/12.2 python/3.11
  > export OMP_NUM_THREADS=1
  >

Partitions (at least one required):
  Partition name (e.g. 'general'): gpubig
  Cores per node for 'gpubig': 18
  Max time for 'gpubig' [24:00:00]:
  Max memory for 'gpubig', e.g. 240GB: 120GB
  Add another partition? [y/N]: n

GPU SBATCH options (press Enter to skip each):
  Constraint string, e.g. gpu:
  Gres string, e.g. gpu:a100:1: gpu:a100:1

--- ALomancy HPC Profile ---
  (This name goes in your run YAML: hpc: '<profile_name>')
Profile name [raven_gpu]:
Venv activation command, e.g. source /u/user/.venvs/alomancy/bin/activate: source /u/jholl/.venvs/alomancy/bin/activate

MLIP backend installed in this venv: mace / sevennet. They can't share one venv (mace-torch pins e3nn 0.4.4, sevenn needs e3nn >= 0.5): for both, make one profile with its own venv per backend.
MLIP backend [mace]:
Also install torch-sim (training.engine: torchsim; Python >= 3.12)? [y/N]: n
TRITON_CACHE_DIR path for GPU PyTorch JIT cache, or Enter to skip: /u/jholl/.triton_cache

Which partition(s) will this profile use? (comma-separated) [gpubig]:
Ranks per node (usually = cores per node) [18]:
Max memory per node [120GB]:

Concurrency — how many ALomancy jobs should run on this HPC at once?
ExPyRe/Slurm still queue everything submitted; this caps how many are
started (occupying a queue slot) at the same time — the next queued job
starts the instant a running one finishes.
Number of concurrent jobs you wish to have running on this hpc from alomancy [20]:

DFT code on this system? Options: qe / vasp / none
DFT code [none]:

--- Writing config files ---
  /home/jholl/.expyre/config.json  ← added 'raven_gpu'
  /home/jholl/.alomancy/hpc_config.yaml  ← added 'raven_gpu'

--- Remote Installation ---
Install alomancy on this system now? [y/N]: y
Python executable path on remote [/u/jholl/.venvs/alomancy/bin/python]:
  Running on raven: /u/jholl/.venvs/alomancy/bin/python -m pip install 'alomancy[mace]' …
  Done.

Setup complete! Use 'raven_gpu' in your run YAML:
  training:
    hpc: 'raven_gpu'
  structure_generation:
    hpc: 'raven_gpu'
  high_accuracy_evaluation:
    hpc: 'raven_gpu'
```

## Check the files the wizard writes

The wizard writes a profile like this to `~/.alomancy/hpc_config.yaml`:

```yaml
raven_gpu:
  hpc_name: raven_gpu
  gpu: true
  pre_cmds:
    - source /u/jholl/.venvs/alomancy/bin/activate
    - export TRITON_CACHE_DIR=/u/jholl/.triton_cache
  partitions:
    - gpubig
  node_info:
    ranks_per_system: 18
    ranks_per_node: 18
    threads_per_rank: 1
    max_mem_per_node: 120GB
  max_num_of_concurrent_jobs: 20
  extras: [mace]   # what the venv is installed with; [sevennet] for SevenNet
```

`max_num_of_concurrent_jobs` (default 20) caps how many ALomancy jobs are started on
this HPC at once. It is the only concurrency setting (see
[Concurrency](../reference/configuration/high_accuracy_evaluation.md#concurrency)).

And this entry to `~/.expyre/config.json`:

```json
{
  "systems": {
    "raven_gpu": {
      "host": "raven",
      "remsh_cmd": "ssh",
      "scheduler": "slurm",
      "header": [
        "#SBATCH --no-requeue",
        "#SBATCH --nodes={num_nodes}",
        "#SBATCH --cpus-per-task={num_cores}",
        "#SBATCH --gres=gpu:a100:1"
      ],
      "commands": [
        "module purge",
        "module load cuda/12.2 python/3.11",
        "export OMP_NUM_THREADS=1"
      ],
      "partitions": {
        "gpubig": {"num_cores": 18, "max_time": "24:00:00", "max_mem": "120GB"}
      },
      "rundir": "/ptmp/jholl/scratch"
    }
  }
}
```

Use the profile name as the `hpc` of each section in your config (see
[Layout of a config](../reference/configuration/index.md#layout-of-a-config)).

## MLIP backends and `extras`

`extras` says which MLIP backend the venv has: one of `mace` or `sevennet`, plus
`torchsim` if wanted.

- A run checks that its `training` and `structure_generation` profiles have its
  [trainer's](../reference/configuration/training.md#trainer) backend.
- `alomancy upgrade-hpc` installs `alomancy[<extras>]`.
- A profile written before ALomancy 1.5 has no `extras` and counts as `[mace]`.

MACE and SevenNet can't share one venv (mace-torch pins e3nn 0.4.4, sevenn needs
e3nn ≥ 0.5). To run both backends on one cluster, make two profiles, each with its
own venv.

## Add DFT paths and `pseudo_dict`

The wizard writes flat DFT keys (`pwx_path`, `pp_path`, `vasp_path`) directly into the
profile. The `pseudo_dict` (element to UPF/POTCAR mapping) must be added manually to
`~/.alomancy/hpc_config.yaml` after the wizard finishes, because it is per-element and
changes between projects. The keys each evaluator needs are shown in
[Label structures with VASP](label_with_vasp.md),
[Label structures with ORCA](label_with_orca.md) and
[Label structures with FHI-aims](label_with_fhi_aims.md).

## Clear local ExPyRe state

When local ExPyRe state gets out of sync with the remote HPC system and jobs won't
resubmit cleanly, clear it:

```console
$ alomancy nuke
```

```{warning}
`alomancy nuke` deletes all local ExPyRe job state (job cache, unsynced stage
directories) under `~/.expyre`, for every run on this machine. It leaves
`config.json` untouched, and asks for confirmation before deleting.
```
