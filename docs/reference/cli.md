# Command-line reference

Every `alomancy` command, with its options. Run `alomancy <command> --help` for the
same information in the terminal.

## Run a workflow

### `alomancy run`

```console
$ alomancy run config.yaml [--no-live]
```

Runs the workflow described by a [config](configuration/index.md). Running the same
command again after a crash or a stop continues where the run left off (see
[How ALomancy works](../explanation/how_alomancy_works.md#restarts)).

| Option | Meaning |
|---|---|
| `config` | Path to the run's YAML config. |
| `--no-live` | Don't draw the live remote-job panel in the terminal. A summary line is logged every few minutes instead. |

The same run from Python:

```python
from alomancy import ALomancy

ALomancy("config.yaml").run()
```

### `alomancy status`

```console
$ alomancy status [--watch] [--interval S]
```

Shows the remote jobs of the run in the current directory: done, running and queued
per HPC system, and when each last sent data.

| Option | Meaning |
|---|---|
| `--watch`, `-w` | Redraw until Ctrl-C. |
| `--interval S` | Seconds between redraws with `--watch` (default 5). |

### `alomancy login`

```console
$ alomancy login [hpc]
```

Logs in again to an HPC system whose ssh connection the run in the current directory
lost. Without an argument, it logs in to every HPC system that needs it. See
[Monitor and stop a run](../how-to/monitor_and_stop_a_run.md).

### `alomancy cancel`

```console
$ alomancy cancel [--yes]
```

Stops the run in the current directory, cancels its queued and running remote jobs,
and offers to delete its ExPyRe folders.

| Option | Meaning |
|---|---|
| `--yes`, `-y` | Stop and cancel without asking. Deleting folders is always asked. |

## Read the results

### `alomancy report`

```console
$ alomancy report [--loop N | --all] [--results-dir PATH] [--config PATH]
```

Writes the per-loop [report](reports.md) for an existing results directory. It opens
the run's database read-only and never changes it. While the run is still going, its
database is locked, so the command stops with an error: wait for the run to stop, or
copy the run directory (`cp -a`) and report on the copy.

| Option | Meaning |
|---|---|
| `--loop N` | The report for loop N (default: the latest loop). |
| `--all` | Reports for every completed loop. |
| `--results-dir PATH` | The `results/` directory (default `./results`). |
| `--config PATH` | The run's config (default `results/run_config.yaml`). |

### `alomancy results`

```console
$ alomancy results --replot [--no-parity] [--results-dir PATH]
```

Regenerates every plot from an existing results directory. It opens the run's
database read-only. While the run is still going, its database is locked: the parity
plots are then drawn from the prediction files, with raw energies per atom instead of
formation energies, and a warning says so.

| Option | Meaning |
|---|---|
| `--replot` | Regenerate all plots. |
| `--no-parity` | Skip the parity plots, which load every model (much faster). |
| `--results-dir PATH` | The `results/` directory (default `./results`). |

## Set up HPC systems

### `alomancy add-hpc`

An interactive wizard that adds an HPC system: it writes the ExPyRe entry and the
{term}`HPC profile`, and installs ALomancy there. See [Set up an
HPC system](../how-to/set_up_an_hpc.md).

### `alomancy list-hpc`

```console
$ alomancy list-hpc [--check-remote]
```

Lists the configured HPC systems with a summary of their settings.

| Option | Meaning |
|---|---|
| `--check-remote` | Also connect to each host over ssh and report its installed ALomancy version. |

### `alomancy upgrade-hpc`

Upgrades ALomancy on one or more configured HPC systems. Run it after upgrading
ALomancy locally when the [changelog](changelog.md) says "Remote reinstall needed".

### `alomancy setup-lammps`

```console
$ alomancy setup-lammps PROFILE
```

Checks, or helps build, LAMMPS on an HPC profile for `training.engine: "lammps"` (see
[Training settings](configuration/training.md)). `PROFILE` is a name from
`alomancy list-hpc`.

## Clean up

### `alomancy nuke`

```console
$ alomancy nuke [--expyre-dir PATH]
```

Deletes local ExPyRe job state: the job cache and unsynced stage directories. It
asks for confirmation first.

| Option | Meaning |
|---|---|
| `--expyre-dir PATH` | The ExPyRe directory to clear. The default is this run's local stage directory (wherever ExPyRe's config resolves to from the current directory), or `~/.expyre` if ExPyRe has no HPC system configured yet. |
