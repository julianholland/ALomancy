# Installation

## From PyPI (Recommended)

```bash
pip install 'alomancy[mace]'       # MACE
pip install 'alomancy[sevennet]'   # SevenNet
```

Pick one MLIP backend per environment: MACE needs e3nn 0.4.4 and SevenNet
(sevenn ≥ 0.13) needs e3nn ≥ 0.5, so they can't be installed together. For
both, make two environments. Add `torchsim` for the torch-sim engine
(`'alomancy[mace,torchsim]'`, Python ≥ 3.12). A run checks at start-up that
its `training.trainer` is installed and names the command if not.

## From Source

```bash
git clone https://github.com/julianholland/ALomancy.git
cd ALomancy
uv sync --extra mace   # .venv with alomancy (editable), MACE and the dev tools
# SevenNet, in another environment:
# UV_PROJECT_ENVIRONMENT=.venv-sevennet uv sync --extra sevennet
```

Without uv: `pip install -e '.[mace]'` (add `pytest ruff mypy pre-commit` yourself;
the dev tools are a uv dependency group, not a pip extra).

> **Upgrading:** reinstall locally (`uv sync --extra mace`, or
> `pip install -U 'alomancy[mace]'`)
> so the `alomancy-rsh` helper exists: background ssh goes through it, so a
> dropped ssh connection fails at once instead of hanging on a hidden
> password prompt. `alomancy upgrade-hpc` updates the HPC side.

## Dependencies

- Python 3.10+
- [ASE](https://wiki.fysik.dtu.dk/ase/) — Atomic Simulation Environment
- [expyre-wfl](https://github.com/libAtoms/ExPyRe) — Remote HPC job execution (pip package: expyre-wfl)
- One MLIP backend: [MACE](https://github.com/ACEsuit/mace) (extra `mace`: mace-torch, e3nn 0.4.4) or [SevenNet](https://github.com/MDIL-SNU/SevenNet) (extra `sevennet`: sevenn ≥ 0.13)
- [sage-lib](https://github.com/sage-lib/sage-lib) — Hybrid HDF5+SQLite structure database (GlobalDatabase backend)
- [mp-api](https://github.com/materialsproject/api) — Materials Project API for fetching reference structures
- numpy, polars, matplotlib, tqdm, pyyaml, pymatgen

## HPC Setup

After installing, run the interactive wizard to register your HPC system(s):

```bash
alomancy add-hpc
```

The wizard configures:
- `~/.expyre/config.json` — ExPyRe scheduler entry (Slurm, partitions, scratch directory)
- `~/.alomancy/hpc_config.yaml` — ALomancy HPC profile (venv and its `extras`, i.e. the MLIP backend installed there, DFT paths, node info)

Run it once per HPC system (or profile). See [Examples](examples.md) for a full walkthrough.

### Clearing local ExPyRe state

```bash
alomancy nuke
```

Deletes all local ExPyRe job state (job cache, unsynced stage directories) under
`~/.expyre`, leaving `config.json` untouched. Prompts for confirmation before deleting.
Useful when local ExPyRe state gets out of sync with the remote HPC system and jobs
won't resubmit cleanly.

## Materials Project API

Ensure you have a `MP_API_KEY` accessible in the local environment. You can generate your API key on their [website](https://next-gen.materialsproject.org/api)

then you can ensure it is always accessible by adding the following line to your `.bashrc`

```bash
export MP_API_KEY <your key here>
```
or if you use fish, in your `~/.config/fish/config.fish`

```fish
set -gx MP_API_KEY <your key here>
```

## Development Installation

For contributors and developers:

```bash
# Clone and install with development dependencies
git clone https://github.com/julianholland/ALomancy.git
cd ALomancy
uv sync --extra docs

# Install pre-commit hooks
uv run pre-commit install
```
