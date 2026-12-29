# Install ALomancy

Install ALomancy on the machine you run it from, with one MLIP backend. Installing
it on your HPC systems is done by `alomancy add-hpc` (see [Set up an HPC
system](set_up_an_hpc.md)).

## Install from PyPI

ALomancy needs Python 3.10 or later. Install it with the MLIP backend you'll train:

```console
$ pip install 'alomancy[mace]'
```

or

```console
$ pip install 'alomancy[sevennet]'
```

MACE and SevenNet can't share an environment: MACE needs e3nn 0.4.4 and SevenNet
(sevenn 0.13 or later) needs e3nn 0.5 or later. To use both, make one environment
for each. A run checks at start-up that its `training.trainer` is installed, and
names the install command if not.

To run trained models with torch-sim (`training.engine: "torchsim"`), add the
`torchsim` extra. It needs Python 3.12 or later:

```console
$ pip install 'alomancy[mace,torchsim]'
```

## Set your Materials Project API key

The default starting dataset includes structures from the Materials Project, which
needs an API key. Create one on the [Materials Project API
page](https://next-gen.materialsproject.org/api), then make it available in every
shell. In bash, add this line to your `~/.bashrc`:

```bash
export MP_API_KEY="<your key>"
```

In fish, add this line to `~/.config/fish/config.fish`:

```fish
set -gx MP_API_KEY "<your key>"
```

## Install from source

```console
$ git clone https://github.com/julianholland/ALomancy.git
$ cd ALomancy
$ uv sync --extra mace
```

This makes a `.venv` with ALomancy (editable), MACE and the development tools. For
SevenNet, use a second environment:

```console
$ UV_PROJECT_ENVIRONMENT=.venv-sevennet uv sync --extra sevennet
```

Without uv, run `pip install -e '.[mace]'`, and install `pytest`, `ruff`, `mypy` and
`pre-commit` yourself: the development tools are a uv dependency group, not a pip
extra. For the full development setup, see [Contributing](../contributing/index.md).

## Upgrade

Upgrade the local install with `pip install -U 'alomancy[mace]'` (or
`uv sync --extra mace` in a source checkout). Reinstalling also installs the
`alomancy-rsh` helper, which background ssh connections go through, so that a
dropped connection fails at once instead of hanging on a hidden password prompt.

Then upgrade the HPC side:

```console
$ alomancy upgrade-hpc
```

The [changelog](../reference/changelog.md) says "Remote reinstall needed" when a
release changes code that runs on the HPC system. A run whose HPC install is out of
date fails when its jobs start.

## Dependencies

ALomancy installs these with it:

- [ASE](https://ase-lib.org/), the Atomic Simulation Environment;
- [expyre-wfl](https://github.com/libAtoms/ExPyRe), for remote job execution;
- one MLIP backend: [MACE](https://github.com/ACEsuit/mace) (extra `mace`:
  mace-torch, e3nn 0.4.4) or [SevenNet](https://github.com/MDIL-SNU/SevenNet) (extra
  `sevennet`: sevenn 0.13 or later);
- [sage-lib](https://github.com/sage-lib/sage-lib), the HDF5 and SQLite structure
  database behind the global database;
- [mp-api](https://github.com/materialsproject/api), for Materials Project
  structures;
- numpy, polars, matplotlib, tqdm, pyyaml and pymatgen.
