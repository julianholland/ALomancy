# Contribute to ALomancy

Contributions are welcome: bug reports and questions on [GitHub
Issues](https://github.com/julianholland/ALomancy/issues), and pull requests for fixes,
modules and documentation. This page sets up a development environment and lists the
checks a change must pass.

## Set up a development environment

```console
$ git clone https://github.com/julianholland/ALomancy.git
$ cd ALomancy
$ uv sync --extra mace --extra docs
$ uv run pre-commit install
```

This installs ALomancy (editable), MACE, the development tools and the documentation
tools from `uv.lock`. MACE and SevenNet can't share an environment, so SevenNet work
needs its own:

```console
$ UV_PROJECT_ENVIRONMENT=.venv-sevennet uv sync --extra sevennet
```

Dependencies are locked in `uv.lock`. After changing `pyproject.toml`, run `uv lock`
and commit the updated lockfile: CI installs with `uv sync --locked`. Build the
package with `uv build` (the sdist and wheel go to `dist/`).

## Run the tests

```console
$ uv run pytest -m "unit and not slow" -n auto
$ uv run pytest -n auto
```

The first command is the fast tier the pre-commit hook runs (about 20 seconds); the
second is the full suite, as CI runs it. Every test is marked `unit` or `integration`
on the test function itself.

## Check formatting and types

```console
$ uv run ruff check src tests
$ uv run ruff format src tests
$ uv run mypy src/alomancy
```

## Build the documentation

```console
$ uv run sphinx-build -W --keep-going -n -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` to read the result. The build fails on any
warning, as it does in CI and on Read the Docs. [Write
documentation](writing_docs.md) covers how pages are organised and written.

## Learn how the code is organised

`CLAUDE.md` in the repository root is the index of the architecture notes in
`docs/architecture/`, one per subsystem. Read the matching note before changing a
subsystem. For a new MLIP backend or active-learning strategy, see [Add an MLIP
trainer](../how-to/add_an_mlip_trainer.md) and [Write a
workflow](../how-to/write_a_workflow.md).
