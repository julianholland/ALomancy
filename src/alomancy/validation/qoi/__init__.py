"""Validation tests, one module per quantity of interest (registered in
alomancy.registry under "validation_test"). Each module has
``run(atoms, calc, kwargs, *, seed) -> dict`` (JSON-serialisable, no files)
and ``plot(result, out_dir) -> list[Path]``."""
