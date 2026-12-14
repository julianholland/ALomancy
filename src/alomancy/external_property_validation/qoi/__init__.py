"""External property validation tests, one module per quantity of interest
(registered in alomancy.registry under "external_property_qoi"). Each
module has:

- ``run(atoms, calc, kwargs, *, seed, relaxation) -> dict``: the QoI of a
  structure already relaxed with *calc* (JSON-serialisable, no files);
- ``plot(result, out_dir) -> list[Path]``;
- ``reference_frames(atoms, kwargs, *, seed) -> list[Atoms]``: the
  structures to label with DFT for a reference value, on a grid offset
  from the one ``run`` evaluates the model on (``offset_grid``), so the
  training set never holds a frame the model is validated on. They are
  not rattled: random displacements put noise of the same order as the
  property into a smooth E(V) or stress-strain curve;
- ``fit_reference(frames, kwargs) -> dict``: the reference value from the
  labelled frames, reduced exactly as ``run`` reduces the model's;
- ``COMPARED_KEYS``: the result keys a reference is compared on.

Optional (registered as ``existing_points`` and ``min_reference_points``):

- ``MIN_REFERENCE_POINTS``: the fewest labelled frames fit_reference needs;
- ``existing_points(parent, candidates, kwargs) -> list[Atoms]``: labelled
  frames already in the database (the parent, its stretch/compress frames;
  existing_data.py) that ``fit_reference`` can use alongside its own. With
  enough of them no DFT is run for that structure. They are in training
  already, so they may sit on the model's grid.
"""

import numpy as np

# atoms.info key of a reference frame (one point of a QoI's grid).
FRAME_QOI_KEY = "qoi_name"


def model_grid(lo: float, hi: float, n: int) -> np.ndarray:
    """The n points ``run`` evaluates the model on."""
    return np.linspace(lo, hi, n)


def offset_grid(lo: float, hi: float, n: int) -> np.ndarray:
    """The n + 1 points the reference is labelled on: the midpoints of the
    model grid, extended by half a step at each end. Symmetric about the
    model grid's centre and never on one of its points."""
    grid = model_grid(lo, hi, n)
    half = (grid[1] - grid[0]) / 2
    return np.linspace(lo - half, hi + half, n + 1)
