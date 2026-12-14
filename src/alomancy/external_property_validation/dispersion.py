"""D3 dispersion on top of a model, for structures whose properties depend on
it (layered materials such as graphite) while training deliberately leaves
it out. Backend-neutral: torch-dftd's ASE calculator summed with the model's,
the same library MACE's own D3 option uses."""

from typing import Any

# The damping names of config.DISPERSION_DAMPINGS, as LevelOfTheory.dispersion
# writes them: a model + D3 result is compared with references whose level of
# theory includes a dispersion correction.
DISPERSION_LABELS = {
    "zero": "D3(0)",
    "bj": "D3(BJ)",
    "zerom": "D3M(0)",
    "bjm": "D3M(BJ)",
}

#: Suffix of a model label whose results include D3 ("best+D3").
D3_SUFFIX = "+D3"


def with_d3(calc: Any, dispersion: dict, device: str) -> Any:
    """*calc* plus D3 (*dispersion*: the resolved dispersion block: damping,
    xc, cutoff in Angstrom). Energies, forces and stresses are summed."""
    import torch
    from ase.calculators.mixing import SumCalculator
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

    d3 = TorchDFTD3Calculator(
        device=device,
        damping=dispersion["damping"],
        xc=dispersion["xc"],
        cutoff=float(dispersion["cutoff"]),
        dtype=torch.float64,
    )
    return SumCalculator([calc, d3])
