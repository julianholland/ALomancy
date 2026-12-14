"""Backend-free trainers for the external property validation tests: the
"model" is ASE's EMT, optionally scaled by a factor read from the model
file, so every fit of a committee gives a different, predictable bulk
modulus (B0 scales with the factor, V0 does not)."""

from pathlib import Path
from typing import ClassVar

from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from alomancy.mlip.base import ALomancyTrainer

MODEL_FILE = "scaled.model"


class EMTTrainer(ALomancyTrainer):
    NAME = "emt_epv"
    KWARGS_KEY = "emt_epv_kwargs"

    def model_path(self, fit_dir: Path) -> Path:
        return Path(fit_dir) / MODEL_FILE

    def get_calculator(self, model_path, *, device=None):
        return EMT()

    def fit(self, *args, **kwargs):  # pragma: no cover -- never trained here
        raise NotImplementedError


class ScaledEMT(Calculator):
    """EMT times *factor*; *factor* None raises on every call (a model
    that blows up)."""

    implemented_properties: ClassVar[list[str]] = [
        "energy",
        "free_energy",
        "forces",
        "stress",
    ]

    def __init__(self, factor: float | None):
        super().__init__()
        self.factor = factor

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self.factor is None:
            raise RuntimeError("model blew up")
        emt_atoms = self.atoms.copy()
        emt_atoms.calc = EMT()
        energy = self.factor * emt_atoms.get_potential_energy()
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": self.factor * emt_atoms.get_forces(),
            "stress": self.factor * emt_atoms.get_stress(),
        }


class ScaledEMTTrainer(EMTTrainer):
    """The model file holds the scale factor, or "fail"."""

    NAME = "scaled_emt"
    KWARGS_KEY = "scaled_emt_kwargs"
    devices: ClassVar[list] = []

    def get_calculator(self, model_path, *, device=None):
        type(self).devices.append(device)
        text = Path(model_path).read_text()
        return ScaledEMT(None if text == "fail" else float(text))
