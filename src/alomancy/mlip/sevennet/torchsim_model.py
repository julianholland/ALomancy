"""A torch-sim ``ModelInterface`` for SevenNet 0.10 checkpoints
(``training.engine: torchsim`` with ``training.trainer: sevennet``).

SevenNet's own torch-sim model (``sevenn.torchsim``) needs sevenn >= 0.12.1,
which needs e3nn >= 0.5; mace-torch pins e3nn 0.4.4, and MACE on e3nn 0.5
neither loads its saved models nor trains (tested with mace-torch 0.3.17:
``e3nn/util/codegen/_mixin.py`` can't unpickle 0.4.4 models, and stage two's
deepcopy raises ``ScriptFunction cannot be pickled``). So this adapter
drives the sevenn 0.10 model the way its ASE calculator
(``sevenn.calculator.SevenNetCalculator``) does, batched:

- each system of the state becomes an ``AtomGraphData`` through sevenn's
  own ``unlabeled_atoms_to_graph`` (its neighbour list, on the CPU), so
  every system's graph is exactly the calculator's;
- the graphs are collated into one batch (``set_is_batch_data(True)``) and
  go through the model in one call;
- per-system energy, forces and stress come back, the stress with the
  calculator's sign (ASE's convention) as a 3x3 tensor.

SevenNet models are float32. Imported only when the engine is used:
torch_sim is an optional dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch_sim.models.interface import ModelInterface


class SevenNet010TorchSimModel(ModelInterface):
    """Energy, forces and stress of a batch of systems with a SevenNet
    0.10 checkpoint (``sevenn.util.model_from_checkpoint``)."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: torch.device,
        compute_stress: bool = False,
    ) -> None:
        import sevenn._keys as key
        from sevenn import util

        super().__init__()
        model, config = util.model_from_checkpoint(str(checkpoint))
        model.set_is_batch_data(True)
        self.cutoff = float(config[key.CUTOFF])
        self.type_map = config[key.TYPE_MAP]
        self._device = device
        self._dtype = torch.float32
        self._compute_forces = True
        self._compute_stress = compute_stress
        self._memory_scales_with = "n_atoms_x_density"
        self.model = model.to(device).eval()

    def forward(self, state: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
        import sevenn._keys as key
        from sevenn.atom_graph_data import AtomGraphData
        from sevenn.train.dataload import unlabeled_atoms_to_graph
        from torch_geometric.loader.dataloader import Collater

        systems = state.to_atoms()
        unknown = sorted(
            {int(z) for a in systems for z in a.numbers} - set(self.type_map)
        )
        if unknown:
            raise ValueError(
                f"SevenNet model has no element(s) with atomic number {unknown}."
            )
        graphs = [
            AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(a, self.cutoff))
            for a in systems
        ]
        batch = Collater([], follow_batch=None, exclude_keys=None)(graphs)
        batch = batch.to(self._device)
        output = self.model(batch)
        n_systems = len(systems)
        results = {
            "energy": output[key.PRED_TOTAL_ENERGY].detach().reshape(n_systems),
            "forces": output[key.PRED_FORCE].detach(),
        }
        if self._compute_stress:
            # sevenn's order xx yy zz xy yz zx; the calculator returns its
            # negative as ASE's stress.
            s = -output[key.PRED_STRESS].detach().reshape(n_systems, 6)
            xx, yy, zz, xy, yz, zx = (s[:, i] for i in range(6))
            results["stress"] = torch.stack(
                [
                    torch.stack([xx, xy, zx], dim=-1),
                    torch.stack([xy, yy, yz], dim=-1),
                    torch.stack([zx, yz, zz], dim=-1),
                ],
                dim=-2,
            )
        return results
