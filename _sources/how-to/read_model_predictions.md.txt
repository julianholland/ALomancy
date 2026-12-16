# Read model predictions from the database

This page shows where each model's predicted energies and forces are stored, and how
to read them from the GlobalDatabase in Python, for example to compute your own error
metrics.

## Where the predictions come from

After each loop's training, every model is evaluated on its training, validation and
test sets on the remote node, before the job returns, whichever trainer is
configured. The predictions are written to `train_pred.xyz`, `valid_pred.xyz` and
`test_pred.xyz` in each fit directory (`results/al_loop_N/training/fit_i/`) and synced
back with the model files.

ALomancy then reads those files locally and stores the predicted energies and forces
in the GlobalDatabase (`store_model_predictions`), with no model loading or local GPU
needed. Parity plots read from the database first, fall back to the prediction files,
and never run local inference.

## Find the stored keys

The stored keys follow the pattern:

```text
model_energy_loop_{N}_fit_{i}   # predicted energy (eV, raw)
model_forces_loop_{N}_fit_{i}   # predicted forces ([[fx,fy,fz], ...], eV/Å)
model_stress_loop_{N}_fit_{i}   # predicted stress (Voigt 6, eV/Å³), when the model predicts it
```

## Read predictions in Python

```python
from alomancy.database.global_database import GlobalDatabase

db = GlobalDatabase("results/global_database")

# {"train": (e_dft, e_pred, f_dft, f_pred, s_dft, s_pred), "test": (...)},
# each a numpy array, or None if loop 0's fit 0 has no stored predictions
preds = db.get_model_predictions(loop_idx=0, fit_idx=0)

e_dft, e_pred, f_dft, f_pred, s_dft, s_pred = preds["train"]
print(f"Train energy MAE: {abs(e_dft - e_pred).mean():.4f} eV/atom")
print(f"Train force MAE: {abs(f_dft - f_pred).mean():.4f} eV/Å")
```

- Energies are per atom (eV/atom). Pass `e0`, a dict of isolated-atom energies by
  element, to get formation energies per atom instead. If a structure has an element
  missing from `e0`, the whole call falls back to raw energies per atom, and logs a
  warning.
- Forces are flattened components in eV/Å.
- Stresses are flattened Voigt components in GPa. They are empty when no structure
  has both a DFT and a model stress.
