# Curate formation energies and validate the initial MACE models

This page shows how to annotate a labelled dataset with formation energies,
flag which structures are eligible for training, prepare that dataset offline,
and validate the first MACE committee on it before exploration. You need it when
you curate DFT data (for example a recovered Pd dataset) before an active-learning
run.

## Annotate structures with the `dataset_curation` policy

The optional `dataset_curation` policy annotates labelled structures and flags
eligibility across both training and test splits. It preserves the source DFT
energies and forces, the isolated-atom MACE reference, and rejected data.

For each structure it records:

- `REF_formation_energy = REF_energy - sum(N_Z * mu_Z)`
- `REF_formation_energy_per_atom`
- `REF_max_force`
- `formation_reference_id`
- `domain`
- `is_training_eligible`
- `filter_reasons`
- a policy fingerprint

`REF_max_force` is the maximum **atomic vector norm**, in eV/Angstrom. Formation
windows use eV/atom so different system sizes can be compared. The force cutoff
is exclusive; the energy-window endpoints are inclusive. Unknown domains can be
rejected explicitly. Non-finite labels and explicitly unconverged DFT are always
rejected. Absence of convergence metadata does not prove convergence.

```yaml
dataset_curation:
  reference:
    id: Pd_FCC_reference_version
    status: verified  # use estimated unless the reference has been verified
    chemical_potentials: {Pd: -5.0}  # example only; supply your DFT value
  require_known_domain: true
  default: {max_force: 10.0}
  domains:
    bulk: {formation_energy_per_atom: [-0.5, 2.0]}
    surface: {formation_energy_per_atom: [-0.5, 2.0]}
    dimer: {formation_energy_per_atom: [-0.5, 6.0]}
    trimer: {formation_energy_per_atom: [-0.5, 6.0]}
    cluster: {formation_energy_per_atom: [-0.5, 6.0]}
    isolated_atom: {max_force: 0.05}
```

These example limits are initial choices, not universal physical criteria. For
pure Pd a fixed reference shift leaves the ordering of E/N unchanged. Filtering
can remove unsuitable training examples; shifting energies alone cannot reduce
prediction errors or establish dynamical stability.

## Prepare the dataset offline

Recover the DFT labels, then prepare the dataset:

```console
$ python -m alomancy.utils.recover_dft_labels source.xyz old_run/results recovery_v1
$ python -m alomancy.utils.prepare_dataset recovery_v1/recovered.xyz init.yaml prepared_v1
```

`--config-types` names the structures to re-label (default: the picks of every AL
workflow, `high_sd random_selection novelty_selection`); the rest keep their labels.
Recovery is intended for the historical label-inheritance defect of AL picks. It
matches ordered geometries to raw DFT outputs, checks completed/converged
OUTCARs, and recovers energy and forces together. Missing or conflicting matches
go to quarantine. Other labels are retained with an explicit audit limitation.
Provenance includes source hashes and frame indices. Parentage is traced to seed
groups where available. The input file is never rewritten.

Preparation accepts an explicit reference. If it is null, it estimates Pd mu
from the minimum E/N of low-force FCC-derived `bulk_rattle` frames. This narrow
classifier checks the FCC primitive-supercell geometry; it does not assume
`init_MP` means FCC. The estimate is labelled `estimated`, with
`equilibrium_verified: false`. A relaxed FCC equation of state and matching DFT
protocol are needed for an equilibrium reference. ASE documents the
[energy-volume fitting procedure](https://ase-lib.org/examples_generated/tutorials/bulk.html).

Preparation writes:

- the annotated full archive;
- selected and rejected subsets;
- train/test files;
- a per-frame CSV;
- reference JSON;
- a manifest with file hashes;
- `resolved_init.yaml`, pointing at the selected dataset.

Existing prepared versions cannot be overwritten by the CLI. Changing the
reference or thresholds requires a new preparation version and a new results
directory; cached models must not be silently reused with a changed policy.

## Train and evaluate on the prepared dataset

Set `general.dataset_kwargs.grouped_splits: true` and
`general.dataset_kwargs.grouped_validation: true` (see [General
settings](../reference/configuration/general.md)). Identical ordered geometries and
shared `split_group` ancestry stay together; the splitter is stratified by
domain and keeps isolated atoms in training. It does not detect arbitrary
symmetry-equivalent geometries. Files imported via
[`general.start_from`](../reference/configuration/general.md#start_from) always drop the
writing run's split tags and flags (see
[Map the labels of xyz files](start_from_existing_data.md#map-the-labels-of-xyz-files)).
`general.dataset_kwargs.fixed_test: true` prevents later acquisition from expanding the held-out
test, and routes known held-out descendants to diagnostics.

`general.train_only: true` stops after the initial committee and validation
gate, before structure generation. Exported checkpoints are evaluated on fit,
common validation, and held-out test. `evaluation_metrics.json` records
per-domain metrics, units, dataset identity and checkpoint SHA256. Committee
selection uses validation force MAE and refuses missing or inconsistent
validation. Only these checkpoint evaluations are reported; MACE's own
training-log metrics are never presented as final test results. Optional
`training.quality_gate` limits must pass for every member and required domain before
exploration.

Energy MAE is in eV/atom; force MAE is over Cartesian components in
eV/Angstrom. The per-component error metric is different from the atomic-norm
curation cutoff. DFT result boundaries explicitly replace inherited REF labels
from the current DFT calculator. Imported REF labels keep precedence elsewhere.
ASE `energy` remains the current target convention; available `free_energy` is
recorded separately. VASP's
[smearing documentation](https://vasp.at/wiki/Smearing_technique) explains the
distinction between extrapolated energies and force-consistent free energies;
protocol/energy conventions must be checked before combining historical and new
datasets.

## Check the models physically

A low validation MAE is not a stability certificate. Run physical checks such
as a dimer curve, FCC E(V), and short bulk/surface dynamics, then longer checks
over the intended domain. Specialization follows successful general-model
validation.

```{warning}
ExPyRe imports remote functions by reference. Install the same ALomancy version
on the training and DFT HPC systems before submitting (`alomancy upgrade-hpc`, see
[Install ALomancy](install.md#upgrade)). Updating only the local install leaves
remote jobs running old code. MD/EZGA code does not need modification for this preparation
stage.
```
