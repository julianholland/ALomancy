# External property validation

`src/alomancy/external_property_validation/`: quantities of interest (QoIs) computed with the trained model on database structures, compared with reference values stored on those structures. This is separate from the internal validation of energies and forces on the validation and test splits. User-facing description: `docs/examples.md`, "External Property Validation".

## Configuration (`external_property_validation/config.py`)

The section is `general.external_property_validation`, not a top-level section.
- **Layout:** `config_types` maps each config_type to its properties (the QoIs): a list of names or one-key `{name: {setting: value}}` dicts, or a mapping `{name: settings}`. Everything about one config_type is in one place.
- `resolve_external_property_validation_config` fills in `EXTERNAL_PROPERTY_VALIDATION_DEFAULTS` (`relaxation` and `d3_settings` merged one level down) and turns `config_types` into `{config_type: {property: settings}}`. Each property's settings are its `TEST_DEFAULTS` plus `PROPERTY_OPTIONS`, updated with the user's:
  - `recalculate` (default false): compute this property's reference with the run's evaluator;
  - `d3` (default false): also run the property with D3 added to the model (`d3_settings`: damping, xc, cutoff).
  - Malformed entries are kept as they are, for the validation to report.
- Helpers for the rest of the package: `properties_for(cfg, config_type)`, `recalculate_pairs(cfg)`, `config_types_with(cfg, property)`.
- `validate_external_property_validation_config` runs in `ActiveLearningWorkflow.__init__`, and only when `enabled`. Errors name the exact place (`config_types.init_MP.eos.n_steps`). It raises for an unknown property or key, a property listed twice, a config_type with no property, and the keys of the earlier layout (`test`, `recalculate`, `dispersion`), saying where their setting went.
- torch-dftd is a regular dependency (pure Python, needs only ase and pymatgen), so `d3` needs no install check.
- The workflow additionally raises for `recalculate: true` without a `high_accuracy_evaluation` section.
- Schema: `configs/schema.py` nests the block under `general`. `config_types` is open, because its keys are the user's config_types; the section's own validation checks their contents.

## QoI modules (`external_property_validation/qoi/`)

One module per QoI, registered under `external_property_qoi` in `registry.py`. The required entry points are listed in `qoi/__init__.py`:
- `run(atoms, calc, kwargs, *, seed, relaxation)`;
- `plot`;
- `reference_frames`;
- `fit_reference`;
- `COMPARED_KEYS`.

Optional, registered per QoI (`_QOI_OPTIONAL` in `registry.py`): `existing_points` and `min_reference_points`, for a QoI that can reuse labelled frames already in the database (only `eos`).

To add a QoI: write the module, register it, and add its defaults to `TEST_DEFAULTS` and its checks to `_check_test_kwargs`. A QoI's settings never use the names in `PROPERTY_OPTIONS`. `test_config.py` checks that `TEST_DEFAULTS` and the registry agree.

- `qoi/eos.py` computes E(V) at a fixed cell shape, per atom, and fits it with ASE (V0, B0, B'). It can also refit on random volume windows.
- `qoi/elastic_constants.py`:
  - C is the slope of stress against each Voigt strain. With `relax_ions`, the ions relax at fixed cell at each strain, using the validation's `relaxation` block.
  - It also gives the Voigt/Reuss/Hill moduli and the Mandel eigenvalues (`elastic_eigenvalues_GPa`).
  - Cij depend on how the cell is oriented, while the moduli and eigenvalues don't. `invariants_from_tensor` reduces a tensor from another frame (Materials Project's IEEE frame) to those.
- **Offset grid:** `reference_frames` labels the reference on `offset_grid`: the midpoints of the model's grid, extended by half a step at each end. So a DFT frame that goes to training is never a point the model is validated on.
  - The frames are not rattled. A 0.01 Å rattle moved the fitted V0 by 0.2 % (energy noise of the same order as the E(V) curvature).

## References (`external_property_validation/references.py`, `structures.py`)

- `atoms.info["qoi_<name>"]` is a list of records. Each record holds the QoI's result keys plus `source` (`mp`/`dft`/`user`), `level_of_theory` (a dict) and `level_of_theory_id`.
- Values are plain lists and dicts: the GlobalDatabase drops numpy arrays (`database.md`), and extxyz stores lists of dicts as `_JSON`.
- `normalise_records` accepts a dict, a JSON string or a list. A record with no `source` is a `user` record.
- `comparable_records` decides which records the model is compared with:
  - the plain model is compared with records whose `dispersion` is `none` or unstated (`dispersion_unspecified` in the comparison);
  - model + D3 is compared with records that include dispersion.
- `upsert_record` replaces the record with the same `(source, level_of_theory_id)`.
- `validation_structures(db, config_types)`: every structure of those config_types, except `geometry_initial` frames and `is_duplicate`. Each is named `<formula>_<config_type>_<global_db_id>` (`info["validation_name"]`).
- **Materials Project:**
  - `initialize/mp_interface.py` keeps `info["mp_id"]`.
  - `attach_mp_references` (called from `prepare_run`) stores MP elasticity records on validated structures that have an `mp_id` and no MP record yet (`MP_FETCHERS`).
  - The level of theory is `MP_LEVEL_OF_THEORY` (VASP PBE, no dispersion; the rest unspecified).
  - MP's `materials.eos` endpoint is not served (checked 2026-12), and phonon DOS exist for few materials. So EOS references come only from `recalculate: true` or the user.
  - Without `MP_API_KEY` nothing is fetched (`external_property_validation_mp_skipped`).

## DFT references (`external_property_validation/reference_dft.py`)

`ActiveLearningWorkflow._prepare_qoi_references` runs at every start (end of `prepare_run`, before curation) and does the following.
- `pending_requests` builds one request per structure × property with `recalculate: true`, using that config_type's settings, and skips any whose record already carries the same `request_id`.
  - The `request_id` is a hash of the QoI, its settings (without `recalculate`/`d3`, which don't change the reference), the structure's `geometry_digest`, `general.seed` and the evaluator's level-of-theory id. So restarts cost nothing, and changing a setting or the evaluator recomputes the reference.
- `_compute_qoi_references` sends every pending frame in one `high_accuracy_evaluation` call, under `results/qoi_reference_<digest>/`:
  - `allow_relaxation=True`, because elastic frames with `relax_ions` are fixed-cell geometry optimisations at `reference_fmax`;
  - it is the existing remote path, so no new remote function and no reinstall.
- The labelled frames and their GO starting frames are added as `split="train"` (config_type `qoi_<name>`, `qoi_parent_id`, `qoi_request_id`).
- Only then are the fitted records (`fit_requests`) written onto the parents with `set_metadata_bulk`. A crash in between recomputes from the cached DFT rather than leaving a reference whose frames never reached training.
- A request short of frames gets no record (`external_property_validation_reference_failed`).

### Reusing stretch/compress frames (`external_property_validation/existing_data.py`)

- Stretch/compress frames are isotropic scalings of a target structure, so they are points on its E(V) curve. Nothing beyond B follows from them for C, so only `eos` reuses them.
- **Link to the parent:** `create_initialization_atoms_list` stamps `parent_dft_input_digest` (`dft_input_digest` of the target) on each stretch frame. The orchestrator stamps the same digest on the target's DFT result without changing its geometry first, so the two match.
  - Frames from older runs have no link. `same_structure_scaled` matches them geometrically: same symbols in order, same cell up to scale, fractional positions within 0.3 Å on the parent's cell (minimum image), which tolerates the parent's ionic relaxation.
  - A frame matching two parents is skipped (`external_property_validation_stretch_ambiguous`).
- `stretch_frames_by_parent` keeps only frames labelled at the evaluator's level of theory (`stored_identity_id`). The parent counts only on the same condition.
- `eos.existing_points` keeps the parent and the frames whose V/V_parent lies in `volume_range`. With at least `MIN_REFERENCE_POINTS` (5) of them the request has no frames, so no DFT, and the fit uses them alone. With fewer, the offset grid is labelled and fitted together with them.
- The reused frames' input digests are part of the `request_id`, so new stretch data makes a new reference. The DFT directory is named by a digest of the frames actually sent and the level of theory, so it is reused whatever else changes.
- Records carry `n_frames` (newly labelled) and `n_existing_frames` (reused). Reused frames are never added to the database again.
- If the parent's GO moved its atoms noticeably, the unrelaxed stretch frames sit slightly above its curve. For symmetric crystals nothing moves.

## Running it (`external_property_validation/runner.py`, `models.py`, `relaxation.py`, `dispersion.py`)

- `ActiveLearningWorkflow.validate_external_properties(ctx)` is called from `finish_loop` (when `running_for: every_loop`) and from `finish_final_training` (always).
- It is `@phase("external_property_validation")`, and restart loads the summary.
- An exception is logged (`external_property_validation_failed`), never raised, and leaves the phase undone.
- `run_external_property_validation` does no DB access and submits nothing; the models run locally on `device`:
  - `validation_models` gives the best model plus, with `committee_uncertainty`, every fit of its loop;
  - `relax_structure` relaxes cell and ions with `FixSymmetry`;
  - each property listed for the structure's config_type is run with that config_type's settings, plus a `+D3` run (`with_d3`: a torch-dftd `SumCalculator`) of the properties with `d3: true`;
  - `_aggregate` gives the committee mean/std per variant;
  - `compare` checks the best model against each comparable record.
- It writes `external_property_validation_summary.json`, `external_property_validation_comparison.csv` (polars; `al_loop`, `relative_error` and one row per compared value) and, with `plots` (`general.plots`), `plots/<variant>/` and `plots/errors/`.

## Error plots (`external_property_validation/plots.py`)

- `plot_errors` (called by the runner, every run): per test, `qoi_error_<test>.png` (relative error per structure and reference, coloured by source, hatched for `+D3`, committee std as error bars) and `qoi_parity_<test>.png`. Scalar keys only; the eigenvalue elements stay in the CSV.
- `plot_errors_across_loops` (called by the workflow after each run): reads every loop's CSV (`read_comparisons_across_loops`) and draws `qoi_error_vs_loop_<test>.png` in `results/current_plots/external_property_validation/`, once two loops have results.
- A failing plot logs `external_property_validation_plot_failed` and never fails the validation.
- The demo plots in `docs/examples.md` (`docs/_static/external_property_validation/`) come from `docs/scripts/external_property_validation_demo.py`: made-up numbers through `comparison_table` and these functions. Run it again after changing the plots.
- A structure, model or test that fails is recorded and the rest carry on.

## Tests

`tests/external_property_validation_tests/`.
- EMT stands in for both the model (`_trainers.py`: a backend-free trainer and an EMT scaled per fit) and DFT. `test_workflow.py` replaces the remote orchestrator with an in-process EMT labeller that stamps a level of theory.
- `test_references.py::test_live_mp_elasticity_for_diamond_and_pd` queries Materials Project (`integration`, skipped without `MP_API_KEY`).
- The `+D3` tests use real torch-dftd and are `slow`.
