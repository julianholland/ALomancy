# Validate external properties

The test-set errors show how well the model reproduces energies and forces. This page
shows how to also check properties computed *with* the model, such as the equation of
state (EOS), elastic constants and surface energies
([Add surfaces to the training set](add_surfaces.md#validate-the-model-on-surface-energies)), against reference values stored on database
structures. Every setting is described in
[External property validation settings](../reference/configuration/external_property_validation.md).

## Turn on the validation

The validation is off by default and is set under
[`general.external_property_validation`](../reference/configuration/external_property_validation.md#settings-of-the-whole-section).
For each config type you want to check, list the properties to validate on it
([`config_types`](../reference/configuration/external_property_validation.md#config_types)).
A property is either a name, which uses all of its defaults, or
`{name: {setting: value}}` to change only what you list:

```yaml
general:
  external_property_validation:
    enabled: true
    config_types:
      init_MP: [eos, {elastic_constants: {strain: 0.02}}]
      my_stuff: [{eos: {n_steps: 21}}]
```

Every structure of `init_MP` gets the EOS with default settings and elastic constants
at ±2% strain. Every structure of `my_stuff` gets the EOS on 21 points. Starting
frames of geometry optimisations and duplicates are skipped.

## Example: Pd and Pt from Materials Project, and graphite

A run on carbon and two metals. The metals come from Materials Project; the graphite
structures are your own, under the config type `my_graphite`:

```yaml
general:
  external_property_validation:
    enabled: true
    running_for: every_loop
    config_types:
      init_MP: [{eos: {recalculate: true}}, elastic_constants]
      my_graphite: [{eos: {recalculate: true, d3: true}}]
```

- **Pd and Pt (`init_MP`)**: the EOS reference is computed with your DFT before the
  first loop (about 10 single points each), and the elastic constants are compared
  with Materials Project's.
- **Graphite (`my_graphite`)**: training leaves dispersion out on purpose, so
  graphite's interlayer binding is not in the model. Two comparisons show what the
  model learnt and what it would give with dispersion added:
  - the plain model against the reference recomputed with your DFT, also without
    dispersion;
  - the model with D3 against a dispersion-corrected reference you put on the
    structures as `qoi_eos` (a `user` record whose level of theory includes D3; see
    [References](../reference/configuration/external_property_validation.md#references)).

## Find the output

After each loop, the results are in
`results/al_loop_<n>/external_property_validation/`:

- `external_property_validation_summary.json`: every model's results, the committee
  spread and the comparisons;
- `external_property_validation_comparison.csv`: one row per compared value, with
  `al_loop`, the error and the relative error;
- `plots/best/` (and `plots/best_D3/`): the best model's EOS curves and stress-strain
  fits;
- `plots/errors/qoi_error_<property>.png` and `qoi_parity_<property>.png`.

With `running_for: every_loop`,
`results/current_plots/external_property_validation/qoi_error_vs_loop_<property>.png`
follows each error across the loops. With `final`, only the last loop's plots are
made. All plots follow `general.plots`.

## When the validation runs

The validation runs as a remote job on the `structure_generation` HPC profile, with
its `max_time`. It is submitted when DFT starts, so it runs on the GPU while DFT runs,
and the loop never waits for it.

- A loop's report shows that loop's results if they have finished, or the latest ones
  that have, saying which loops are still running.
- Only the final training waits for its validation, so the last report has it.
- A failing validation is logged (`external_property_validation_failed`) and never
  stops the run.

## Read the plots

The plots below were drawn with made-up numbers by the same plotting code
(`docs/scripts/external_property_validation_demo.py`). The relative error of each EOS
quantity, per structure and reference, in one loop; colour is the reference's source,
hatching marks the model with D3, and the error bars are the committee's spread:

![EOS relative errors in one loop (made-up data)](../_static/external_property_validation/qoi_error_eos.png)

The same errors over five loops, with the committee spread as a band:

![EOS relative errors against the AL loop (made-up data)](../_static/external_property_validation/qoi_error_vs_loop_eos.png)
