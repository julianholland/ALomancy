# Customise report suggestions

Each [loop report](../reference/reports.md) lists the problems it detects, with
what to change in the config. This page shows how to change when a problem is
reported and what the report says about it, and how to add a new check.

## How detection works

Detection is split in two so the advice can be tuned without touching code:

- **Triggers** (`src/alomancy/analysis/report/triggers.py`) measure something
  about the loop, for example the fraction of geometry optimisations that hit
  the step budget. They change rarely.
- **Suggestions** (`src/alomancy/analysis/report/suggestions.yaml`) say when a
  trigger counts as a problem and what to do about it:

```yaml
go_not_converged:
  threshold: 0.10          # fires when the measured value is >= this
  severity: warning        # info | warning | error
  suggestion: >-
    {n}/{total} geometry optimisations ({value:.0%}) stopped at the step
    budget ({max_steps} steps). Raise
    high_accuracy_evaluation.max_num_of_relax_steps ...
```

`{value}` and every other number the trigger reports can be used in the text,
with Python format specs (`{value:.0%}`, `{mean_steps:.0f}`).

## Override suggestions for one project

To change the wording or thresholds without editing the package, write a YAML
file with only the entries you want to change and point
[`general.report_suggestions`](../reference/configuration/general.md#report-and-report_suggestions) at it.
Its entries replace the packaged ones one key at a time, so this is enough to
raise one threshold:

```yaml
go_not_converged:
  threshold: 0.25
```

Mistakes never break the report: an entry naming an unknown trigger, a trigger
with no entry, or a `{name}` the trigger doesn't provide are listed under
"Suggestions file notes" in the report and logged.

## Current triggers

| Trigger | Measures |
|---|---|
| `go_not_converged` | Geometry optimisations that stopped at the step budget / all GO |
| `go_steps_near_budget` | Mean BFGS steps / step budget |
| `new_structures_force_filtered` | New structures excluded by `train_filter.max_force` / new structures |
| `short_bond_excluded` | Structures dropped for a bond < 0.5 Å / structures checked |
| `md_runs_no_steps` | MD runs that never took a step / runs |
| `remote_jobs_failed` | Remote jobs failed or died / jobs started |
| `fewer_candidates` | Shortfall of selected structures against `general.num_of_structures_per_loop` |
| `selection_redundant_shortfall` | Shortfall of non-redundant candidates against the structures requested this loop |
| `few_candidates_generated` | Shortfall of generated candidates against twice `general.num_of_structures_per_loop` |
| `redundancy_removed_new` | This loop's new structures flagged redundant / new |
| `queue_dominated` | Largest share of a phase's time spent queued |
| `fit_retries` | Model fits retried / fits |
| `overfitting` | Best model's test force MAE / train force MAE |
| `dft_partial_failure` | Structures sent to DFT with no result / submitted |
| `dft_scf_failures` | DFT structures whose SCF didn't converge / structures submitted |
| `dft_walltime_failures` | DFT structures killed at the time limit / structures submitted |
| `dft_srun_failures` | DFT structures failed by srun or a dead job, retry included / structures submitted |

## Add a trigger

1. Add a function to `triggers.py`:

   ```python
   @trigger("my_trigger")
   def my_trigger(stats: dict) -> dict | None:
       ...  # read stats (see report.json for its layout)
       return {"value": fraction, "n": n, "total": total}  # or None if not applicable
   ```

2. Add a `my_trigger:` entry to `suggestions.yaml`.

A test checks that every trigger has an entry and every entry a trigger.
