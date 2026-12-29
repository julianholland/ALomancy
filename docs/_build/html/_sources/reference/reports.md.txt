# Loop reports

At the end of every AL loop ALomancy writes a Markdown report on how the run is
going. This page lists what a report contains, the settings that control it,
how to rebuild reports, and where each number comes from. To change the advice
a report gives, see
[Customise report suggestions](../how-to/customise_report_suggestions.md).

## Report files

```text
results/reports/
├── latest.md                 # the newest loop's report (links into al_loop_N/)
├── al_loop_0/
│   ├── report.md
│   ├── report.json           # the numbers behind the report
│   └── plots/*.png
└── al_loop_1/ ...
```

Open `latest.md` in any Markdown viewer (VS Code preview, GitHub, GitLab). The
report never stops a run: if part of it fails, that part is skipped and a
warning is logged.

## Report sections

| Section | Contents |
|---|---|
| Status | Count of issues found, by severity, and warnings logged this loop |
| Headline | Best model's test force/energy MAE, train/test size, new structures, warnings: this loop vs the previous one |
| Issues & suggestions | Each problem detected, with what to change in the config (see [Customise report suggestions](../how-to/customise_report_suggestions.md)) |
| Trends | One row per loop: test force MAE, train size, new structures, DFT returned/submitted, DFT structures still failed (by cause), GO convergence rate, new structures found redundant, warnings. Plus the MAE-vs-loop and timing plots |
| Best model | Energy and force parity of this loop's best model (train and test), plus stress (GPa) when it was trained on stress, and its relative error: signed energy % and per-atom force % (\|ΔF\|/\|F\|) against the DFT value, with the median per split. Energies with \|formation energy\| < 0.05 eV/atom and atoms with \|F\| < 0.1 eV/Å are left out. |
| Training set | Structures per `config_type`: train, test, excluded as redundant, excluded by the quality filters (with reasons). Plus the redundancy tolerance probe: structures kept against the duplicate tolerance (`char_vec_128` descriptor, Euclidean distance), with the plateaus it looks for shaded, the tolerance it chose marked and the structures removed per step (the gradient) on a second axis, from `results/<loop>/redundancy_probe.json` |
| DFT | A rocking GIF of the structures evaluated with DFT this loop (final geometries as returned, before curation; up to 6). Returned vs submitted, the structures that failed by cause (see [Why DFT structures fail](#why-dft-structures-fail)), single points vs relaxations, how many relaxations reached the force ceiling, BFGS steps vs the step budget, average DFT time per structure, largest force after DFT, DFT phase wall-clock and queue time |
| Module sections | From the configured trainer, generator and evaluator, for example MD frames per run and every MD run's temperature against step (overlaid, y-axis up to 3× the higher of the target and equilibration temperatures), the best fit's training curve, GO-step and DFT-time histograms; for EZGA, the structures generated per generation by operator (duplicates filtered on top) and the structures selected for DFT by the config_type of their seed |
| Workflow section | For example the committee's force std dev of every candidate, ranked, with the selected ones, the redundant skips and the selection cut, or the novelty tolerance |
| Warnings and events | Count per event code, and the most frequent other warnings |

Per-structure DFT step counts and wall time (`geometry_steps`, `dft_wall_time_s`
in `atoms.info`) are recorded by the remote DFT runners from this version on.
Run `alomancy upgrade-hpc` after upgrading; loops evaluated before that show
"not recorded".

## Report settings

Three keys under `general` control reports; the
[general settings](configuration/general.md) reference describes them.

```yaml
general:
  report: true                 # default; false turns reports off
  report_suggestions: null     # optional YAML overriding suggestions.yaml
  plots: true                  # false: reports are written without figures
```

## Rebuild reports

`alomancy report` rebuilds the reports of a run:

```console
$ alomancy report                        # the latest completed loop
$ alomancy report --loop 3
$ alomancy report --all
$ alomancy report --config my_run.yaml   # runs from before reports existed
```

Run it from the directory holding `results/` (or pass `--results-dir`). The
run's config is read from `results/run_config.yaml`, which every run now saves
at start-up.

## Where the numbers come from

- **The database**: composition, redundancy (`is_duplicate`), quality filters
  (`is_quality_filtered`, `quality_filter_reasons`). Flags are the database's
  current ones, so a regenerated report for an old loop counts structures from
  that loop and earlier with today's flags.
- **`results/<loop>/high_accuracy_eval_results.xyz`**: per-structure DFT data.
- **Each fit's `evaluation_metrics.json`**: model errors; the best fit is chosen
  as for MD.
- **`results/alomancy.log`**: phase timings.
- **`results/events.jsonl`**: warnings and coded events, written next to the
  log (see [The event log](#the-event-log)).

## Why DFT structures fail

Every DFT structure without a result is given one cause, from its job's error and
the calculator output files in its `ase_output_<slot>` directory:

| Cause | Meaning | Retried |
|---|---|---|
| srun | The calculator never started or was stopped by srun (`Unable to create step`, ...) | Once |
| job died | The cluster killed the job with no other recorded reason | Once |
| walltime | The job hit its time limit | No |
| SCF not converged | The electronic self-consistency didn't converge | No |
| missing forces | The calculation finished without usable forces | No |
| other | Anything else | No |

Only srun and dead jobs are retried, once, in the same loop and in a new batch: the
same input would fail the same way for the other causes. The DFT section counts the
structures still failed after that retry, and the suggestions say what to change.
Each structure's cause and error are in
`results/<loop>/high_accuracy_evaluation/failures.json`.

## The event log

`results/events.jsonl` holds one JSON object per line (`time`, `level`,
`logger`, `message`, `event`, `loop`, `phase`, `attempt`, `data`). Every
WARNING or above is recorded; INFO records only when they carry an event code.

**The report counts only what still stands.** For each step (training,
structure generation, DFT) it counts the events of that step's latest run
attempt, so a step that failed and then succeeded after a restart doesn't
report the old failures. Within that attempt, a failed job whose retry of the
same fit, MD run or structure succeeded is left out. A step finished in an
earlier attempt keeps its warnings. Event files from versions without
`phase`/`attempt` are sorted into attempts and steps from `alomancy.log`.

To make a new situation countable, log it with an event code:

```python
logger.warning(
    "Something went wrong for %s.",
    base_name,
    extra={"event": "my_event", "data": {"n": n, "total": total}},
)
```

## Module sections

A trainer, generator or evaluator adds its own section by defining
`report_section(stats, *, base_name, plots_dir, config)` returning an
`alomancy.analysis.report.Section` (title, Markdown lines, plot paths) or
`None`, and registering it as the `report_section` entry point in
`registry.py`. `plots_dir` is `None` when plots are off. A workflow adds
sections by overriding `ActiveLearningWorkflow.report_sections(stats,
plots_dir)`.
