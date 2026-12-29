# Monitor and stop a run

This page shows how to follow a running ALomancy run, log back in to an HPC
when its ssh connection drops, set how much the run logs, and stop the run
cleanly.

## Watch the live panels

From the end of its startup checks until it finishes, the run's terminal shows
two panels that redraw themselves:

- **ALomancy**
  - *Run Details*: the run, its workflow, the loop (with the time spent on it, counted across restarts) and the run time, and the elements.
  - *Settings*: one row per block (selector, trainer, generator, evaluator), with the HPC each runs on.
  - *Best Model*: the current best model and its errors.
- **Current task**
  - *Errors*: only shown when something is wrong, such as a lost ssh login, a failing sync or failed jobs.
  - *Status*: the current step. While HPC jobs run, it shows a bar of jobs done, running, queued and still to submit, and for each HPC its ssh state, the job counts, when data last came back (`!` when overdue) and how long the oldest job has been queued.
  - *Options*: the keys you can press.

Log lines scroll above the panels. Without a terminal (nohup, output
redirected), ALomancy logs a one-line summary every 5 minutes instead. To turn
the panels off, start the run with `--no-live`:

```console
$ alomancy run --no-live config.yaml
```

From any other terminal, `alomancy status` in the run's directory shows the same
panels; `alomancy status --watch` keeps them updating until Ctrl-C:

```console
$ alomancy status --watch
```

## Log back in when an ssh connection drops

At startup the run opens its own ssh connection to each HPC and asks for your
password/OTP once. Every later ssh call reuses that connection. If it drops (a
network blip, a laptop going to sleep), jobs don't fail: they wait. The panel
shows `login needed` for that HPC.

- In the run's terminal, press **L**, or the HPC's number when several need a login. The panels pause, your usual password/OTP prompt appears, and the run carries on.
- From another terminal on the same machine (for a run under nohup or tmux), run `alomancy login` in the run's directory, or `alomancy login <HPC>`.

An HPC that logs in with an ssh key reconnects on its own. The connections stay
open after a crash or Ctrl-C, so a restart doesn't ask again; they close when
the run finishes or with `alomancy cancel`. `ALOMANCY_OWN_SSH_MASTER=0` turns
this off and uses your own ssh config instead.

## Set how much the run logs

[`general.verbose`](../reference/configuration/general.md#verbose-and-log_file) sets
how much the terminal shows:

- `0` (default): warnings and errors only, no progress output;
- `1`: INFO, progress and high-level updates;
- `2`: DEBUG, detailed progress and intermediate steps.

All debug-level logs are always written to `general.log_file` regardless of the
`verbose` setting.

## Stop a run

Run `alomancy cancel` in the run's directory (where you ran `alomancy run`):

```console
$ alomancy cancel
```

1. It stops the run's process.
2. It cancels the run's queued and running HPC jobs, and checks with the scheduler that each one is gone. A job it can't confirm is listed with the command to cancel it by hand.
3. It offers to delete the run's ExPyRe folders: `.expyre/` locally (`config.json` is kept) and the run's folder on each HPC system it submitted jobs to (read from `results/alomancy.log`).

Restarting with `alomancy run` afterwards picks up where the run left off and
resubmits the cancelled jobs. `--yes` skips the first confirmation; deleting
folders is always asked.

```{warning}
Ctrl-C is not enough while the run waits on HPC jobs. The run keeps polling
those jobs and does not exit until they finish or its wait times out, and the
jobs stay queued.
```
