---
name: al-todo
description: Add an item to ALomancy's TODO.md and ROADMAP.md (or update an existing one). Checks the item isn't already done or listed, interviews the user for evidence and the objective, recommends a release and priority, then writes a one-line TODO entry and a ROADMAP entry complete enough for a future session to do the work. Use when the user types /al-todo, e.g. "/al-todo add CASTEP as an evaluator" or "/al-todo update the multihead plot item".
argument-hint: "add <item> | update <existing item>"
---

# /al-todo

Records one piece of planned work in two places:

- `TODO.md`: one checklist line under its release, with its priority.
- `ROADMAP.md`: the full entry, written so that a future session with no memory of this
  conversation can do the work without asking the user again.

The request is in the arguments: `add <item>` (the default when no verb is given) or
`update <item>`, which adds evidence or decisions to an item that already exists.

## Rules

- **Read-only outside the two files.** Gathering evidence may read code, docs, git
  history and run directories (`~/alomancy_runs/*`, `results/`, `alomancy.log`,
  `results/events.jsonl`, reports). It never starts, restarts or resubmits a run, never
  submits anything to an HPC, and never edits a run config.
- **Never commit.** Edit `TODO.md` and `ROADMAP.md`, then offer a commit and wait for an
  explicit yes.
- **The user decides** the release and the priority. Recommend them, with the reason, and
  ask.
- **No invented evidence.** Quote errors and numbers only from what the user gave or what
  you read in a file; name the run, loop and date they come from.

## Step 1: Is it already done or listed?

Before asking anything, search for the item, using its key words and likely synonyms:

```bash
grep -n -i '<words>' TODO.md ROADMAP.md CHANGELOG.md
grep -rn -i '<words>' src/alomancy docs --include=*.py --include=*.md | head -40
git log --oneline -i --grep='<word>' | head
```

Read the matching `docs/architecture/` file (the table in `CLAUDE.md` says which).

- **Already shipped** (CHANGELOG or the code does it): show the evidence (file:line or the
  changelog entry) and ask whether something is still missing. If not, stop.
- **Already listed, or overlapping an item**: show that item and ask whether to update
  it (go to `update`), merge the new request into it, or add a separate item that
  depends on it.
- **Partly done**: the new item covers only what's left; say what exists.

## Step 2: Look up the code

Find what the work would touch, so the questions and the entry are concrete:

- the subsystem's architecture file, and the functions, classes and config keys involved;
- the existing pattern to follow (e.g. for a new evaluator, the current evaluators, the
  evaluator registry and its tests);
- the tests that cover the area;
- the project rules from `CLAUDE.md` that will apply (remote code, schema, labels,
  backend-neutral names, dependencies).

## Step 3: Interview the user

Use AskUserQuestion, at most four questions a round and two rounds where possible. Ask
only what the code can't answer, and make every question stand on its own. Cover:

- **Evidence or use case**: for a bug, the failure (exact error text, run directory,
  loop, date, how often); for a feature, who needs it and for what (a paper run,
  another group, a system).
  If the user names a run, read its logs and events yourself (read-only) and quote the
  failure, rather than asking them to paste it.
- **Objective**: what "done" looks like, restated in your words for the user to confirm
  or correct. Offer two or three concrete scopes when it's ambiguous (e.g. CASTEP single
  points only, or single points plus geometry optimisation).
- **Constraints and decisions**: interface or config-key choices the user should make
  now (key names, defaults, whether it's opt-in), and anything ruled out.
- **Release and priority**: your recommendation (Step 4) as the first option, marked
  "(Recommended)".

## Step 4: Recommend a release and priority

Releases are the `##` milestones in `ROADMAP.md`; each has a goal line. Pick the earliest
milestone whose goal the item fits, and that comes after anything the item depends on
(e.g. a new evaluator after the milestone that adds the evaluator base class).

Priority rubric:

- **P1**: corrupts or loses data, breaks running jobs, gives wrong scientific results or
  figures, or blocks the paper. The release waits for it.
- **P2**: costs compute or hands-on time in production runs, or a feature someone is
  waiting for. Planned for the release; moves to the next one if it isn't ready.
- **P3**: polish, convenience, or speculative. If there is time.

Wrong results that only show in a plot are still P1 when the figure goes in the paper.
If the item fits no milestone, recommend `Ideas` (no priority).

## Step 5: Write the entries

### TODO.md

One line under the chosen release's `##` heading, placed after the existing items of the
same priority:

```markdown
- [ ] P2 <short imperative summary, at most ~25 words>
```

### ROADMAP.md

Under the chosen release's `### P<n>` heading (create the heading if the release has
none at that priority yet, keeping P1, P2, P3 order). Use this template, leaving out a
field only when it has nothing to say:

```markdown
- **<Title, matching the TODO line>.** <One-sentence summary.> (Added <YYYY-MM-DD>.)
  - **Problem / use case:** <what goes wrong or what is needed, with the evidence:
    quoted error text, run, loop, date, numbers.>
  - **Objective:** <the behaviour once finished, from the user's point of view.>
  - **Done when:**
    - <acceptance criterion, checkable>
    - <tests to add: file and what they check; real code paths, no mock-testing>
  - **Where:** read `docs/architecture/<file>.md` first. Change `<path.py>`
    (`<function>`), ...; new files are marked, e.g. `dft/run_castep.py` (new).
  - **Constraints:** <the CLAUDE.md rules that apply, e.g. module-level remote
    function and "Remote reinstall needed" in the changelog; new config keys in the
    schema and checked at construction; backend-neutral names; docs to update.>
  - **Decided:** <choices settled with the user, with the reason.>
  - **Open questions:** <what is still undecided, and who decides.>
  - **Depends on:** <other roadmap items that must come first.>
```

Writing rules:

- Every backticked source reference must exist: `tests/test_architecture_docs.py`
  checks `ROADMAP.md` and `TODO.md`. A file the item will create is written with
  ` (new)` straight after its closing backtick, which the test skips.
- Write for a reader who has the repository but not this conversation: no "as discussed",
  no "the bug above".
- Dates are absolute (`2026-12-16`), never "yesterday" or "last week".
- Keep the user's own run names and numbers exactly as they appear in the logs.

For `update`: add the new evidence or decisions to the existing entry's fields, keep its
title, and change its release or priority only if the user agrees.

## Step 6: Check and hand over

```bash
/home/jholl/.venvs/al_install/bin/pytest -q tests/test_architecture_docs.py
git diff TODO.md ROADMAP.md
```

Fix any stale reference the test reports. Then tell the user, in a few lines: the
release and priority, what the entry says the objective is, and any open questions left
in it. End by asking whether to commit `TODO.md` and `ROADMAP.md`, as a question in its
own paragraph.
