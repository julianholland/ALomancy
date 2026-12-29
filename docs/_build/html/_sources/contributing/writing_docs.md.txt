# Write documentation

This page covers how to write the user documentation: everything under `docs/` that
Read the Docs publishes. Its aim is that a new user can find any task or setting
within two clicks of the sidebar, and that every page reads the same way.

`docs/architecture/` is not covered here. Those are contributor notes on how each
subsystem works, read on GitHub and by coding assistants, and they keep their own
denser style. Docstrings keep their current prose style too; see
[Docstrings](#docstrings).

## Put each page in one section

The docs follow the [Diátaxis](https://diataxis.fr/) framework. Every page belongs
to exactly one section:

| Section | Purpose | The reader asks | Folder |
|---|---|---|---|
| Tutorials | Learn by doing, start to finish | "Can you show me a whole run?" | `docs/tutorials/` |
| How-to guides | Solve one specific task | "How do I use VASP?" | `docs/how-to/` |
| Reference | Every setting, command and output, accurately | "What does `force_ceiling` do?" | `docs/reference/` |
| Explanation | Background and design decisions | "Why does a restart redo nothing?" | `docs/explanation/` |

- **One topic per page.** If a page needs an H2 about a different topic, split it.
- **Don't mix types.** A how-to guide that stops to explain design links to an
  Explanation page instead. A how-to guide shows the settings it needs and links to
  the reference for the rest.
- **Every setting is described once,** on its configuration reference page
  (`docs/reference/configuration/`). Other pages link to it rather than describing
  it again.
- **Navigation stays shallow.** The root table of contents uses `:maxdepth: 2`, and
  no page is nested deeper than three levels.
- **Page titles are unique and say what the page does:** "Label structures with VASP",
  not "VASP".
- **The landing page** (`docs/index.md`) shows, without scrolling: one sentence on
  what ALomancy does, the install command, and a minimal run.
- **A new page goes in a toctree** (its section's, in `docs/index.md`), or the
  build fails.
- **A moved or renamed page gets a redirect** in `redirects` in `docs/conf.py`, so
  old links keep working.

## Writing style

### Voice and tone

- Address the reader as "you". Use "we" only when speaking for the maintainers.
- Use the present tense ("ALomancy relaxes the structure", not "will relax") and the
  active voice ("`alomancy report` rebuilds the reports", not "the reports are
  rebuilt").
- Be direct. Cut "simply", "just", "easily" and "obviously".
- Keep paragraphs short (at most four sentences), with the main point first.

### Headings

- Use sentence case: "Set up an HPC system", not "Setting Up An HPC System".
- Start task headings with an imperative verb: "Install", "Start", "Label".
- Never skip a heading level. A page has one `#` title.

### Names and terms

- The package is ALomancy in prose, and `alomancy` for the command, the import and
  the PyPI name.
- Put every config key, file name, path, environment variable, command and Python
  name in inline code: `` `general.num_of_al_loops` ``, `` `results/best_model/` ``.
- Write a config key with its full path the first time it appears on a page:
  `high_accuracy_evaluation.force_ceiling`, then `force_ceiling`.
- Define domain terms once, in the [glossary](../reference/glossary.md), and link to
  them on first use in a page.
- Use the same word for the same thing everywhere:
  - **config**: the run's YAML file (not "settings file" or "input file");
  - **HPC profile**: a named entry in `~/.alomancy/hpc_config.yaml`;
  - **loop**: one active-learning iteration (`al_loop_<n>`);
  - **trainer**, **generator**, **evaluator**: the modules a config selects with
    `training.trainer`, `structure_generation.generator` and
    `high_accuracy_evaluation.evaluator`;
  - **label**: a reference energy, force or stress (`REF_energy`, `REF_forces`,
    `REF_stresses`);
  - **config_type**: the `atoms.info["config_type"]` tag saying where a structure
    came from.

### Links

- Link text describes the destination: "see [Label structures with
  VASP](../how-to/label_with_vasp.md)", never "click here" or a bare URL.
- Link between pages with relative Markdown links to the `.md` file. Sphinx checks
  them, so a broken one fails the build.
- Link to a section with its anchor: `[Train/test split](train_test_split.md#test-ratio)`.
- Link to the API reference with roles: `` {class}`~alomancy.mlip.base.ALomancyTrainer` ``.
- Link to source files on GitHub only from contributor pages.

### Admonitions

- Use at most two per page:
  - `note`: useful but skippable;
  - `warning`: something can go wrong, or data or compute can be lost;
  - `tip`: an optional shortcut.
- Don't put essential content in an admonition; put it in the main text.
- Write them as MyST directives:

  ````markdown
  ```{warning}
  `alomancy nuke` deletes the local job state of every run on this machine.
  ```
  ````

### Lists and tables

- Use numbered lists only for steps that must happen in order.
- Use a table when comparing three or more items across the same attributes.
- List items start with a capital letter, and end with a full stop only when they're
  full sentences.

## Code examples

- **Declare the language** of every block: `yaml` for configs, `console` for shell
  sessions (with a `$` prompt), `python` for scripts, `pycon` for interactive
  sessions with `>>>`.

  ````markdown
  ```console
  $ alomancy run config.yaml
  ```
  ````

- **Configs are tested.** `tests/test_example_configs.py` builds every `yaml` block
  in the docs whose top-level keys are config sections (`general`, `initialization`,
  `training`, `structure_generation`, `high_accuracy_evaluation`). A partial block
  is applied over the complete config in
  [Run your first active-learning loop](../tutorials/first_run.md), and must
  build without warnings. So a block shows valid keys and values only, with `...`
  never standing in for a value.
- **A block that is not a run config** (an HPC profile, report output) has other
  top-level keys, and the test skips it.
- **Keep examples short.** A complete config longer than about 60 lines belongs in
  `examples/configs/`, which is also tested, and the page links to it.
- Use realistic values: real elements, real profile names such as `my_gpu_hpc`, and
  times a run would use.
- Show the expected output where there is one.

## Docstrings

Docstrings stay in the existing prose style: a summary sentence, then what the reader
needs to call the function correctly, with config keys and file names in double
backticks. They are rendered in the [API reference](../reference/api/index.rst), so
their reStructuredText markup must build without warnings.

- Refer to other objects with roles (`` :class:`ALomancyTrainer` ``) or in double
  backticks; a single-backtick `` `name` `` is a cross-reference in reST.
- A list inside a docstring needs a blank line before and after it.

## Images

- Every image has alt text that says what it shows.
- Images live in `docs/_static/`, in a folder named after the page or subsystem.
- Plots in the docs come from scripts in `docs/scripts/`, so they can be regenerated.

## Checks

Two checks keep these rules in place, and both run in CI:

| Check | Command | What it catches |
|---|---|---|
| Strict build | `sphinx-build -W --keep-going -n -b html docs docs/_build/html` | Broken links and cross-references, bad markup, pages missing from the table of contents, docstring markup errors |
| Tested configs | `pytest tests/test_example_configs.py` | Config blocks with renamed, removed or misspelt keys |

Build the docs locally before pushing a docs change:

```console
$ uv sync --extra docs --extra mace
$ uv run sphinx-build -W --keep-going -n -b html docs docs/_build/html
```

Read the Docs builds every pull request with the same settings
(`fail_on_warning: true` in `.readthedocs.yaml`).

## Checklist for a docs change

- The page is in the right section, and in its toctree.
- Headings are in sentence case and in order.
- Every setting links to its configuration reference entry rather than being
  described again.
- New terms are in the glossary.
- Images have alt text.
- A moved page has a redirect.
- The strict build and `tests/test_example_configs.py` pass.
- `CHANGELOG.md` mentions the change if users will notice it.
