# ALomancy roadmap

Current release: **v1.5.0** (2026-12-14). What shipped, release by release, is in
[CHANGELOG.md](CHANGELOG.md); the one-line checklist is in [TODO.md](TODO.md).

Order of the work: the paper runs first, then reliable production runs, then plots and
setup for other groups, then the module refactor and DFT setup, then new scientific
scope. Within a release:

- **P1**: the release waits for it.
- **P2**: planned for the release; moves to the next one if it isn't ready.
- **P3**: if there is time.

Add or update items with `/al-todo` (`.claude/skills/al-todo/SKILL.md`), which writes each
entry to a fixed template: problem, objective, done when, where, constraints, decisions,
open questions, dependencies. `/publish` removes shipped items and carries open ones
forward at each release.

## 1.6 — paper runs and production reliability

Goal: the ALomancy_paper runs produce correct results and figures, and long HPC runs
don't need babysitting.

### P1

- **Remote external property validation.** Implemented on branch 106, not committed yet.
  The validation runs as a remote job on structure_generation's profile, submitted
  when DFT starts. The loop never waits for it, and the report shows the latest
  finished results. Still to do: a real run with `running_for: every_loop`, checking
  the loop goes on into DFT while the job is queued.
- **Multihead MACE training plot.** The per-epoch training plot
  (`training_mae_al_loop_<n>.png`) is wrong for multihead MACE fits.
  - Cause: `_parse_training_jsonl` (`analysis/mlip_plots.py`) ignores the `head` field
    of MACE's `*_train.txt` eval records. With `multiheads_finetuning` there are two
    records per epoch (`pt_head`, `Default`), so one line zig-zags between the heads
    every epoch (it looks like bars). The y-limit is set by the small `pt_head`
    values, which cuts `Default` off the top.
  - Seen in ALomancy_paper all_c_omat loop 3 (the first OMAT-0 replay loop,
    2026-12-16). The visible rising curve was `pt_head` drifting from the foundation
    model (F 8 → 29 meV/Å), while `Default` fell from 284 to 163 meV/Å.
  - Fix:
    - plot `Default` (the trained head) as the training curve, and `pt_head` as its own
      panel or a dashed line (its drift is worth tracking);
    - check the other readers of `*_train.txt` for the same assumption: the best-model
      training curve in the report, and `_parse_used_epoch`;
    - test with a two-head `*_train.txt`.
- **AL picks hardcoded as `"high_sd"`.**
  - `selectable_configs` implicitly adds only `"high_sd"` (`utils/seed_selection.py`,
    `structure_generation/select_initial_structures.py`). So once `selectable_configs`
    is set, `random_selection` and `novelty_selection` picks (their
    `NEW_STRUCTURE_CONFIG_TYPE`) never re-enter the seed pool for MD or EZGA.
  - Fix: pass the workflow's `NEW_STRUCTURE_CONFIG_TYPE` instead.
  - `utils/recover_dft_labels.py` has the same problem: only `"high_sd"` structures are
    matched and recovered.
  - Correct the docs: "Structures picked in earlier loops are always eligible" in the
    Seeds section of `docs/ezga.md`, and the `seed_selection.py` docstring.
  - Add a test with a random and a novelty workflow.
- **viper_omat/ezga_committee loop 0 (ALomancy_paper).** It took its EZGA candidates
  from 406 of its 484 offspring (stale WAL, #99). Decide whether to redo the loop for
  the paper.
- **Documentation rework for accessibility and navigation.** Restructure and restyle the
  user docs following an ALomancy-adapted version of `DOC_STYLE_GUIDE.md`, and make the
  README a short front door to Read the Docs. (Added 2026-12-16.)
  - **Problem / use case:**
    - From the README, the only quick way to the documentation is the "docs passing"
      badge. The README is 341 lines and reads like the docs itself. Its
      "Documentation" link list sits near the bottom (README `## Documentation`).
    - On the docs site, the landing page (`docs/index.md`) has no install command and
      no example.
    - `docs/examples.md` is one 1013-line page mixing HPC setup, the configuration
      reference and how-tos for VASP, ORCA, FHI-aims, fine-tuning, filtering and
      validation.
    - `docs/dataset_curation.md` isn't in the table of contents.
    - `docs/usage.rst` is a stub.
  - **Objective:** a new user reaches the documentation from the README in one obvious
    click, and finds any task or configuration key on the docs site within two clicks
    of the sidebar. Every page has one purpose and reads the same way.
  - **Done when:**
    - **Style guide.** `DOC_STYLE_GUIDE.md` (an untracked generic template in the repo
      root, 2026-12-16) is adapted to ALomancy and published as a "Writing
      documentation" page, `docs/contributing/writing_docs.md` (new) or under
      `docs/contributing.md`. Then the root file is removed. Adaptations:
      - MyST Markdown, not reST;
      - the existing prose docstrings are kept, not converted to NumPy style (no
        docstring rewrite in this item);
      - ALomancy's terms: "config" for the YAML, "HPC profile", "loop", "evaluator",
        "trainer", "generator", the `REF_*` labels;
      - its examples are ALomancy configs and commands;
      - the checks are only those listed below.
      - `CLAUDE.md` points to the published page for writing user docs.
    - **Diátaxis folders.** Pages move into `docs/tutorials/`, `docs/how-to/`,
      `docs/reference/` and `docs/explanation/` (all new).
      - `docs/examples.md` is split into a configuration reference (one page per config
        section: general, initialization, training, structure_generation,
        high_accuracy_evaluation, external_property_validation, HPC profiles) and
        how-to pages (set up an HPC with `alomancy add-hpc`; use VASP, ORCA or
        FHI-aims; fine-tune a foundation model; start from existing data; filter the
        training and test sets; validate external properties; read model predictions
        from the database).
      - The other pages are sorted into these sections the same way:
        - `quickstart.md`: tutorial;
        - `installation.md` and `starting_a_run.md`: how-to;
        - `ezga.md`: how-to;
        - `reports.md`: reference;
        - `writing_a_workflow.md`: how-to;
        - `dataset_curation.md`: explanation or reference;
        - `deprecations.md`: reference.
      - Pages that mix types are split.
      - Moved pages get redirects (`sphinx-reredirects` or Read the Docs redirects), so
        old URLs and the links in CHANGELOG.md still work.
      - `docs/usage.rst` is removed, and `docs/general_reports/` is either placed in
        the structure or removed, whichever its content warrants.
      - `docs/architecture/` stays as contributor notes, unpublished and in its
        current style.
    - **Landing page.** `docs/index.md` shows, above the fold: one sentence on what
      ALomancy does, the install command, and a minimal run (`alomancy add-hpc`, a
      config, `alomancy run config.yaml`). The root toctree uses `:maxdepth: 2`, with
      one caption per Diátaxis section, and the changelog is linked from the sidebar.
    - **Writing style.** Every user page is restyled to the adapted guide:
      - the reader is addressed as "you", in the present tense and active voice;
      - headings are in sentence case, task headings start with a verb, and page
        titles are unique;
      - code blocks declare their language, with `console` and `$` for shell;
      - link text is descriptive, and internal cross-references are used instead of
        URLs;
      - each page has at most two admonitions;
      - images have alt text.
    - **README.** It becomes a front door of about 60–80 lines:
      - the logo and a one-sentence pitch;
      - a prominent "Read the documentation" link straight under it, not only the
        badge;
      - `pip install 'alomancy[mace]'`, `alomancy add-hpc` and a five-line start;
      - links to the main docs sections, then citation and license.
      - Feature lists, the "swap any stage" walkthrough and the command list move to
        the docs (most are there already).
    - **Theme.** The furo theme and `sphinx-copybutton` (prompts stripped), pinned in
      `docs/requirements.txt`; `docs/conf.py` updated.
    - **Checks:**
      - the docs build runs with `-W --keep-going` and `nitpicky = True`, and gates CI
        (drop `continue-on-error` from the docs job in `.github/workflows/ci.yml`, and
        set `fail_on_warning: true` in `.readthedocs.yaml`);
      - code examples are tested where possible. Config blocks are already tested by
        `tests/test_example_configs.py`; extend it to the new page paths and add the
        Python and shell snippets that can run offline.
  - **Where:** `docs/` (all user pages, `docs/index.md`, `docs/conf.py`,
    `docs/requirements.txt`), `README.md`, `.readthedocs.yaml`,
    `.github/workflows/ci.yml`, `tests/test_example_configs.py`, and the user-docs
    list in `CLAUDE.md`.
  - **Constraints:**
    - `tests/test_example_configs.py` takes the README's full config as the base for
      every docs config block, and expects at least six README snippets (`_README_FULL`,
      `_README_SNIPPETS`). Its doc pages are listed in `_DOC_PAGES`. With a short
      README, the base config moves to a docs page or an `examples/configs/` file, and
      the test follows the new paths. No config block may lose its test.
    - CHANGELOG entries and docstrings link to the current page names; the redirects
      cover them.
    - The `CLAUDE.md` rule still applies: when a change alters what a docs page says,
      update it in the same change. That rule now names the new paths.
  - **Decided (2026-12-16):**
    - Release 1.6 at P1, at the user's request: high priority, in the current release.
    - Scope is the user docs and the README. Docstrings and `docs/architecture/` keep
      their current style.
    - Full Diátaxis folders, with `docs/examples.md` split.
    - The furo theme with copy buttons.
    - The adapted guide is published under contributing, and the root file removed.
    - Checks: a nitpicky `-W` build that gates CI, and tested code examples. No Vale,
      markdownlint or scheduled link check for now.
    - The README is the pitch, the docs link, install and a five-line start.

### P2

- **DFT failure triage.** yun_an logged 711 QE `srun` failures, and DFT yield swung
  between 1 and 38 of 50 structures per loop. The report already counts submitted and
  labelled structures, and shows the steps and wall-time histograms.
  - Classify each failure: srun, SCF not converged, walltime, missing forces.
  - Retry the retryable ones once.
  - Report the yield per loop, broken down by class.
- **Retry committee prediction jobs.** `predict` raises as soon as one prediction job
  fails. Retry it once, with a minimum, as training already does.
- **Read-only database opens for the remaining readers.** A read-write open of a live
  run's database makes sage_lib swap in empty files. `start_from.database` already
  opens read-only (1.2); `alomancy results --replot` (`cli/replot.py`) and the
  prediction-key migration (`database/migrate_mace_prediction_keys.py`) still open
  read-write. A read-only open of a held database fails with a lock error, so readers
  must catch it.
- **Guard ExPyRe internals.** We patch ExPyRe internals (`remote_submission/executor.py`)
  but accept any `expyre-wfl>=0.1.0`. Pin a tested range, and test that the patched
  attributes still exist.

### P3

- **Isolated-atom cell.** The atom now sits in a cube of at least 15 Å (1.3). MACE's
  guidance asks for a large asymmetric box, so the atom can break spherical symmetry.
  Check whether `IsolatedAtom` (`initialize/singles_dimers_trimers.py`) should be
  asymmetric, and whether smearing keeps the QE/VASP atom spherical.

## 1.7 — plots and HPC setup for other groups

Goal: one plotting structure, and an HPC setup that other groups can get working
without help.

### P1

- **Plotting overhaul.** Plotting is wired in several places today.
  - One dispatcher, shared by `general.plots`, the report and `alomancy results --replot`.
  - Run-level plots (timings) kept separate from module plots; each plug-in owns its
    plots.
  - `plot_loop` moved from `CommitteeUncertaintyWorkflow` to the base class, so random
    and novelty runs get training plots too.
- **`alomancy add-hpc` can set up a GPU profile whose torch can't see the GPU.**
  - Seen on Viper GPU (AMD MI300A APUs, `--constraint=apu`): every MACE fit failed with
    "AssertionError: No CUDA device available!" about 1 s after starting, after hours in
    the queue (viper_omat/ezga_committee loop 0, 2026-11-13).
  - The wizard's Slurm header and modules (`rocm/7.0`) were correct. But the remote
    venv `~/.venvs/alomancy` had the CUDA wheel `torch 2.12.0+cu130`
    (`torch.version.hip` is None), so `torch.cuda.is_available()` is False on AMD. A
    plain `pip install alomancy`, which the wizard runs, pulls that CUDA wheel from
    PyPI through `mace-torch`.
  - Fix in the wizard:
    - for a GPU system, ask the GPU vendor (NVIDIA or AMD), and install torch from the
      matching index before alomancy (e.g. `https://download.pytorch.org/whl/rocm6.4`
      for AMD);
    - then submit a short test job on the profile's GPU partition, with the profile's
      header, modules and venv. It checks `torch.cuda.is_available()` and the build
      (`torch.version.hip` or `torch.version.cuda`);
    - refuse to save the profile until the test passes.
  - Document ROCm installs for AMD HPCs in `docs/examples.md`.
  - Workaround until then: reinstall torch in the remote venv from the ROCm index by
    hand. A working venv, `~/.venvs/acs`, has `torch 2.9.1+rocm6.4`.

### P2

- **`add-hpc`: choose the software per profile.** 1.5 added the backend question and
  the profile's `extras`. Still to do:
  - offer torch-sim and LAMMPS in the same flow;
  - install with `uv pip` when the venv has no pip (`uv sync` venvs don't have one);
  - fold in the LAMMPS setup, which is now its own `alomancy setup-lammps`
    (`cli/setup_lammps.py`) that `add-hpc` only offers at its end.
- **LAMMPS setup gaps,** found setting up LAMMPS on fhi-raccoon (2026-12-14):
  - **The probe doesn't reproduce the job environment.** It runs the profile's
    `pre_cmds` and `lammps.pre_cmds`, but not the ExPyRe system's own commands, which
    jobs run first. On raccoon those load `cuda/12.6`, and a plain
    `module load cuda/13.1` is then ignored, so `lammps.pre_cmds` needs
    `module unload cuda` first. The probe passed without it. Fix: run the system's
    commands first.
  - **CUDA versions.** Record torch's CUDA version and LAMMPS's in the probe, and fail
    it on a major-version mismatch (two `libcudart` majors in one process). torch 2.14
    is `cu130`, so LAMMPS was built with `cuda/13.1` + `gcc/14`.
  - **`upgrade-hpc` knows nothing about LAMMPS.** It can install a torch on another CUDA
    version, and the pre-run recheck (no GPU) wouldn't notice. It should rerun the probe
    for profiles with a `lammps` block and save the result. It also calls
    `python -m pip`, which a uv venv doesn't have.
  - **The build script should print the run-time module commands** that
    `setup-lammps` needs (it knows what it loaded).
    - `liblammps.so` doesn't carry the CUDA or GCC 14 library paths: its RUNPATH has
      only Python's and the system GCC 13's. Building with the system compiler would
      remove the need for the run-time `gcc` module.
    - Decided against baking the CUDA path into the library: `LD_LIBRARY_PATH` still
      wins for `libstdc++`, and it hides a dependency on the cluster's software tree.
  - **Login-node lessons,** already handled in the build script:
    - nvcc's temporary files filled raccoon's 24 GB root `/tmp` (now `TMPDIR` in the
      build directory);
    - pip downloads there failed at 170 MB for the same reason (use `uv sync`);
    - a uv venv needs `ensurepip` before `install-python`.
- **HPC/local version mismatch.** The start-up check compares the local install with
  PyPI only. Also compare the HPC install with the local one:
  - warn on a minor mismatch, raise on a major one;
  - log a coded event, so the report suggests `alomancy upgrade-hpc` (e.g. "raven is on
    1.0.1, the submitter is on 1.0.2").

## 1.8 — module refactor, DFT setup, development infrastructure

Goal: a cleaner plugin architecture, and checks that catch problems before a release.

### P1

- **Module refactor.** Abstract base classes for generators and evaluators, like
  `ALomancyTrainer`, under one shared superclass for all base modules (trainer,
  generator, evaluator, initialiser). The registry keeps accepting the old
  function-style entries as shims until 2.0. The pseudopotential repository and the
  VASP check below are built on the new evaluator class.

### P2

- **Central pseudopotential repository** (design below).
- **VASP convergence check.** Detect a hit NELM limit from OSZICAR or OUTCAR.
- **CI gates.** mypy runs with `continue-on-error` today, and the test suite ignores
  every `UserWarning` and `DeprecationWarning` (`pyproject.toml` `filterwarnings`).
  Clear the mypy backlog, make it gate CI, and stop filtering warnings, so upcoming
  torch and e3nn deprecations show. (The docs build gate is part of the 1.6
  documentation rework.)

### P3

- **GPU test tier.** CI and the local tiers run CPU-only, so GPU paths are tested only by
  hand (the LAMMPS ML-IAP engine on a raccoon A100, 2026-12-14: MACE and SevenNet,
  KOKKOS, CuPy).
  - Mark GPU tests with the existing `requires_gpu` marker (declared in
    `pyproject.toml`, used by no test yet) and the `skip_if_no_gpu` fixture
    (`tests/conftest.py`).
  - Cover the LAMMPS engine on KOKKOS/CUDA, MACE and SevenNet training and prediction
    on `cuda`, and torch-sim MD.
  - Add a `pytest -m requires_gpu` command and a Slurm script for a GPU partition (one
    per backend env), submitted by hand, or a self-hosted GPU runner in CI.
  - A run records the GPU, CUDA and torch versions.
- **Deprecation schedule.** List every remaining legacy shim in `docs/deprecations.md`,
  with removal planned for 2.0.

### Pseudopotential repository: design

- One repository per HPC, set up by `alomancy add-hpc`, which downloads SSSP by default.
  The HPC profile records its path.
- Files are named by lowercase element, e.g. `c_<SSSP file name>`.
- The run config picks a set and can override single elements:
  ```yaml
  pseudopotentials:
    set: sssp_efficiency
    overrides:
      c: c_custom.upf
  ```
- A pre-run check confirms every element is covered and its file exists, instead of a
  `KeyError` on the node.
- VASP: by default the user's own licensed POTCARs, as today. A user who points at
  alternatives gets the central directory, with the same naming.

## 1.9 — scientific scope

### P1

- **Force-bias workflow (#22).** Rewritten as an `ActiveLearningWorkflow` subclass; the
  old branch predates 1.0.

### P2

- **Surface construction.** Different terminations, target symmetry vs preserved
  stoichiometry, cuts.
- **Initialization structures from any OPTIMADE database, with Materials Project moved
  onto OPTIMADE.** Fetch structures from any OPTIMADE provider, including MP, under a new
  `initialization.optimade_kwargs` block, which replaces `mp_kwargs`. (Added 2026-12-16.)
  - **Problem / use case:**
    - Materials Project alone gives too few structures for some systems. For a single
      metal it returns little more than the ground state (`docs/architecture/initialization.md`,
      the crystal-structures block exists to make up for this).
    - Other OPTIMADE providers hold many more phases, e.g. Alexandria's hypothetical
      ones, as well as non-crystalline structures.
    - Structures that are unstable or "objectively bad" are still useful training data.
      So, unlike the current MP fetch (`mp_kwargs.mp_max_energy_above_hull`, default
      0.1 eV), there is no stability cut by default.
    - The MP code (`initialize/mp_interface.py`, `retrieve_mp_material_docs`) needs the
      `mp_api` client and `MP_API_KEY`, and has already broken once on drift between
      the client and the live API (the `fields=` fix, `docs/architecture/initialization.md`,
      "Materials Project").
  - **Objective:** a user lists OPTIMADE providers (by provider name, or by base URL
    for any other endpoint), and initialization fetches structures for the run's
    elements from each one. The fetch is bounded by the limits below. Each structure
    carries its provider's metadata, joined into ALomancy's own keys. MP is one provider
    among the others, reached through its OPTIMADE endpoint.
  - **Done when:**
    - `initialization.optimade_kwargs.providers` maps a provider name to its settings
      (`base_url` for a provider OPTIMADE's provider list doesn't know). Per provider,
      or as defaults for all:
      - the maximum atoms per cell, applied in the OPTIMADE filter (`nsites<=N`);
      - the maximum structures per provider and chemical system, sampled with
        `general.seed` when there are more;
      - an optional exact list of chemical systems, instead of every subset of
        `general.elements`;
      - an optional stability filter (energy above hull or formation energy), off by
        default. It raises at construction if set for a provider whose joined metadata
        has no such field;
      - an optional "most unique subset": keep the N most distinct structures, using
        deduplicate-lib as redundancy removal does (`utils/remove_redundancy.py`).
    - **config_type per database:** `init_<provider>`, e.g. `init_alexandria`. MP keeps
      `init_MP`, so existing databases and configs stay valid.
      - `info["source_database"]` and `info["source_id"]` record where each structure
        came from. MP structures keep `info["mp_id"]`, which
        `external_property_validation/structures.py` (`attach_mp_references`) uses.
      - Every place that treats `init_MP` specially also learns the new types: the
        bulk config_types in `utils/dataset_curation.py` (`structure_domain`), and
        `compute_initialization_needs` (`initialize/initialization_structure_list.py`),
        which checks whether the database already holds `init_MP` (now: each
        provider's type).
    - **Metadata join:** all metadata a provider serves is pulled. Each supported
      provider has a mapping from its own fields (OPTIMADE's `_<provider>_*` fields)
      to ALomancy's keys: energy above hull, formation energy, level of theory, and any
      QoI references (e.g. elastic constants into `qoi_elastic_constants`,
      `docs/architecture/external_property_validation.md`). Effort goes into this
      mapping whenever a provider is added. An unknown provider (base URL only) gets the
      standard OPTIMADE fields only.
    - **Missing references raise at construction.** If external property validation
      asks for a reference that a structure's provider doesn't serve, construction
      raises. The error names the provider, the property and the two fixes:
      `recalculate: true` (compute the reference with the run's own DFT) or removing
      the target. Nothing falls back silently.
    - **MP on OPTIMADE:** MP's structures come through its OPTIMADE endpoint.
      - MP's elastic tensors aren't part of the OPTIMADE standard. If MP's OPTIMADE
        endpoint doesn't serve them as provider fields, `fetch_mp_elastic_records`
        (`external_property_validation/references.py`) keeps using `mp_api`, made an
        optional dependency that only MP elastic references need.
      - Check what MP's endpoint serves before deciding.
    - **Deprecation:** `mp_kwargs` is deprecated: it warns and is read as
      `optimade_kwargs.providers.mp`, with an entry in `docs/deprecations.md` that says
      "removed with 2.0". The 2.0 shim removal below includes it.
    - **Tests:**
      - the filter built per provider from the limits;
      - the per-provider metadata join, run on recorded responses: a saved OPTIMADE
        JSON page per supported provider, under `tests/initialize_tests/`;
      - the per-composition cap and the seeded sampling;
      - the unique-subset selection;
      - the `mp_kwargs` deprecation path;
      - the construction-time error for a missing reference;
      - one `integration` test per supported provider against the live endpoint,
        skipped offline.
    - Docs: `docs/architecture/initialization.md` (replacing the "Materials Project"
      section), `docs/architecture/external_property_validation.md` (where references
      come from), `docs/examples.md`, and a config example.
  - **Where:** read `docs/architecture/initialization.md` and
    `docs/architecture/external_property_validation.md` first.
    - Fetching and conversion: `initialize/optimade_interface.py` (new) replaces
      `initialize/mp_interface.py` (`retrieve_mp_material_docs`, `docs_to_atoms`,
      `atoms_list_from_mp`).
    - Wiring: `initialize/initialization_structure_list.py`
      (`compute_initialization_needs`, `create_initialization_atoms_list`, which call
      `atoms_list_from_mp`) and `initialize/initialiser_interface.py` (the `mp_kwargs`
      defaults, the non-periodic defaults, and `validate_kwargs`).
    - References: `external_property_validation/references.py` (`MP_FETCHERS`) and
      `external_property_validation/structures.py`.
    - Key migration: `core/active_learning_workflow.py` already maps an old
      `mp_kwargs` key (`max_atom_number` → `max_num_of_atoms`).
    - Existing tests to update: `tests/initialize_tests/test_mp_interface.py`.
  - **Constraints:**
    - New config keys go into the initialiser's schema and are checked at
      construction (`validate_kwargs`).
    - The fetch runs locally during initialization, not remotely, so it needs no remote
      reinstall.
    - Use backend-neutral key names (`source_database`, not provider jargon) outside
      the per-provider mappings.
    - The OPTIMADE client (likely `optimade[http-client]`, `OptimadeClient`; check
      before adding it) is a new dependency: add it to `pyproject.toml` and re-lock.
    - Non-periodic evaluators (ORCA) keep the block off, as `mp_kwargs` is today
      (`_PERIODIC_ONLY_BLOCKS`).
  - **Decided (2026-12-16):**
    - Any OPTIMADE provider can be used, with extra support (metadata joins) per
      provider.
    - One config_type per database.
    - No stability cut by default, because bad and non-crystalline structures are
      useful training data.
    - Missing validation references raise rather than being computed automatically.
    - The block is named `optimade_kwargs`, not `database_kwargs`, which could be
      confused with the dataset ALomancy builds.
    - `mp_kwargs` is removed with 2.0.
  - **Open questions:**
    - Which providers get a metadata join in the first version (MP plus at least
      Alexandria is the natural minimum).
    - Whether MP's OPTIMADE endpoint exposes energy above hull and elastic data.
    - Whether `mp_api` can then be dropped entirely.
  - **Depends on:** the 1.8 module refactor, so that the source is written as an
    initialiser on the shared base class.
- **`results/reference.bib`: citations for the methods, software and data a run uses.**
  Written once at the start of the run, when the dataset's sources are settled. (Added
  2026-12-16.)
  - **Problem / use case:** a paper written from an ALomancy run has to cite the DFT
    code and settings, the MLIP architecture and any foundation model, the software
    used, and every external source of training data and reference values. Today
    nothing collects these. The only citation in the code is a docstring in
    `mlip/mace/trainer.py` (the fine-tuning defaults' source paper).
  - **Objective:** every run writes `results/reference.bib`, a BibTeX file with each
    entry the run's methods, software and data call for. Each entry has a comment
    saying what it is cited for, e.g. "% DFT labels: Quantum ESPRESSO" or "% training
    data: 412 init_alexandria structures".
  - **Done when:**
    - **What it covers:**
      - **Methods**, from the `LevelOfTheory` records the labels actually use
        (`high_accuracy_evaluation/level_of_theory.py`): the DFT code (QE, VASP,
        FHI-aims, ORCA), the functional, dispersion (D3, D4, ...), the pseudopotential
        library (SSSP, PSlibrary, PAW) and the relativity treatment.
      - **Trainers and engines:** the MLIP architecture (MACE, SevenNet), the
        foundation model a fit starts from (e.g. MACE-MP-0, OMat) together with its
        training dataset, the fine-tuning recipe (the paper cited in
        `mlip/mace/trainer.py`), the MD and relaxation engines (ASE, torch-sim,
        LAMMPS), EZGA, deduplicate-lib, sage_lib, ExPyRe, and ALomancy itself.
      - **Training data:**
        - structures from external databases: MP and the OPTIMADE providers, using
          OPTIMADE's `references` entries where the provider serves them;
        - datasets imported through `general.start_from`;
        - a foundation model's training set.
      - **External validation references:** where the reference values came from (MP
        elasticity, user-supplied `qoi_*` records with a citation).
    - **When it's written:** once, at the start of the run, in `prepare_run`
      (`core/active_learning_workflow.py`). That's after initialization, the
      `start_from` import and `attach_mp_references`, when it's settled which sources
      enter the dataset. After that the file doesn't change.
    - **Citations for imported data:** a `start_from` entry takes an optional
      `citation` key (a BibTeX string or a DOI). Without one, the run warns once, as a
      coded event the report counts, and the bib gets a comment naming the uncited
      dataset.
    - **Where citations are declared:** each module declares its own, next to what it
      cites: a `CITATIONS` attribute on the trainer class (like `REQUIRES` in
      `mlip/base.py`), an entry point on the evaluator, generator and initialiser
      registry entries (`registry.py`), and a table for functionals, dispersion and
      pseudopotential libraries keyed by `LevelOfTheory` values. A shared module
      `utils/citations.py` (new) holds the BibTeX entries and writes the file. No
      DOI is fetched over the network at run time.
    - **Tests:**
      - a QE+MACE run's file contains QE, PBE, SSSP, MACE and ALomancy, and no VASP
        entry;
      - a fine-tune adds the foundation model and its dataset;
      - an uncited `start_from` xyz gives the warning and the comment;
      - an OPTIMADE structure's reference is included;
      - a test that every registered trainer, evaluator and generator declares at
        least one citation;
      - the file parses as BibTeX, with unique keys.
    - Docs: `docs/reports.md` (where the file is and what it contains),
      `docs/starting_a_run.md` (the `citation` key), and the architecture doc of
      each subsystem that declares citations.
  - **Where:** read `docs/architecture/core_workflow.md` (`prepare_run`),
    `docs/architecture/high_accuracy_evaluation.md` (level of theory) and
    `docs/architecture/mlip.md` first.
    - Change `core/active_learning_workflow.py` (`prepare_run`), `mlip/base.py`
      (`ALomancyTrainer`), `registry.py` and `high_accuracy_evaluation/level_of_theory.py`.
    - New: `utils/citations.py` (new).
  - **Constraints:**
    - The `citation` key goes in the `start_from` schema and is checked at
      construction.
    - Use backend-neutral names in shared code.
    - The file is written locally (no remote code, no reinstall).
    - BibTeX entries are copied from each project's own "how to cite" page, not
      written from memory.
  - **Decided (2026-12-16):**
    - All four kinds of source are covered.
    - The file is written once, at the start of the run, after the dataset's sources
      are processed, and never changed afterwards.
    - Uncited imported data gets an optional `citation` key and a warning, not an
      error.
  - **Open questions:**
    - What a restart that adds a new source should do, since the file is otherwise
      fixed (e.g. a new `start_from` file, or a changed `external_property_validation`
      block). Rewriting it with a logged event is the likely answer; the user decides.
  - **Depends on:** the OPTIMADE item above, for database references (methods,
    trainers and `start_from` citations don't depend on it). The 1.8 module refactor,
    for the citation hook on the shared module base class.

### P3

- **Element-swap initialization.** Take known crystals and swap elements.

## 2.0 — breaking changes and long-term

- **P1. Remove legacy shims.** The legacy ExPyRe config path, `max_concurrent_jobs`, old
  QE/VASP kwargs names, `is_high_force`, function-style generator/evaluator
  registration, and `initialization.mp_kwargs` (replaced by `optimade_kwargs` in 1.9).
- **P2. More external validation properties.** PDF and XRD, added to the external
  property validation framework (EOS and elastic constants shipped in 1.5).
- **P3. torch-sim for MLIP training.** Running models through torch-sim shipped in 1.5.

## Ideas (no milestone)

- **Furthest-point sampling (#43)**, as a variant of novelty selection.
- **`alomancy init` and the HPC wizard (#48)** will probably move to an external tool.
