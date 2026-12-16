# Documentation Style Guide

This guide covers how we write and maintain the documentation for **`<package-name>`**.
It applies to everything under `docs/` and to every public docstring in the package.

When in doubt, favour clarity over cleverness, and consistency over personal preference.

> Replace `<package-name>`, `PackageName` and `pkgname` throughout this file before committing it.

---

## 1. Structure

Our docs follow the [Diátaxis](https://diataxis.fr/) framework. Every page belongs to exactly **one** of these sections:

| Section | Purpose | Reader's question | Lives in |
|---|---|---|---|
| **Tutorials** | Learning by doing, start to finish | "Can you teach me?" | `docs/tutorials/` |
| **How-to guides** | Solving one specific, real task | "How do I …?" | `docs/how-to/` |
| **Reference** | Accurate, complete API description | "What exactly does X do?" | `docs/reference/` |
| **Explanation** | Background, concepts, design decisions | "Why does it work this way?" | `docs/explanation/` |

Rules:

- **One topic per page.** If a page needs a second H2 that isn't about the same topic, split it.
- **Don't mix types.** A tutorial shouldn't stop to explain design history; link to an Explanation page instead.
- **The landing page** (`index`) must show, above the fold:
  1. One sentence on what the package does.
  2. The install command.
  3. A minimal working example (≤ 10 lines).
- **Navigation stays shallow.** Use `:maxdepth: 2` on the root toctree. Don't nest deeper than three levels.
- **Page titles are unique and descriptive.** "Configure logging" rather than "Configuration".
- **The changelog** (`docs/changelog`) is linked from the sidebar and updated in the same PR as the change.

---

## 2. Writing style

### Voice and tone

- Address the reader as **"you"**. Avoid "we" except when speaking for the maintainers.
- Use **present tense** ("returns", not "will return").
- Use **active voice** ("`load()` reads the file", not "the file is read by `load()`").
- Be direct. Cut "simply", "just", "easily", "obviously". What's easy for you may not be for the reader.
- Keep paragraphs short (≤ 4 sentences). Put the main point first.

### Headings

- Use **sentence case**: "Configure the cache", not "Configure The Cache".
- Start task headings with an imperative verb: "Install", "Configure", "Export".
- Never skip a heading level.
- reST underline characters, always in this order:

  ```rst
  Page title
  ==========

  Section
  -------

  Subsection
  ~~~~~~~~~~
  ```

### Names and terms

- The package is always written **`PackageName`** in prose and ``` ``pkgname`` ``` when referring to the import or the PyPI name.
- Put every identifier, file name, path, environment variable and shell command in inline code (` ``like_this`` ` in reST, `` `like_this` `` in MyST).
- Define domain terms once in `docs/glossary` and link to them with `` :term:`thing` `` instead of re-defining them.
- Use the same word for the same thing everywhere. Don't alternate "config", "settings" and "options".

### Links

- Link text must describe the destination: "see the :doc:`caching guide <how-to/caching>`", never "click here".
- Prefer internal cross-references (`:doc:`, `:ref:`, `:func:`) over raw URLs.
- External links to other Python projects go through **intersphinx**, not hard-coded URLs.

### Admonitions

- Use at most **two** admonitions per page.
- `note`: useful but skippable. `warning`: something can go wrong or data can be lost. `tip`: an optional shortcut.
- Don't use admonitions for content that is actually essential. Put that in the main text.

### Lists and tables

- Use numbered lists only for steps that must happen in order.
- Use tables when comparing three or more items across the same attributes.
- List items start with a capital letter. End them with a full stop only if they're full sentences.

---

## 3. Code examples

- **Every example must run as written.** Include all imports. No unexplained `...` placeholders.
- **Show the expected output** where there is any.
- **Always declare the language:**

  ```rst
  .. code-block:: python

     import pkgname
     pkgname.do_thing()

  .. code-block:: console

     $ pip install pkgname
  ```

- Use `console` (with a `$` prompt) for shell sessions, `python` for scripts and `pycon` for interactive sessions with `>>>`.
- Keep examples short. If an example passes ~25 lines, move it to `examples/` and use `literalinclude`.
- Use realistic but neutral data. No `foo`/`bar` when a meaningful name would teach more.
- **Examples are tested.** Doctests run in CI (see §7). If an example can't be tested, mark it with a comment explaining why.

---

## 4. API reference and docstrings

We use **NumPy-style docstrings**, rendered with `sphinx.ext.autodoc` + `sphinx.ext.napoleon`.

### Every public object must have

1. A **one-line summary** in the imperative mood, ending in a full stop ("Load a dataset from disk.").
2. An extended description, if the behaviour isn't obvious.
3. `Parameters`, `Returns` / `Yields`, and `Raises` sections where applicable.
4. An `Examples` section for every public function and class.

### Template

```python
def load(path: str | os.PathLike, *, lazy: bool = False) -> Dataset:
    """Load a dataset from disk.

    Reads any supported format and returns a :class:`Dataset`.
    Format is detected from the file extension.

    Parameters
    ----------
    path
        Location of the file to read.
    lazy
        If ``True``, defer reading data until it is first accessed.

    Returns
    -------
    Dataset
        The loaded dataset.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file extension is not supported.

    See Also
    --------
    save : Write a dataset to disk.

    Examples
    --------
    >>> ds = pkgname.load("data/sample.csv")
    >>> ds.shape
    (100, 4)
    """
```

### Rules

- **Types come from type hints**, not the docstring. Don't repeat the type next to each parameter.
- **Cross-reference** other objects with roles: `` :func:`load` ``, `` :class:`Dataset` ``, `` :meth:`Dataset.save` ``.
- **Record API history** with directives:

  ```rst
  .. versionadded:: 1.4
  .. versionchanged:: 2.0
     ``lazy`` now defaults to ``False``.
  .. deprecated:: 2.1
     Use :func:`load` instead.
  ```

- Private objects (leading underscore) don't appear in the reference.

---

## 5. Images and diagrams

- Every image has **alt text** that describes what it shows, not just "screenshot".
- Prefer **SVG** for diagrams. Use PNG only for screenshots.
- Store images in `docs/_static/img/` and name them after their page and content: `how-to-caching-flow.svg`.
- Screenshots go stale. Use them only when the visual is the point, and note the version they were taken from.

---

## 6. Theme and configuration

Settings expected in `docs/conf.py`:

```python
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "myst_parser",  # only if any pages are Markdown
]

html_theme = "furo"

autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

nitpicky = True  # fail on any unresolved cross-reference

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    # "numpy": ("https://numpy.org/doc/stable", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
```

Pin docs dependencies in `docs/requirements.txt`.

---

## 7. Automated checks

Style rules only stick when something checks them. These run on every PR.

| Check | Tool | What it catches |
|---|---|---|
| Build with no warnings | Sphinx `-W --keep-going` + `nitpicky = True` | Broken refs, bad markup, missing docstrings in autodoc |
| Doctests | `sphinx.ext.doctest` or `pytest --doctest-glob="*.rst" --doctest-modules` | Examples that no longer run |
| reST lint | `doc8` / `rstcheck` | Formatting mistakes, line length, heading issues |
| Markdown lint (if MyST) | `markdownlint` | Same, for `.md` pages |
| Prose lint | [Vale](https://vale.sh/) with the Google or Microsoft style + `docs/.vale/` vocabulary | Passive voice, filler words, inconsistent terms |
| Docstring lint | `ruff` (`D` rules, `convention = "numpy"`) | Missing or malformed docstrings |
| External links | `sphinx-build -b linkcheck` (weekly scheduled job) | Dead links |

### `.readthedocs.yaml`

```yaml
version: 2

build:
  os: ubuntu-24.04
  tools:
    python: "3.12"

sphinx:
  configuration: docs/conf.py
  fail_on_warning: true

python:
  install:
    - requirements: docs/requirements.txt
    - method: pip
      path: .
```

Turn on **pull request previews** in the Read the Docs project settings so reviewers can see the rendered pages.

---

## 8. Pull request checklist

Before requesting review on any change that touches docs or public APIs:

- [ ] The page is in the right Diátaxis section.
- [ ] Headings are sentence case and in the right order.
- [ ] New public objects have complete docstrings with an `Examples` section.
- [ ] Code examples run and are covered by doctests.
- [ ] Cross-references resolve (the build passes with `nitpicky = True`).
- [ ] New terms are added to the glossary.
- [ ] Images have alt text.
- [ ] `versionadded` / `versionchanged` / `deprecated` directives are added where needed.
- [ ] The changelog is updated.
- [ ] You checked the PR preview build on Read the Docs.