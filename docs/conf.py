"""Sphinx configuration for the ALomancy documentation.

How the docs are written and checked: docs/contributing/writing_docs.md.
Build strictly, as CI and Read the Docs do:

    sphinx-build -W --keep-going -n -b html docs docs/_build/html
"""

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from alomancy.version import __version__ as release
except ImportError:  # not built yet (hatch-vcs writes it on install)
    release = "dev"

project = "ALomancy"
author = "Julian Holland"
copyright = f"2025-{date.today().year}, {author}"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_reredirects",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"

# docs/architecture/ holds contributor notes on each subsystem (indexed from
# CLAUDE.md), and docs/general_reports/ notes from real runs; both are read
# on GitHub rather than published.
exclude_patterns = ["_build", "architecture", "general_reports"]

# -- MyST --------------------------------------------------------------------

# Anchors for h1-h3, so pages can link to sections: [..](page.md#a-heading).
myst_heading_anchors = 3
# Definition lists (term, then ": definition") for the reference pages.
myst_enable_extensions = ["deflist"]

# -- Theme -------------------------------------------------------------------

html_theme = "furo"
html_title = f"ALomancy {release}"
html_static_path = ["_static"]
html_logo = "_static/alomancy_logo.png"
html_theme_options = {
    "source_repository": "https://github.com/julianholland/ALomancy",
    "source_branch": "master",
    "source_directory": "docs/",
    "sidebar_hide_name": True,
}

# Copy buttons leave out prompts, so a copied command runs as is.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- API reference -------------------------------------------------------------

autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"
autodoc_member_order = "bysource"
# The MLIP backends are optional extras with heavy dependencies; the API
# pages document ALomancy's own code, so they are mocked.
autodoc_mock_imports = [
    "mace",
    "sevenn",
    "e3nn",
    "torch_sim",
    "cuequivariance",
    "cuequivariance_torch",
]
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "ase": ("https://ase.readthedocs.io/en/latest/", None),
}

# Fail on any unresolved cross-reference (-n), except types from packages
# that publish no Sphinx inventory, and napoleon's "default X" phrases.
nitpicky = True
nitpick_ignore_regex = [
    (r"py:.*", r"(polars|sage_lib|expyre|pymatgen|torch|mace|sevenn)\..*"),
    # ASE's inventory files Atoms and its calculators under shorter paths
    # (ase.Atoms) than the type hints' (ase.atoms.Atoms).
    (r"py:class", r"(ase\..*|Atoms)"),
    # ExPyRe's Resources, named unqualified in signatures.
    (r"py:class", r"Resources"),
    # Private type variables in public signatures.
    (r"py:class", r".*\._\w+"),
    (r"py:.*", r"(default|optional)\b.*"),
    (r"py:class", r"\{.*"),
]

# -- Redirects from the pre-1.6 page names -------------------------------------

redirects = {
    "quickstart": "tutorials/first_run.html",
    "usage": "tutorials/first_run.html",
    "installation": "how-to/install.html",
    "starting_a_run": "how-to/start_from_existing_data.html",
    "examples": "reference/configuration/index.html",
    "ezga": "tutorials/explore_with_ezga.html",
    "reports": "reference/reports.html",
    "writing_a_workflow": "how-to/write_a_workflow.html",
    "dataset_curation": "how-to/curate_formation_energies.html",
    "deprecations": "reference/deprecations.html",
    "contributing": "contributing/index.html",
    "api/index": "../reference/api/index.html",
    "api/core": "../reference/api/core.html",
    "api/database": "../reference/api/database.html",
    "api/mlip": "../reference/api/mlip.html",
    "api/structure_generation": "../reference/api/structure_generation.html",
    "api/high_accuracy_evaluation": "../reference/api/high_accuracy_evaluation.html",
    "api/utils": "../reference/api/utils.html",
    "api/configs": "../reference/api/configs.html",
}
