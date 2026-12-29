"""The figure in docs/tutorials/molecules_on_surfaces.md.

Runs examples/surface_adsorbates/pd_bromobenzene.py (no DFT, no model) in a
temporary directory and copies its picture to
docs/_static/surface_adsorbates/pd_bromobenzene.png:

    python docs/scripts/surface_adsorbates_figure.py
"""

import os
import runpy
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples" / "surface_adsorbates" / "pd_bromobenzene.py"
OUT = ROOT / "docs" / "_static" / "surface_adsorbates"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            runpy.run_path(str(SCRIPT), run_name="__main__")
        finally:
            os.chdir(here)
        shutil.copy(Path(tmp) / "pd_bromobenzene.png", OUT / "pd_bromobenzene.png")
