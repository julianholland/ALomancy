"""Demo plots of external property validation for docs/examples.md.

Made-up numbers (no model, no DFT) put through the real comparison table and
plotting functions, so the figures look exactly like a run's:

    python docs/scripts/external_property_validation_demo.py

writes docs/_static/external_property_validation/qoi_error_eos.png (one loop)
and qoi_error_vs_loop_eos.png (five loops). The example: fcc Pd and Pt from
Materials Project (init_MP) with DFT EOS references, and a graphite
config_type compared once without D3 (against a DFT reference recomputed
without dispersion) and once with D3 (against a dispersion-corrected
reference). Errors shrink over the loops as the training set grows.
"""

import tempfile
from pathlib import Path

from alomancy.external_property_validation.plots import (
    plot_errors,
    plot_errors_across_loops,
    read_comparisons_across_loops,
)
from alomancy.external_property_validation.runner import (
    COMPARISON_FILE,
    comparison_table,
)

OUT = Path(__file__).resolve().parents[1] / "_static" / "external_property_validation"

# Reference values (made up, of the right order): V0 Å^3/atom, B0 GPa, B'.
_REFERENCES = {
    ("Pd_init_MP_0", "init_MP", "dft", False): (15.31, 165.0, 5.6),
    ("Pt_init_MP_1", "init_MP", "dft", False): (15.66, 248.0, 5.4),
    ("C_my_graphite_2", "my_graphite", "dft", False): (10.40, 2.0, 9.0),
    ("C_my_graphite_2", "my_graphite", "user", True): (8.80, 34.0, 9.5),
}
# Relative model error at loop 0, shrinking by _DECAY per loop, per
# (structure, with D3). Graphite's plain model is compared with a reference
# recomputed without dispersion (what it was trained on), so it does better
# than model + D3 against the dispersion-corrected reference.
_START_ERROR = {
    ("Pd_init_MP_0", False): (0.012, -0.11, 0.08),
    ("Pt_init_MP_1", False): (0.009, -0.07, -0.06),
    ("C_my_graphite_2", False): (-0.015, 0.18, 0.10),
    ("C_my_graphite_2", True): (0.030, 0.35, 0.20),
}
_DECAY = 0.62
_KEYS = ("volume_per_atom", "bulk_modulus_GPa", "bulk_modulus_derivative")


def _summary(loop: int) -> dict:
    structures: dict = {}
    for (name, config_type, source, d3), reference in _REFERENCES.items():
        errors = [e * _DECAY**loop for e in _START_ERROR[name, d3]]
        keys = {}
        for key, ref, error in zip(_KEYS, reference, errors, strict=True):
            model = ref * (1 + error)
            keys[key] = {
                "model": model,
                "reference": ref,
                "error": model - ref,
                # committee spread: a third of the error, plus a floor
                "committee_std": abs(model - ref) / 3 + 0.004 * abs(ref),
            }
        entry = structures.setdefault(
            name, {"config_type": config_type, "comparison": {"eos": []}}
        )
        entry["comparison"]["eos"].append(
            {
                "model": "best+D3" if d3 else "best",
                "source": source,
                "level_of_theory": "PBE+D3(BJ)" if d3 else "PBE",
                "keys": keys,
            }
        )
    return {"al_loop": loop, "structures": structures}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp) / "results"
        for loop in range(5):
            out = results / f"al_loop_{loop}" / "external_property_validation"
            out.mkdir(parents=True)
            comparison_table(_summary(loop)).write_csv(out / COMPARISON_FILE)
        plots = Path(tmp) / "plots"
        plot_errors(comparison_table(_summary(2)), plots)
        plot_errors_across_loops(
            read_comparisons_across_loops(results, COMPARISON_FILE), plots
        )
        for name in ("qoi_error_eos.png", "qoi_error_vs_loop_eos.png"):
            (OUT / name).write_bytes((plots / name).read_bytes())
            print(OUT / name)


if __name__ == "__main__":
    main()
