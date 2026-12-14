"""Unit tests for external_property_validation/plots.py: the per-loop QoI
error and parity plots, and the error against the AL loop, from real
comparison tables (runner.comparison_table)."""

from pathlib import Path

import polars as pl
import pytest

from alomancy.external_property_validation.plots import (
    plot_errors,
    plot_errors_across_loops,
    read_comparisons_across_loops,
)
from alomancy.external_property_validation.runner import (
    COMPARISON_FILE,
    comparison_table,
)


def _summary(al_loop: int, b0: float, *, std: float | None = 2.0) -> dict:
    """A summary with eos and elastic comparisons for two structures, one
    compared with an MP and a DFT reference and with model + D3."""

    def keys(**pairs):
        out = {}
        for key, (model, reference) in pairs.items():
            out[key] = {
                "model": model,
                "reference": reference,
                "error": model - reference,
            }
            if std is not None:
                out[key]["committee_std"] = std
        return out

    def comparison(model, source, **pairs):
        return {
            "model": model,
            "source": source,
            "level_of_theory": "DFT PBE",
            "keys": keys(**pairs),
        }

    return {
        "al_loop": al_loop,
        "structures": {
            "Pd_init_MP_0": {
                "config_type": "init_MP",
                "comparison": {
                    "eos": [
                        comparison(
                            "best",
                            "dft",
                            bulk_modulus_GPa=(b0, 170.0),
                            volume_per_atom=(14.6, 14.7),
                        ),
                        comparison(
                            "best+D3", "user", bulk_modulus_GPa=(b0 + 10, 200.0)
                        ),
                    ],
                    "elastic_constants": [
                        {
                            **comparison(
                                "best", "mp", bulk_modulus_hill_GPa=(b0, 167.0)
                            ),
                            "keys": {
                                **keys(bulk_modulus_hill_GPa=(b0, 167.0)),
                                "elastic_eigenvalues_GPa": {
                                    "model": [1.0, 2.0],
                                    "reference": [1.1, 2.1],
                                    "error": [-0.1, -0.1],
                                },
                            },
                        }
                    ],
                },
            },
            "Cu_init_MP_1": {
                "config_type": "init_MP",
                "comparison": {
                    "eos": [
                        comparison("best", "dft", bulk_modulus_GPa=(b0 - 40, 140.0))
                    ]
                },
            },
        },
    }


@pytest.mark.unit
def test_table_carries_loop_and_relative_error():
    table = comparison_table(_summary(3, 180.0))
    row = table.filter(
        (pl.col("structure") == "Pd_init_MP_0")
        & (pl.col("key") == "bulk_modulus_GPa")
        & (pl.col("model") == "best")
    ).row(0, named=True)
    assert row["al_loop"] == 3
    assert row["relative_error"] == pytest.approx(10 / 170)


@pytest.mark.unit
def test_error_and_parity_plot_per_test(tmp_path):
    paths = plot_errors(comparison_table(_summary(0, 180.0)), tmp_path)
    assert sorted(p.name for p in paths) == [
        "qoi_error_elastic_constants.png",
        "qoi_error_eos.png",
        "qoi_parity_elastic_constants.png",
        "qoi_parity_eos.png",
    ]
    assert all(p.stat().st_size > 0 for p in paths)


@pytest.mark.unit
def test_without_committee_std_the_plots_still_draw(tmp_path):
    assert (
        len(plot_errors(comparison_table(_summary(0, 180.0, std=None)), tmp_path)) == 4
    )


@pytest.mark.unit
def test_nothing_to_compare_draws_nothing(tmp_path):
    assert plot_errors(comparison_table({"structures": {}}), tmp_path) == []


def _write_loop(results: Path, loop: int, b0: float, **kwargs) -> None:
    out = results / f"al_loop_{loop}" / "external_property_validation"
    out.mkdir(parents=True)
    comparison_table(_summary(loop, b0, **kwargs)).write_csv(out / COMPARISON_FILE)


@pytest.mark.unit
def test_error_against_the_loop_needs_two_loops(tmp_path):
    results = tmp_path / "results"
    _write_loop(results, 0, 150.0)
    one = read_comparisons_across_loops(results, COMPARISON_FILE)
    assert plot_errors_across_loops(one, tmp_path / "plots") == []

    _write_loop(results, 2, 175.0, std=None)  # an all-null std column
    both = read_comparisons_across_loops(results, COMPARISON_FILE)
    assert sorted(both["al_loop"].unique().to_list()) == [0, 2]
    assert both["committee_std"].dtype == pl.Float64
    paths = plot_errors_across_loops(both, tmp_path / "plots")
    assert sorted(p.name for p in paths) == [
        "qoi_error_vs_loop_elastic_constants.png",
        "qoi_error_vs_loop_eos.png",
    ]


@pytest.mark.unit
def test_no_loops_give_an_empty_table(tmp_path):
    assert read_comparisons_across_loops(tmp_path, COMPARISON_FILE).is_empty()
