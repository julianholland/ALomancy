"""Plots of the QoI errors: the model against each reference, per test.

- ``plot_errors``: one validation run (one loop): per test, the relative
  error of every compared key per structure and reference
  (``qoi_error_<test>.png``) and model against reference
  (``qoi_parity_<test>.png``);
- ``plot_errors_across_loops``: every loop's comparison table: per test, the
  relative error of each key against the AL loop
  (``qoi_error_vs_loop_<test>.png``), drawn once two loops have results.

Both read the comparison table (runner.comparison_table /
external_property_validation_comparison.csv). Scalar keys only: the
elements of list-valued keys (``key[i]``, the elastic eigenvalues) would
crowd the figures and are in the table.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from alomancy.analysis.colors import DIAGONAL_COLOR, PALETTE, setup_alomancy_style

logger = logging.getLogger(__name__)

# One colour per reference source, so a structure's MP and DFT bars differ.
_SOURCE_COLORS = {"mp": PALETTE[0], "dft": PALETTE[1], "user": PALETTE[2]}
_D3_SUFFIX = "+D3"
_PANEL_WIDTH = 4.2


def _scalar_rows(table: pl.DataFrame) -> pl.DataFrame:
    return table.filter(~pl.col("key").str.contains(r"\[", literal=False))


def _panels(n: int) -> tuple[plt.Figure, np.ndarray]:
    cols = min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(_PANEL_WIDTH * cols, 0.6 + 3.4 * rows),
        squeeze=False,
    )
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def _label(row: dict) -> str:
    """structure / source (variant), e.g. ``Pd_init_MP_0 / dft (+D3)``."""
    variant = " (+D3)" if row["model"].endswith(_D3_SUFFIX) else ""
    return f"{row['structure']} / {row['source']}{variant}"


def _relative_percent(row: dict) -> float | None:
    reference = row["reference_value"]
    return None if not reference else 100 * row["error"] / reference


def plot_errors(table: pl.DataFrame, out_dir: Path) -> list[Path]:
    """Per test in *table*: the relative error (%) of every compared key
    per structure and reference, with the committee std as an error bar
    (``qoi_error_<test>.png``), and model against reference with y = x
    (``qoi_parity_<test>.png``). Returns the files written."""
    table = _scalar_rows(table)
    if table.is_empty():
        return []
    setup_alomancy_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (test,), rows in table.group_by(["test"], maintain_order=True):
        keys = rows["key"].unique(maintain_order=True).to_list()
        paths.append(_error_bars(str(test), rows, keys, out_dir))
        paths.append(_parity(str(test), rows, keys, out_dir))
    return paths


def _error_bars(test: str, rows: pl.DataFrame, keys: list[str], out_dir: Path) -> Path:
    fig, axes = _panels(len(keys))
    for ax, key in zip(axes.flat, keys, strict=False):
        entries = rows.filter(pl.col("key") == key).to_dicts()
        labels = [_label(r) for r in entries]
        values = [_relative_percent(r) for r in entries]
        y = np.arange(len(entries))
        for i, (row, value) in enumerate(zip(entries, values, strict=True)):
            if value is None:
                continue
            std = row["committee_std"]
            ax.barh(
                i,
                value,
                color=_SOURCE_COLORS.get(row["source"], PALETTE[3]),
                hatch="//" if row["model"].endswith(_D3_SUFFIX) else None,
                xerr=100 * std / abs(row["reference_value"])
                if std is not None and not np.isnan(std)
                else None,
                capsize=3,
            )
        ax.axvline(0, color=DIAGONAL_COLOR, lw=1)
        ax.set_yticks(y, labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("relative error (%)")
        ax.set_title(key, fontsize=9)
    fig.suptitle(f"{test}: model vs reference")
    fig.tight_layout()
    path = out_dir / f"qoi_error_{test}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _parity(test: str, rows: pl.DataFrame, keys: list[str], out_dir: Path) -> Path:
    fig, axes = _panels(len(keys))
    for ax, key in zip(axes.flat, keys, strict=False):
        entries = rows.filter(pl.col("key") == key)
        for source, group in entries.group_by(["source"], maintain_order=True):
            ax.scatter(
                group["reference_value"],
                group["model_value"],
                color=_SOURCE_COLORS.get(str(source[0]), PALETTE[3]),
                label=str(source[0]),
                s=25,
            )
        values = np.concatenate(
            [entries["reference_value"].to_numpy(), entries["model_value"].to_numpy()]
        )
        lo, hi = float(values.min()), float(values.max())
        pad = 0.05 * (hi - lo or abs(hi) or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=DIAGONAL_COLOR, lw=1)
        ax.set_xlabel("reference")
        ax.set_ylabel("model")
        ax.set_title(key, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(f"{test}: model against reference")
    fig.tight_layout()
    path = out_dir / f"qoi_parity_{test}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


_NUMERIC = (
    "model_value",
    "reference_value",
    "error",
    "relative_error",
    "committee_std",
)


def read_comparisons_across_loops(
    results_dir: Path, comparison_file: str
) -> pl.DataFrame:
    """Every loop's comparison table (results/al_loop_<n>/
    external_property_validation/<comparison_file>), ``al_loop`` set from
    the directory (a table written before the column existed has none)."""
    frames = []
    for path in sorted(Path(results_dir).glob(f"al_loop_*/*/{comparison_file}")):
        table = pl.read_csv(path, infer_schema_length=None)
        if table.is_empty():
            continue
        loop = int(path.parent.parent.name.rsplit("_", 1)[1])
        frames.append(
            table.with_columns(
                pl.lit(loop).alias("al_loop"),
                *(
                    pl.col(c).cast(pl.Float64, strict=False)
                    for c in _NUMERIC
                    if c in table.columns
                ),
            )
        )
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def plot_errors_across_loops(table: pl.DataFrame, out_dir: Path) -> list[Path]:
    """Per test: the relative error (%) of each key against the AL loop, one
    line per structure, reference and model variant, with the committee std
    as a band (``qoi_error_vs_loop_<test>.png``). Nothing when fewer than
    two loops have results. Returns the files written."""
    if table.is_empty() or table["al_loop"].n_unique() < 2:
        return []
    table = _scalar_rows(table).with_columns(
        (100 * pl.col("error") / pl.col("reference_value")).alias("relative_percent"),
        (100 * pl.col("committee_std") / pl.col("reference_value").abs()).alias(
            "std_percent"
        ),
    )
    setup_alomancy_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (test,), rows in table.group_by(["test"], maintain_order=True):
        keys = rows["key"].unique(maintain_order=True).to_list()
        fig, axes = _panels(len(keys))
        for ax, key in zip(axes.flat, keys, strict=False):
            lines = rows.filter(pl.col("key") == key).sort("al_loop")
            for i, ((structure, source, model), line) in enumerate(
                lines.group_by(["structure", "source", "model"], maintain_order=True)
            ):
                x = line["al_loop"].to_numpy()
                y = line["relative_percent"].to_numpy()
                color = PALETTE[i % len(PALETTE)]
                variant = " (+D3)" if str(model).endswith(_D3_SUFFIX) else ""
                ax.plot(
                    x,
                    y,
                    "o-",
                    color=color,
                    ms=4,
                    label=f"{structure} / {source}{variant}",
                )
                std = line["std_percent"].to_numpy()
                if not np.all(np.isnan(std.astype(float))):
                    ax.fill_between(x, y - std, y + std, color=color, alpha=0.15)
            ax.axhline(0, color=DIAGONAL_COLOR, lw=1)
            ax.set_xlabel("AL loop")
            ax.set_ylabel("relative error (%)")
            ax.set_title(key, fontsize=9)
            ax.xaxis.get_major_locator().set_params(integer=True)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="lower center", fontsize=7, ncol=min(3, len(labels))
        )
        fig.suptitle(f"{test}: error against the AL loop")
        fig.tight_layout(rect=(0, 0.04 + 0.025 * (len(labels) // 3), 1, 1))
        path = out_dir / f"qoi_error_vs_loop_{test}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths
