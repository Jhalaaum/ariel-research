#!/usr/bin/env python3
"""Generate paper-style plots from ARIEL brick-length analysis outputs.

Expected inputs in --analysis-dir:
    seed_results.csv
    seed_condition_ranks.csv
    robustness.csv
    robustness_by_encoding.csv
    morphology_summary.csv

The script creates:
1. Normalized-regret heatmaps by encoding
2. Mean evolved brick length by environment
3. Within-body brick-length variability by environment
4. Win / Top-2 / Bottom-2 frequency plot
5. Encoding x condition interaction plots by environment

Usage:
    uv run python plot_body_brain_length_results.py \
        --analysis-dir data/analysis

or, if using the experiment runner default:
    uv run python plot_body_brain_length_results.py \
        --analysis-dir __data__/body_brain_length_environment_matrix/analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ENV_ORDER = ["flat", "gap", "step", "low-ceiling"]
ENCODING_ORDER = ["nde", "tree", "cppn"]
CONDITION_ORDER = [
    "fixed-75",
    "fixed-150",
    "fixed-225",
    "evolved-global-length",
    "evolved-per-brick-length",
]

EVOLVED_CONDITIONS = [
    "evolved-global-length",
    "evolved-per-brick-length",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate additional plots for the ARIEL brick-length study."
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("data") / "analysis",
        help="Directory containing CSV outputs from the analysis script.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output plot directory. Default: <analysis-dir>/paper_plots",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
    )
    return parser.parse_args()


def read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Required file not found: {path}")
    return pd.read_csv(path)


def order_present(values: pd.Series, preferred: list[str]) -> list[str]:
    present = set(values.dropna().astype(str))
    ordered = [item for item in preferred if item in present]
    ordered += sorted(present - set(ordered))
    return ordered


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_regret_heatmaps(
    seed_ranks: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> None:
    """Heatmap: environment x condition, mean normalized regret, one per encoding."""
    df = seed_ranks.copy()
    df["normalized_regret"] = pd.to_numeric(
        df["normalized_regret"], errors="coerce"
    )
    df = df[np.isfinite(df["normalized_regret"])]

    for encoding in order_present(df["encoding"], ENCODING_ORDER):
        part = df[df["encoding"] == encoding]
        if part.empty:
            continue

        table = (
            part.groupby(["environment", "condition"])["normalized_regret"]
            .mean()
            .unstack("condition")
        )

        environments = [e for e in ENV_ORDER if e in table.index]
        conditions = [c for c in CONDITION_ORDER if c in table.columns]
        table = table.reindex(index=environments, columns=conditions)

        values = table.to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=(10, 5.5))
        image = ax.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            vmin=0.0,
            vmax=1.0,
        )

        ax.set_title(
            f"{encoding.upper()} | mean normalized regret by environment"
        )
        ax.set_xlabel("Brick-length condition")
        ax.set_ylabel("Environment")

        ax.set_xticks(np.arange(len(conditions)))
        ax.set_xticklabels(conditions, rotation=28, ha="right")
        ax.set_yticks(np.arange(len(environments)))
        ax.set_yticklabels(environments)

        for row_idx in range(values.shape[0]):
            for col_idx in range(values.shape[1]):
                value = values[row_idx, col_idx]
                if np.isfinite(value):
                    ax.text(
                        col_idx,
                        row_idx,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                    )

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Mean normalized regret (0 = best, 1 = worst)")

        save_figure(
            fig,
            out_dir / f"regret_heatmap_{encoding}.png",
            dpi,
        )


def plot_mean_evolved_length(
    seed_results: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> None:
    """Plot mean brick length of the final best individual across seeds."""
    column = "best_mean_brick_length_mm"
    if column not in seed_results.columns:
        return

    df = seed_results.copy()
    df = df[df["status"] == "complete"]
    df = df[df["condition"].isin(EVOLVED_CONDITIONS)]
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df[np.isfinite(df[column])]

    for encoding in order_present(df["encoding"], ENCODING_ORDER):
        part = df[df["encoding"] == encoding]
        if part.empty:
            continue

        fig, ax = plt.subplots(figsize=(9, 5.5))

        envs = [e for e in ENV_ORDER if e in set(part["environment"])]
        conditions = [
            c for c in EVOLVED_CONDITIONS if c in set(part["condition"])
        ]

        x = np.arange(len(envs), dtype=float)
        width = 0.34

        for idx, condition in enumerate(conditions):
            means = []
            errors = []

            for env in envs:
                values = part.loc[
                    (part["environment"] == env)
                    & (part["condition"] == condition),
                    column,
                ].dropna()

                means.append(values.mean() if len(values) else np.nan)
                errors.append(
                    values.std(ddof=1) if len(values) > 1 else 0.0
                )

            offset = (idx - (len(conditions) - 1) / 2.0) * width
            ax.errorbar(
                x + offset,
                means,
                yerr=errors,
                marker="o",
                capsize=4,
                linewidth=1.8,
                label=condition,
            )

        ax.set_title(
            f"{encoding.upper()} | evolved brick length by environment"
        )
        ax.set_xlabel("Environment")
        ax.set_ylabel("Mean brick length of final best individual (mm)")
        ax.set_xticks(x)
        ax.set_xticklabels(envs)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

        save_figure(
            fig,
            out_dir / f"evolved_mean_length_{encoding}.png",
            dpi,
        )


def plot_within_body_variability(
    seed_results: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> None:
    """For per-brick evolution, show std of brick lengths within best body."""
    column = "best_std_brick_length_mm"
    if column not in seed_results.columns:
        return

    df = seed_results.copy()
    df = df[
        (df["status"] == "complete")
        & (df["condition"] == "evolved-per-brick-length")
    ]
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df[np.isfinite(df[column])]

    for encoding in order_present(df["encoding"], ENCODING_ORDER):
        part = df[df["encoding"] == encoding]
        if part.empty:
            continue

        envs = [e for e in ENV_ORDER if e in set(part["environment"])]
        data = [
            part.loc[
                part["environment"] == env,
                column,
            ].to_numpy(dtype=float)
            for env in envs
        ]

        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        ax.boxplot(
            data,
            tick_labels=envs,
            showmeans=True,
        )

        ax.set_title(
            f"{encoding.upper()} | within-body brick-length variability"
        )
        ax.set_xlabel("Environment")
        ax.set_ylabel(
            "Std. dev. of brick lengths in final best individual (mm)"
        )
        ax.grid(axis="y", alpha=0.25)

        save_figure(
            fig,
            out_dir / f"per_brick_variability_{encoding}.png",
            dpi,
        )


def plot_win_top2_bottom2(
    seed_ranks: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> None:
    """Frequency with which each condition is winner, top-2, or bottom-2."""
    df = seed_ranks.copy()
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    df = df[np.isfinite(df["rank"])]

    if df.empty:
        return

    rows = []

    for condition in CONDITION_ORDER:
        part = df[df["condition"] == condition]
        if part.empty:
            continue

        rows.append(
            {
                "condition": condition,
                "winner_rate": float((part["rank"] == 1).mean()),
                "top2_rate": float((part["rank"] <= 2).mean()),
                "bottom2_rate": float((part["rank"] >= 4).mean()),
                "n": len(part),
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return

    x = np.arange(len(table))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.bar(
        x - width,
        table["winner_rate"] * 100,
        width,
        label="Winner",
    )
    ax.bar(
        x,
        table["top2_rate"] * 100,
        width,
        label="Top 2",
    )
    ax.bar(
        x + width,
        table["bottom2_rate"] * 100,
        width,
        label="Bottom 2",
    )

    ax.set_title("Cross-setting competitiveness by brick-length condition")
    ax.set_xlabel("Brick-length condition")
    ax.set_ylabel("Share of comparisons (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(table["condition"], rotation=28, ha="right")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        out_dir / "condition_win_top2_bottom2.png",
        dpi,
    )

    table.to_csv(
        out_dir / "condition_win_top2_bottom2.csv",
        index=False,
    )


def plot_encoding_condition_interactions(
    seed_ranks: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> None:
    """Mean normalized regret vs condition, separate line for each encoding."""
    df = seed_ranks.copy()
    df["normalized_regret"] = pd.to_numeric(
        df["normalized_regret"], errors="coerce"
    )
    df = df[np.isfinite(df["normalized_regret"])]

    for environment in [e for e in ENV_ORDER if e in set(df["environment"])]:
        part = df[df["environment"] == environment]
        if part.empty:
            continue

        conditions = [
            c for c in CONDITION_ORDER if c in set(part["condition"])
        ]
        x = np.arange(len(conditions))

        fig, ax = plt.subplots(figsize=(10, 5.5))

        for encoding in order_present(part["encoding"], ENCODING_ORDER):
            enc = part[part["encoding"] == encoding]

            means = []
            errors = []

            for condition in conditions:
                values = enc.loc[
                    enc["condition"] == condition,
                    "normalized_regret",
                ].dropna()

                means.append(values.mean() if len(values) else np.nan)
                errors.append(
                    values.std(ddof=1) / np.sqrt(len(values))
                    if len(values) > 1
                    else 0.0
                )

            ax.errorbar(
                x,
                means,
                yerr=errors,
                marker="o",
                capsize=3,
                linewidth=1.8,
                label=encoding.upper(),
            )

        ax.set_title(
            f"{environment} | encoding × brick-length condition interaction"
        )
        ax.set_xlabel("Brick-length condition")
        ax.set_ylabel("Mean normalized regret (lower is better)")
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=28, ha="right")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

        save_figure(
            fig,
            out_dir / f"interaction_{environment}.png",
            dpi,
        )


def main() -> None:
    args = parse_args()

    analysis_dir = args.analysis_dir.expanduser().resolve()
    out_dir = (
        args.out.expanduser().resolve()
        if args.out is not None
        else analysis_dir / "paper_plots"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    seed_results = read_required(analysis_dir / "seed_results.csv")
    seed_ranks = read_required(analysis_dir / "seed_condition_ranks.csv")

    plot_regret_heatmaps(
        seed_ranks,
        out_dir,
        args.dpi,
    )
    plot_mean_evolved_length(
        seed_results,
        out_dir,
        args.dpi,
    )
    plot_within_body_variability(
        seed_results,
        out_dir,
        args.dpi,
    )
    plot_win_top2_bottom2(
        seed_ranks,
        out_dir,
        args.dpi,
    )
    plot_encoding_condition_interactions(
        seed_ranks,
        out_dir,
        args.dpi,
    )

    print(f"Plots written to: {out_dir}")


if __name__ == "__main__":
    main()
