#!/usr/bin/env python3
"""Analyze ARIEL body+brain brick-length experiments.

Expected run layout (discovered recursively below --data):
    <environment>/<encoding>/<condition>/seed_<N>/
        config.json
        evaluations.csv
        generations.csv
        best.json              # only for completed runs

The script does NOT rely on terminal logs or run_summary.csv, so reruns and
duplicate run_summary rows do not corrupt the analysis.

Outputs:
    analysis/run_status.csv
    analysis/seed_results.csv
    analysis/summary.csv
    analysis/seed_condition_ranks.csv
    analysis/robustness.csv
    analysis/robustness_by_encoding.csv
    analysis/morphology_summary.csv
    analysis/convergence.csv
    analysis/plots/*.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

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

# All task fitnesses in the runner are minimised.
LOWER_IS_BETTER = True

BEST_METRIC_COLUMNS = [
    "forward_displacement",
    "lateral_displacement",
    "final_distance_to_target",
    "path_length",
    "path_efficiency",
    "mean_speed",
    "min_z",
    "z_range",
    "fell",
    "controller_effort",
    "modules",
    "bricks",
    "hinges",
    "mean_brick_length_mm",
    "std_brick_length_mm",
    "min_brick_length_mm",
    "max_brick_length_mm",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze the body+brain brick-length experiment matrix."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Root data directory. Run folders are discovered recursively. Default: data",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Analysis output directory. Default: <data>/analysis",
    )
    parser.add_argument(
        "--expected-seeds",
        type=int,
        default=5,
        help="Expected number of seeds per environment/encoding/condition. Default: 5",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Write CSV analysis only.",
    )
    return parser.parse_args()


def safe_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def read_csv_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def finite_or_nan(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def discover_runs(data_root: Path) -> list[Path]:
    """Find run directories by config.json, falling back to seed_* directories."""
    config_dirs = sorted({p.parent for p in data_root.rglob("config.json")})
    if config_dirs:
        return config_dirs

    seed_dirs = sorted(
        {
            p
            for p in data_root.rglob("seed_*")
            if p.is_dir()
            and (
                (p / "best.json").exists()
                or (p / "generations.csv").exists()
                or (p / "evaluations.csv").exists()
            )
        }
    )
    return seed_dirs


def infer_identity(run_dir: Path, config: dict[str, Any]) -> tuple[str, str, str, int | None]:
    environment = str(config.get("environment", ""))
    encoding = str(config.get("encoding", ""))
    condition = str(config.get("condition", ""))
    seed_value = config.get("seed")

    # Fallback to the runner's path convention:
    # .../<environment>/<encoding>/<condition>/seed_<seed>
    if not environment and len(run_dir.parents) >= 3:
        environment = run_dir.parents[2].name
    if not encoding and len(run_dir.parents) >= 2:
        encoding = run_dir.parents[1].name
    if not condition and len(run_dir.parents) >= 1:
        condition = run_dir.parent.name

    if seed_value is None and run_dir.name.startswith("seed_"):
        try:
            seed_value = int(run_dir.name.split("seed_", 1)[1])
        except ValueError:
            seed_value = None

    try:
        seed = int(seed_value) if seed_value is not None else None
    except (TypeError, ValueError):
        seed = None

    return environment, encoding, condition, seed


def load_run(run_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    config = safe_json(run_dir / "config.json")
    best = safe_json(run_dir / "best.json")
    generations = read_csv_safe(run_dir / "generations.csv")
    evaluations = read_csv_safe(run_dir / "evaluations.csv")

    environment, encoding, condition, seed = infer_identity(run_dir, config)

    expected_generations = config.get("generations")
    try:
        expected_generations = int(expected_generations)
    except (TypeError, ValueError):
        expected_generations = None

    max_generation = None
    if not generations.empty and "generation" in generations.columns:
        values = pd.to_numeric(generations["generation"], errors="coerce")
        if values.notna().any():
            max_generation = int(values.max())

    # best.json is only written after EA completion by the supplied runner.
    complete = bool(best)
    if complete:
        status = "complete"
    elif max_generation is not None:
        status = "incomplete"
    elif not evaluations.empty:
        status = "incomplete"
    else:
        status = "empty"

    fitness = finite_or_nan(best.get("fitness"))
    metrics = best.get("metrics", {}) if isinstance(best.get("metrics"), dict) else {}

    row: dict[str, Any] = {
        "environment": environment,
        "encoding": encoding,
        "condition": condition,
        "seed": seed,
        "status": status,
        "complete": complete,
        "fitness": fitness,
        "expected_generations": expected_generations,
        "last_logged_generation": max_generation,
        "generation_rows": int(len(generations)),
        "evaluation_rows": int(len(evaluations)),
        "run_dir": str(run_dir),
    }

    for key in BEST_METRIC_COLUMNS:
        value = metrics.get(key, np.nan)
        if key == "fell":
            row[f"best_{key}"] = value if isinstance(value, bool) else np.nan
        else:
            row[f"best_{key}"] = finite_or_nan(value)

    # Useful for diagnosing incomplete runs: retain the best logged population
    # fitness reached before failure, but never mix it with completed-run fitness.
    if not generations.empty and "best_fitness" in generations.columns:
        logged = pd.to_numeric(generations["best_fitness"], errors="coerce")
        logged = logged[np.isfinite(logged)]
        row["partial_best_fitness"] = (
            float(logged.min()) if len(logged) else float("nan")
        )
    else:
        row["partial_best_fitness"] = float("nan")

    # Return convergence rows only for completed runs in the main convergence analysis.
    conv = generations.copy()
    if not conv.empty:
        conv["environment"] = environment
        conv["encoding"] = encoding
        conv["condition"] = condition
        conv["seed"] = seed
        conv["run_complete"] = complete

    return row, conv


def ci95(values: pd.Series) -> tuple[float, float]:
    """95% t CI when scipy is available; normal approximation otherwise."""
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(x))
    if n == 1:
        return mean, mean

    sem = float(np.std(x, ddof=1) / math.sqrt(n))
    try:
        from scipy.stats import t

        critical = float(t.ppf(0.975, df=n - 1))
    except Exception:
        critical = 1.96

    return mean - critical * sem, mean + critical * sem


def summarise_completed(seed_results: pd.DataFrame, expected_seeds: int) -> pd.DataFrame:
    completed = seed_results[
        (seed_results["status"] == "complete")
        & np.isfinite(pd.to_numeric(seed_results["fitness"], errors="coerce"))
    ].copy()

    keys = ["environment", "encoding", "condition"]
    rows: list[dict[str, Any]] = []

    for group_key, group in completed.groupby(keys, dropna=False):
        values = pd.to_numeric(group["fitness"], errors="coerce")
        values = values[np.isfinite(values)]
        lo, hi = ci95(values)

        environment, encoding, condition = group_key
        rows.append(
            {
                "environment": environment,
                "encoding": encoding,
                "condition": condition,
                "n_complete": int(len(values)),
                "expected_seeds": expected_seeds,
                "completion_rate": float(len(values) / expected_seeds)
                if expected_seeds > 0
                else np.nan,
                "mean_fitness": float(values.mean()) if len(values) else np.nan,
                "median_fitness": float(values.median()) if len(values) else np.nan,
                "std_fitness": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                "sem_fitness": float(values.sem(ddof=1)) if len(values) > 1 else np.nan,
                "min_fitness": float(values.min()) if len(values) else np.nan,
                "max_fitness": float(values.max()) if len(values) else np.nan,
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    summary["condition_rank_by_mean"] = summary.groupby(
        ["environment", "encoding"]
    )["mean_fitness"].rank(method="average", ascending=LOWER_IS_BETTER)

    return summary.sort_values(
        ["environment", "encoding", "condition_rank_by_mean", "condition"]
    ).reset_index(drop=True)


def make_seed_ranks(seed_results: pd.DataFrame) -> pd.DataFrame:
    """Rank conditions within each environment x encoding x seed.

    Also computes range-normalized regret:
        0 = best condition for that exact seed/setting
        1 = worst condition for that exact seed/setting

    This is much safer than comparing raw fitness across different tasks because
    flat/gap/step/low-ceiling use different fitness scales.
    """
    df = seed_results[
        (seed_results["status"] == "complete")
        & np.isfinite(pd.to_numeric(seed_results["fitness"], errors="coerce"))
    ].copy()

    if df.empty:
        return df

    group_keys = ["environment", "encoding", "seed"]
    df["rank"] = df.groupby(group_keys)["fitness"].rank(
        method="average", ascending=LOWER_IS_BETTER
    )

    df["normalized_regret"] = df.groupby(group_keys)["fitness"].transform(
        lambda s: (s - s.min()) / (s.max() - s.min())
        if np.isfinite(s.max() - s.min()) and (s.max() - s.min()) > 1e-12
        else 0.0
    )

    df["is_winner"] = np.isclose(df["rank"], 1.0)
    df["is_top2"] = df["rank"] <= 2.0

    return df.sort_values(group_keys + ["rank", "condition"]).reset_index(drop=True)


def make_robustness(seed_ranks: pd.DataFrame, by_encoding: bool = False) -> pd.DataFrame:
    if seed_ranks.empty:
        return pd.DataFrame()

    group_cols = ["condition"]
    if by_encoding:
        group_cols = ["encoding", "condition"]

    rows = []
    for key, group in seed_ranks.groupby(group_cols, dropna=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        row: dict[str, Any] = {}
        for name, value in zip(group_cols, key_tuple):
            row[name] = value

        row.update(
            {
                "comparisons": int(len(group)),
                "mean_rank": float(group["rank"].mean()),
                "median_rank": float(group["rank"].median()),
                "rank_std": float(group["rank"].std(ddof=1))
                if len(group) > 1
                else np.nan,
                "win_rate": float(group["is_winner"].mean()),
                "top2_rate": float(group["is_top2"].mean()),
                "mean_normalized_regret": float(group["normalized_regret"].mean()),
                "median_normalized_regret": float(group["normalized_regret"].median()),
            }
        )
        rows.append(row)

    result = pd.DataFrame(rows)
    sort_cols = (["encoding"] if by_encoding else []) + [
        "mean_rank",
        "mean_normalized_regret",
    ]
    return result.sort_values(sort_cols).reset_index(drop=True)


def morphology_summary(seed_results: pd.DataFrame) -> pd.DataFrame:
    completed = seed_results[seed_results["status"] == "complete"].copy()
    metrics = [
        "best_modules",
        "best_bricks",
        "best_hinges",
        "best_mean_brick_length_mm",
        "best_std_brick_length_mm",
        "best_min_brick_length_mm",
        "best_max_brick_length_mm",
        "best_forward_displacement",
        "best_path_efficiency",
        "best_controller_effort",
    ]

    available = [col for col in metrics if col in completed.columns]
    if not available or completed.empty:
        return pd.DataFrame()

    agg_spec: dict[str, tuple[str, str]] = {}
    for col in available:
        stem = col.replace("best_", "")
        agg_spec[f"mean_{stem}"] = (col, "mean")
        agg_spec[f"std_{stem}"] = (col, "std")

    result = (
        completed.groupby(["environment", "encoding", "condition"], dropna=False)
        .agg(**agg_spec)
        .reset_index()
    )
    return result


def aggregate_convergence(convergence_frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [df for df in convergence_frames if not df.empty]
    if not frames:
        return pd.DataFrame()

    all_conv = pd.concat(frames, ignore_index=True)
    all_conv = all_conv[all_conv["run_complete"] == True].copy()  # noqa: E712
    if all_conv.empty or "generation" not in all_conv.columns:
        return pd.DataFrame()

    for col in ["generation", "best_fitness", "mean_fitness", "median_fitness"]:
        if col in all_conv.columns:
            all_conv[col] = pd.to_numeric(all_conv[col], errors="coerce")

    rows = []
    keys = ["environment", "encoding", "condition", "generation"]

    for key, group in all_conv.groupby(keys, dropna=False):
        environment, encoding, condition, generation = key
        best = pd.to_numeric(group.get("best_fitness"), errors="coerce")
        best = best[np.isfinite(best)]

        rows.append(
            {
                "environment": environment,
                "encoding": encoding,
                "condition": condition,
                "generation": generation,
                "n_seeds": int(group["seed"].nunique()),
                "mean_best_fitness": float(best.mean()) if len(best) else np.nan,
                "std_best_fitness": float(best.std(ddof=1))
                if len(best) > 1
                else np.nan,
                "sem_best_fitness": float(best.sem(ddof=1))
                if len(best) > 1
                else np.nan,
            }
        )

    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def ordered_conditions(values: pd.Series) -> list[str]:
    present = set(values.dropna().astype(str))
    known = [x for x in CONDITION_ORDER if x in present]
    unknown = sorted(present - set(known))
    return known + unknown


def save_plots(
    seed_results: pd.DataFrame,
    summary: pd.DataFrame,
    robustness: pd.DataFrame,
    convergence: pd.DataFrame,
    plot_dir: Path,
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)

    completed = seed_results[
        (seed_results["status"] == "complete")
        & np.isfinite(pd.to_numeric(seed_results["fitness"], errors="coerce"))
    ].copy()

    # 1. Seed distributions per environment x encoding.
    for (environment, encoding), group in completed.groupby(
        ["environment", "encoding"], dropna=False
    ):
        conditions = ordered_conditions(group["condition"])
        data = [
            group.loc[group["condition"] == condition, "fitness"].astype(float).to_numpy()
            for condition in conditions
        ]
        data = [x[np.isfinite(x)] for x in data]

        if not conditions or not any(len(x) for x in data):
            continue

        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.boxplot(data, tick_labels=conditions, showmeans=True)
        ax.set_title(f"{environment} | {encoding.upper()} | final best fitness across seeds")
        ax.set_ylabel("Final best fitness (lower is better)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / f"fitness_{environment}_{encoding}.png", dpi=180)
        plt.close(fig)

    # 2. Mean convergence curves across completed seeds.
    if not convergence.empty:
        for (environment, encoding), group in convergence.groupby(
            ["environment", "encoding"], dropna=False
        ):
            fig, ax = plt.subplots(figsize=(10, 5.5))
            conditions = ordered_conditions(group["condition"])

            for condition in conditions:
                part = group[group["condition"] == condition].sort_values("generation")
                if part.empty:
                    continue

                x = part["generation"].to_numpy(dtype=float)
                y = part["mean_best_fitness"].to_numpy(dtype=float)
                sem = part["sem_best_fitness"].fillna(0.0).to_numpy(dtype=float)

                line = ax.plot(x, y, label=condition)[0]
                ax.fill_between(
                    x,
                    y - sem,
                    y + sem,
                    alpha=0.15,
                    color=line.get_color(),
                )

            ax.set_title(f"{environment} | {encoding.upper()} | convergence")
            ax.set_xlabel("Generation")
            ax.set_ylabel("Mean best fitness across seeds")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(plot_dir / f"convergence_{environment}_{encoding}.png", dpi=180)
            plt.close(fig)

    # 3. Cross-setting robustness.
    if not robustness.empty:
        plot = robustness.sort_values("mean_rank", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(plot["condition"], plot["mean_rank"])
        ax.set_title("Cross-setting robustness: mean seed-level rank")
        ax.set_ylabel("Mean rank (1 = best)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / "robustness_mean_rank.png", dpi=180)
        plt.close(fig)

        plot = robustness.sort_values("mean_normalized_regret", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(plot["condition"], plot["mean_normalized_regret"])
        ax.set_title("Cross-setting robustness: normalized regret")
        ax.set_ylabel("Mean normalized regret (0 = best, 1 = worst)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / "robustness_normalized_regret.png", dpi=180)
        plt.close(fig)


def print_console_summary(
    run_status: pd.DataFrame,
    summary: pd.DataFrame,
    robustness: pd.DataFrame,
) -> None:
    print("\n=== RUN STATUS ===")
    status_counts = (
        run_status.groupby("status", dropna=False)
        .size()
        .rename("runs")
        .reset_index()
    )
    print(status_counts.to_string(index=False))

    if not summary.empty:
        print("\n=== FINAL FITNESS SUMMARY (completed runs only) ===")
        cols = [
            "environment",
            "encoding",
            "condition",
            "n_complete",
            "mean_fitness",
            "median_fitness",
            "std_fitness",
            "ci95_low",
            "ci95_high",
            "condition_rank_by_mean",
        ]
        print(summary[cols].round(4).to_string(index=False))

    if not robustness.empty:
        print("\n=== CROSS-ENVIRONMENT / CROSS-ENCODING ROBUSTNESS ===")
        print(
            robustness[
                [
                    "condition",
                    "comparisons",
                    "mean_rank",
                    "win_rate",
                    "top2_rate",
                    "mean_normalized_regret",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

        best = robustness.iloc[0]
        print(
            "\nMost consistently competitive condition by mean seed-level rank: "
            f"{best['condition']} (mean rank {best['mean_rank']:.3f})."
        )


def main() -> None:
    args = parse_args()
    data_root = args.data.expanduser().resolve()
    out_dir = (
        args.out.expanduser().resolve()
        if args.out is not None
        else data_root / "analysis"
    )

    if not data_root.exists():
        raise SystemExit(f"Data directory does not exist: {data_root}")

    run_dirs = discover_runs(data_root)
    if not run_dirs:
        raise SystemExit(
            f"No experiment run folders found under {data_root}. "
            "Expected seed_* folders containing config.json/generations.csv/best.json."
        )

    run_rows: list[dict[str, Any]] = []
    convergence_frames: list[pd.DataFrame] = []

    for run_dir in run_dirs:
        row, convergence = load_run(run_dir)
        run_rows.append(row)
        if not convergence.empty:
            convergence_frames.append(convergence)

    run_status = pd.DataFrame(run_rows)

    # Keep only rows that look like this experiment matrix.
    recognised = (
        run_status["environment"].isin(ENV_ORDER)
        & run_status["encoding"].isin(ENCODING_ORDER)
        & run_status["condition"].isin(CONDITION_ORDER)
    )
    if recognised.any():
        run_status = run_status[recognised].copy()

    run_status = run_status.sort_values(
        ["environment", "encoding", "condition", "seed"],
        na_position="last",
    ).reset_index(drop=True)

    seed_results = run_status.copy()
    summary = summarise_completed(seed_results, args.expected_seeds)
    seed_ranks = make_seed_ranks(seed_results)
    robustness = make_robustness(seed_ranks, by_encoding=False)
    robustness_by_encoding = make_robustness(seed_ranks, by_encoding=True)
    morph = morphology_summary(seed_results)
    convergence = aggregate_convergence(convergence_frames)

    out_dir.mkdir(parents=True, exist_ok=True)
    run_status.to_csv(out_dir / "run_status.csv", index=False)
    seed_results.to_csv(out_dir / "seed_results.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    seed_ranks.to_csv(out_dir / "seed_condition_ranks.csv", index=False)
    robustness.to_csv(out_dir / "robustness.csv", index=False)
    robustness_by_encoding.to_csv(
        out_dir / "robustness_by_encoding.csv", index=False
    )
    morph.to_csv(out_dir / "morphology_summary.csv", index=False)
    convergence.to_csv(out_dir / "convergence.csv", index=False)

    if not args.no_plots:
        save_plots(
            seed_results,
            summary,
            robustness,
            convergence,
            out_dir / "plots",
        )

    print_console_summary(run_status, summary, robustness)
    print(f"\nAnalysis written to: {out_dir}")


if __name__ == "__main__":
    main()
