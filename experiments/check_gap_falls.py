#!/usr/bin/env python3
"""Check how widespread the Gap fall/roll exploit is.

Scans completed Gap runs and prints:
    encoding, condition, seed, fitness, fell, min_z

Also reports how many zero/near-zero fitness solutions are marked as fallen.

Usage:
    uv run python experiments/check_gap_falls.py \
        --root __data__/body_brain_length_environment_matrix

Optional:
    --threshold 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect completed Gap runs for fallen low-fitness solutions."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("__data__") / "body_brain_length_environment_matrix",
        help="Experiment output root.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Fitness threshold treated as a near-perfect Gap solution. Default: 0.05",
    )
    return parser.parse_args()


def load_best(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()

    if not root.exists():
        raise SystemExit(f"Experiment root does not exist: {root}")

    gap_root = root / "gap"
    if not gap_root.exists():
        raise SystemExit(f"Gap directory not found: {gap_root}")

    rows = []

    for best_path in sorted(gap_root.rglob("best.json")):
        payload = load_best(best_path)

        metrics = payload.get("metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}

        try:
            fitness = float(payload.get("fitness", np.nan))
        except (TypeError, ValueError):
            fitness = np.nan

        min_z = metrics.get("min_z", np.nan)
        try:
            min_z = float(min_z)
        except (TypeError, ValueError):
            min_z = np.nan

        fell = metrics.get("fell", np.nan)

        rows.append(
            {
                "encoding": payload.get("encoding", best_path.parents[2].name),
                "condition": payload.get("condition", best_path.parents[1].name),
                "seed": payload.get("seed", best_path.parent.name),
                "fitness": fitness,
                "fell": fell,
                "min_z": min_z,
                "near_zero": bool(np.isfinite(fitness) and fitness <= args.threshold),
                "near_zero_and_fell": bool(
                    np.isfinite(fitness)
                    and fitness <= args.threshold
                    and fell is True
                ),
            }
        )

    if not rows:
        raise SystemExit("No completed Gap best.json files found.")

    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["encoding", "condition", "seed"]
    ).reset_index(drop=True)

    print("\n=== ALL COMPLETED GAP RUNS ===")
    print(
        df[
            [
                "encoding",
                "condition",
                "seed",
                "fitness",
                "fell",
                "min_z",
            ]
        ].to_string(index=False)
    )

    print("\n=== SUMMARY BY ENCODING / CONDITION ===")

    summary = (
        df.groupby(["encoding", "condition"], dropna=False)
        .agg(
            n=("fitness", "size"),
            mean_fitness=("fitness", "mean"),
            fall_rate=("fell", lambda s: np.mean(s == True)),  # noqa: E712
            near_zero_rate=("near_zero", "mean"),
            near_zero_fall_rate=(
                "near_zero_and_fell",
                "mean",
            ),
            near_zero_count=("near_zero", "sum"),
            near_zero_fell_count=("near_zero_and_fell", "sum"),
        )
        .reset_index()
    )

    print(summary.round(4).to_string(index=False))

    near_zero = df[df["near_zero"]]
    if len(near_zero):
        fallen = int(near_zero["near_zero_and_fell"].sum())
        total = len(near_zero)
        print(
            f"\nNear-perfect runs (fitness <= {args.threshold}): {total}"
        )
        print(
            f"Near-perfect runs that also fell: {fallen}/{total} "
            f"({fallen / total:.1%})"
        )
    else:
        print(
            f"\nNo completed Gap runs had fitness <= {args.threshold}."
        )

    out = root / "gap_fall_check.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved detailed table to: {out}")


if __name__ == "__main__":
    main()
