#!/usr/bin/env python3
"""View saved best ARIEL individuals without rerunning evolution."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from ariel.ec import Individual

# Import the sibling experiment runner robustly whether this script is launched
# from the repository root or from inside experiments/.
try:
    from run_body_brain_length_experiments import (
        CONDITIONS,
        ENCODINGS,
        ENVIRONMENTS,
        Config,
        LengthConditionExperiment,
    )
except ModuleNotFoundError:
    from experiments.run_body_brain_length_experiments import (
        CONDITIONS,
        ENCODINGS,
        ENVIRONMENTS,
        Config,
        LengthConditionExperiment,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reconstruct and view saved best ARIEL individuals.")
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--environment", choices=ENVIRONMENTS)
    p.add_argument("--encoding", choices=ENCODINGS)
    p.add_argument("--condition", choices=CONDITIONS)
    p.add_argument("--seed", type=int)
    p.add_argument("--all-seeds", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--list", action="store_true")
    return p.parse_args()


def choose_root(requested: Path | None) -> Path:
    if requested is not None:
        root = requested.expanduser().resolve()
        if not root.exists():
            raise SystemExit(f"Experiment root does not exist: {root}")
        return root

    for candidate in (
        Path("__data__") / "body_brain_length_environment_matrix",
        Path("data"),
    ):
        if candidate.exists():
            return candidate.resolve()

    raise SystemExit("Could not find experiment data automatically. Pass --root.")


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as f:
            value = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"Could not read {path}: {e}") from e
    if not isinstance(value, dict):
        raise SystemExit(f"Expected a JSON object in {path}")
    return value


def run_identity(best_path: Path, payload: dict[str, Any]) -> tuple[str, str, str, Any]:
    environment = payload.get("environment", best_path.parents[3].name)
    encoding = payload.get("encoding", best_path.parents[2].name)
    condition = payload.get("condition", best_path.parents[1].name)

    seed = payload.get("seed")
    if seed is None and best_path.parent.name.startswith("seed_"):
        try:
            seed = int(best_path.parent.name.split("seed_", 1)[1])
        except ValueError:
            seed = best_path.parent.name
    return str(environment), str(encoding), str(condition), seed


def config_from_best(payload: dict[str, Any], best_path: Path) -> Config:
    raw = payload.get("config")
    if not isinstance(raw, dict):
        raw = load_json(best_path.parent / "config.json")

    valid_names = {f.name for f in fields(Config)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}

    if "output_root" in filtered:
        filtered["output_root"] = Path(filtered["output_root"])
    else:
        filtered["output_root"] = best_path.parents[4]

    filtered["eval_workers"] = 1
    filtered["visualize"] = False

    missing = valid_names - set(filtered)
    if missing:
        raise SystemExit(
            "Saved config is missing required fields: " + ", ".join(sorted(missing))
        )
    return Config(**filtered)


def individual_from_best(payload: dict[str, Any]) -> Individual:
    genotype = payload.get("genotype")
    if not isinstance(genotype, dict):
        raise SystemExit("best.json does not contain a valid genotype.")

    ind = Individual()
    ind.genotype = genotype

    try:
        fitness = float(payload.get("fitness"))
        if np.isfinite(fitness):
            ind.fitness = fitness
    except (TypeError, ValueError):
        pass

    ind.tags["valid"] = True
    ind.tags["metrics"] = payload.get("metrics", {})
    ind.requires_eval = False
    return ind


def print_graph_summary(
    experiment: LengthConditionExperiment,
    individual: Individual,
    payload: dict[str, Any],
    best_path: Path,
) -> None:
    environment, encoding, condition, seed = run_identity(best_path, payload)
    graph = experiment.decode_individual(individual)

    if graph is None:
        raise SystemExit(f"Saved genotype could not be decoded/validated: {best_path}")

    print("\n" + "=" * 78)
    print(f"{environment.upper()} | {encoding.upper()} | {condition} | seed {seed}")
    try:
        print(f"Stored fitness: {float(payload.get('fitness')):.6f}")
    except (TypeError, ValueError):
        print(f"Stored fitness: {payload.get('fitness')}")
    print(f"Source: {best_path}")
    print("-" * 78)

    metrics = experiment.morphology_metrics(graph)
    print(
        f"Morphology: {metrics['modules']} modules | "
        f"{metrics['bricks']} bricks | {metrics['hinges']} hinges"
    )

    if np.isfinite(metrics["mean_brick_length_mm"]):
        print(
            "Brick lengths: "
            f"mean={metrics['mean_brick_length_mm']:.1f} mm | "
            f"std={metrics['std_brick_length_mm']:.1f} mm | "
            f"min={metrics['min_brick_length_mm']:.1f} mm | "
            f"max={metrics['max_brick_length_mm']:.1f} mm"
        )

    print("\nModules:")
    print(f"{'node':>8}  {'type':<12}  {'length_mm':>10}  {'rotation':<14}  {'degree':>6}")
    print("-" * 64)

    for node_id, data in graph.nodes(data=True):
        module_type = str(data.get("type", "?"))
        length = data.get("length")
        if length is None:
            length_text = "-"
        else:
            try:
                length_text = f"{float(length) * 1000.0:.1f}"
            except (TypeError, ValueError):
                length_text = "?"
        rotation = str(data.get("rotation", "-"))
        print(
            f"{str(node_id):>8}  {module_type:<12}  "
            f"{length_text:>10}  {rotation:<14}  {graph.degree[node_id]:>6}"
        )

    print("\nConnections:")
    for a, b in graph.edges():
        edge_data = graph.get_edge_data(a, b) or {}
        print(f"  {a} -> {b}" + (f"  {edge_data}" if edge_data else ""))

    if "length_gene" in individual.genotype:
        print(f"\nGlobal length gene: {float(individual.genotype['length_gene']):.6f}")

    stored = payload.get("metrics")
    if isinstance(stored, dict):
        keys = (
            "forward_displacement",
            "path_efficiency",
            "mean_speed",
            "min_z",
            "fell",
            "controller_effort",
        )
        available = [(k, stored[k]) for k in keys if k in stored]
        if available:
            print("\nStored evaluation metrics:")
            for k, v in available:
                print(f"  {k}: {v}")

    print("=" * 78)


def find_best_files(
    root: Path,
    environment: str | None,
    encoding: str | None,
    condition: str | None,
    seed: int | None,
) -> list[Path]:
    selected: list[Path] = []
    for path in sorted(root.rglob("best.json")):
        payload = load_json(path)
        env, enc, cond, run_seed = run_identity(path, payload)
        if environment is not None and env != environment:
            continue
        if encoding is not None and enc != encoding:
            continue
        if condition is not None and cond != condition:
            continue
        if seed is not None:
            try:
                if int(run_seed) != seed:
                    continue
            except (TypeError, ValueError):
                continue
        selected.append(path)
    return selected


def list_runs(root: Path) -> None:
    files = find_best_files(root, None, None, None, None)
    print(f"{'environment':<12} {'encoding':<8} {'condition':<26} {'seed':>6} {'fitness':>12}")
    print("-" * 70)
    for path in files:
        payload = load_json(path)
        env, enc, cond, seed = run_identity(path, payload)
        try:
            fit = f"{float(payload.get('fitness')):.6f}"
        except (TypeError, ValueError):
            fit = str(payload.get("fitness"))
        print(f"{env:<12} {enc:<8} {cond:<26} {str(seed):>6} {fit:>12}")
    print(f"\n{len(files)} completed saved run(s).")


def view_best(best_path: Path, summary_only: bool) -> None:
    payload = load_json(best_path)
    cfg = config_from_best(payload, best_path)

    # worker_mode=True avoids deleting/recreating evaluations.csv, generations.csv, or config.json.
    experiment = LengthConditionExperiment(cfg, worker_mode=True)
    individual = individual_from_best(payload)

    print_graph_summary(experiment, individual, payload, best_path)

    if summary_only:
        return

    print("\nOpening MuJoCo viewer. Close it to return to the terminal.")
    experiment.evaluate_one(individual, mode="launcher")


def main() -> None:
    args = parse_args()
    root = choose_root(args.root)

    if args.list:
        list_runs(root)
        return

    if args.environment is None or args.encoding is None or args.condition is None:
        raise SystemExit("--environment, --encoding and --condition are required unless --list is used.")

    if args.all_seeds and args.seed is not None:
        raise SystemExit("Use either --seed or --all-seeds, not both.")
    if not args.all_seeds and args.seed is None:
        raise SystemExit("Specify either --seed N or --all-seeds.")

    files = find_best_files(
        root,
        args.environment,
        args.encoding,
        args.condition,
        None if args.all_seeds else args.seed,
    )
    if not files:
        raise SystemExit("No matching completed best.json was found.")

    print(f"Found {len(files)} saved best individual(s).")
    for i, path in enumerate(files, start=1):
        if len(files) > 1:
            print(f"\n[{i}/{len(files)}]")
        view_best(path, args.summary_only)


if __name__ == "__main__":
    main()
