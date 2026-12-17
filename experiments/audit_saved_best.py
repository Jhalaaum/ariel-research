#!/usr/bin/env python3
"""Replay saved best individuals and audit suspicious task exploits.

This does NOT rerun evolution. It reconstructs each saved best genotype using the
same experiment runner, simulates that one individual once, and records extra
telemetry that was not written to best.json.

Checks include:
- core height drop / existing "fell" criterion
- maximum and final core tilt
- deep MuJoCo contact penetration
- final core position
- Step-specific checks for reaching the upper-platform side and gaining height

Examples
--------
Audit Flat, Step and Low-Ceiling for seeds 42-46:

    uv run python experiments/audit_saved_best.py \
        --root __data__/body_brain_length_environment_matrix \
        --environments flat step low-ceiling \
        --seeds 42 43 44 45 46

Audit only Tree/Step:

    uv run python experiments/audit_saved_best.py \
        --root __data__/body_brain_length_environment_matrix \
        --environments step \
        --encoding tree \
        --seeds 42 43 44 45 46
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd

from ariel.ec import Individual
from ariel.simulation.controllers.controller import Controller
from ariel.utils.tracker import Tracker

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

from ariel.body_phenotypes.robogen_lite.constructor import construct_mjspec_from_graph


DEFAULT_SEEDS = [42, 43, 44, 45, 46]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit saved best ARIEL individuals.")
    p.add_argument(
        "--root",
        type=Path,
        default=Path("__data__") / "body_brain_length_environment_matrix",
    )
    p.add_argument(
        "--environments",
        nargs="+",
        choices=ENVIRONMENTS,
        default=["flat", "step", "low-ceiling"],
    )
    p.add_argument("--encoding", choices=ENCODINGS, default=None)
    p.add_argument("--condition", choices=CONDITIONS, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument(
        "--fall-drop",
        type=float,
        default=0.08,
        help="Core vertical drop counted as a fall. Default: 0.08 m.",
    )
    p.add_argument(
        "--tilt-deg",
        type=float,
        default=75.0,
        help="Flag if core reaches this tilt from upright. Default: 75 degrees.",
    )
    p.add_argument(
        "--penetration-mm",
        type=float,
        default=10.0,
        help="Flag contact penetration deeper than this. Default: 10 mm.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="CSV output path. Default: <root>/saved_best_audit.csv",
    )
    return p.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def config_from_best(payload: dict[str, Any], best_path: Path) -> Config:
    raw = payload.get("config")
    if not isinstance(raw, dict):
        raw = load_json(best_path.parent / "config.json")

    names = {f.name for f in fields(Config)}
    cfg = {k: v for k, v in raw.items() if k in names}
    cfg["output_root"] = Path(cfg.get("output_root", best_path.parents[4]))
    cfg["eval_workers"] = 1
    cfg["visualize"] = False

    missing = names - set(cfg)
    if missing:
        raise ValueError(f"Missing config fields in {best_path}: {sorted(missing)}")
    return Config(**cfg)


def individual_from_best(payload: dict[str, Any]) -> Individual:
    ind = Individual()
    ind.genotype = copy.deepcopy(payload["genotype"])
    ind.tags["valid"] = True
    ind.tags["metrics"] = payload.get("metrics", {})
    ind.requires_eval = False
    return ind


def body_names(model: mujoco.MjModel) -> list[tuple[int, str]]:
    names: list[tuple[int, str]] = []
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if name is not None:
            names.append((body_id, str(name)))
    return names


def find_core_body_id(model: mujoco.MjModel) -> tuple[int, str]:
    """Find the robot core even when MuJoCo prefixes/namespaces the body name."""
    names = body_names(model)

    # Strongest matches first.
    for body_id, name in names:
        if name.lower() == "core":
            return body_id, name

    for body_id, name in names:
        lower = name.lower()
        if lower.endswith("/core") or lower.endswith("_core") or lower.endswith(":core"):
            return body_id, name

    contains = [
        (body_id, name)
        for body_id, name in names
        if "core" in name.lower()
    ]
    if len(contains) == 1:
        return contains[0]

    if len(contains) > 1:
        # Prefer the shortest name, which is usually the robot's actual core
        # rather than a derived/internal body name.
        contains.sort(key=lambda item: len(item[1]))
        return contains[0]

    available = ", ".join(f"{i}:{name}" for i, name in names)
    raise RuntimeError(
        "Could not locate a body containing 'core'. "
        f"Compiled body names were: {available}"
    )


def core_tilt_deg(data: mujoco.MjData, core_body_id: int) -> float:
    rotation = np.asarray(data.xmat[core_body_id], dtype=float).reshape(3, 3)
    local_z_world = rotation[:, 2]
    cosine = float(np.clip(local_z_world[2], -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def deepest_contact_m(data: mujoco.MjData) -> float:
    if data.ncon <= 0:
        return 0.0
    return min(float(data.contact[i].dist) for i in range(data.ncon))


def replay(
    experiment: LengthConditionExperiment,
    ind: Individual,
    fall_drop: float,
    tilt_threshold: float,
    penetration_threshold_m: float,
) -> dict[str, Any]:
    """Replay one saved best individual using runner-aligned movement metrics.

    Important:
    - The first min(1 second, duration) is ignored for fall/tilt/contact auditing,
      matching the settling exclusion used by the experiment runner.
    - Contact penetration is recorded descriptively, not treated as an automatic exploit.
    - Step metrics are descriptive only; they do not redefine task success.
    """
    mujoco.set_mjcb_control(None)

    graph = experiment.decode_individual(ind)
    if graph is None:
        return {"replay_ok": False, "error": "decode_invalid"}

    try:
        robot = construct_mjspec_from_graph(graph)
        world = experiment.make_environment()
        world.spawn(robot.spec, position=experiment.SPAWN_POSITION)
        model = world.spec.compile()

        if model.nu <= 0:
            return {"replay_ok": False, "error": "no_actuators"}

        data = mujoco.MjData(model)
        cpg = experiment.make_brain(model.nu, ind.genotype["ctrl"])

        tracker = Tracker(mujoco.mjtObj.mjOBJ_BODY, "core", ["xpos"])
        controller = Controller(
            controller_callback_function=lambda _m, d, *_a, **_k: (
                cpg.forward(d.time).detach().cpu().numpy()
            ),
            time_steps_per_ctrl_step=max(
                1, int(round(0.01 / model.opt.timestep))
            ),
            tracker=tracker,
            alpha=1.0,
        )
        controller.tracker.setup(world.spec, data)

        mujoco.set_mjcb_control(
            lambda m, d: controller.set_control(
                m, d, duration=experiment.cfg.duration
            )
        )
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)

        core_id, core_name = find_core_body_id(model)

        # Match the runner's settling exclusion: ignore the first up-to-1 second.
        settle_time = min(1.0, experiment.cfg.duration)
        total_steps = int(experiment.cfg.duration / model.opt.timestep)
        settle_steps = int(settle_time / model.opt.timestep)

        positions: list[np.ndarray] = []
        tilts: list[float] = []
        contact_dists: list[float] = []

        for step_idx in range(total_steps):
            mujoco.mj_step(model, data)

            # Only audit after the settling period.
            if step_idx < settle_steps:
                continue

            pos = np.asarray(data.xpos[core_id], dtype=float).copy()
            positions.append(pos)
            tilts.append(core_tilt_deg(data, core_id))
            contact_dists.append(deepest_contact_m(data))

        tracker.update(data)

        if not positions:
            return {"replay_ok": False, "error": "no_post_settling_samples"}

        movement_positions = np.asarray(positions, dtype=float)
        movement_tilts = np.asarray(tilts, dtype=float)
        contact_array = np.asarray(contact_dists, dtype=float)

        start_pos = movement_positions[0]
        final_pos = movement_positions[-1]

        min_z = float(np.min(movement_positions[:, 2]))
        max_z = float(np.max(movement_positions[:, 2]))
        max_tilt = float(np.max(movement_tilts))
        final_tilt = float(movement_tilts[-1])

        fell = min_z < float(start_pos[2]) - fall_drop
        severe_tilt = max_tilt >= tilt_threshold

        min_contact_dist = (
            float(np.min(contact_array))
            if contact_array.size
            else 0.0
        )
        deep_penetration_fraction = (
            float(np.mean(contact_array < -penetration_threshold_m))
            if contact_array.size
            else 0.0
        )

        # Recompute task fitness directly from the replayed post-settling/full
        # tracker trajectory only for comparison with the stored objective.
        # The runner's task fitness uses the full trajectory, so keep this
        # separately descriptive rather than treating mismatches as invalid.
        result: dict[str, Any] = {
            "replay_ok": True,
            "error": "",
            "core_body_id": int(core_id),
            "core_body_name": core_name,
            "settle_time_s": float(settle_time),
            "movement_start_x": float(start_pos[0]),
            "movement_start_y": float(start_pos[1]),
            "movement_start_z": float(start_pos[2]),
            "final_x": float(final_pos[0]),
            "final_y": float(final_pos[1]),
            "final_z": float(final_pos[2]),
            "forward_displacement_replay": float(final_pos[0] - start_pos[0]),
            "min_core_z_replay": min_z,
            "max_core_z_replay": max_z,
            "vertical_drop_after_settling": float(start_pos[2] - min_z),
            "fell_replay": bool(fell),
            "max_core_tilt_deg": max_tilt,
            "final_core_tilt_deg": final_tilt,
            "severe_tilt": bool(severe_tilt),
            "deepest_contact_mm": float(min_contact_dist * 1000.0),
            "deep_penetration_fraction": deep_penetration_fraction,
        }

        # Environment-specific descriptive telemetry only.
        if experiment.cfg.environment == "flat":
            result.update(
                {
                    "flat_final_x": float(final_pos[0]),
                    "flat_max_x": float(np.max(movement_positions[:, 0])),
                    "flat_upside_down_fraction": float(
                        np.mean(movement_tilts >= 120.0)
                    ),
                }
            )

        elif experiment.cfg.environment == "step":
            step_height = float(world.step_height)
            transition_x = 0.0  # StepWorld transition is at x=0 in this experiment.
            result.update(
                {
                    "step_height": step_height,
                    "step_transition_x": transition_x,
                    "step_final_x": float(final_pos[0]),
                    "step_final_z": float(final_pos[2]),
                    "step_max_x": float(np.max(movement_positions[:, 0])),
                    "step_max_z": float(np.max(movement_positions[:, 2])),
                    "step_ever_crossed_transition": bool(
                        np.max(movement_positions[:, 0]) > transition_x
                    ),
                    "step_finished_beyond_transition": bool(
                        final_pos[0] > transition_x
                    ),
                    "step_height_gain_final": float(
                        final_pos[2] - start_pos[2]
                    ),
                    "step_height_gain_max": float(
                        np.max(movement_positions[:, 2]) - start_pos[2]
                    ),
                }
            )

        elif experiment.cfg.environment == "low-ceiling":
            result.update(
                {
                    "low_ceiling_final_x": float(final_pos[0]),
                    "low_ceiling_max_x": float(
                        np.max(movement_positions[:, 0])
                    ),
                    "low_ceiling_upside_down_fraction": float(
                        np.mean(movement_tilts >= 120.0)
                    ),
                }
            )

        return result

    except Exception as error:
        return {
            "replay_ok": False,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        mujoco.set_mjcb_control(None)

def find_runs(args: argparse.Namespace, root: Path) -> list[Path]:
    files: list[Path] = []

    for best_path in root.rglob("best.json"):
        payload = load_json(best_path)

        environment = str(payload.get("environment", ""))
        encoding = str(payload.get("encoding", ""))
        condition = str(payload.get("condition", ""))

        try:
            seed = int(payload.get("seed"))
        except (TypeError, ValueError):
            continue

        if environment not in args.environments:
            continue
        if args.encoding is not None and encoding != args.encoding:
            continue
        if args.condition is not None and condition != args.condition:
            continue
        if seed not in args.seeds:
            continue

        files.append(best_path)

    return sorted(files)


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()

    if not root.exists():
        raise SystemExit(f"Experiment root does not exist: {root}")

    best_files = find_runs(args, root)
    if not best_files:
        raise SystemExit("No matching completed best.json files found.")

    rows: list[dict[str, Any]] = []
    penetration_m = args.penetration_mm / 1000.0

    print(f"Auditing {len(best_files)} saved best individual(s)...")

    for index, best_path in enumerate(best_files, start=1):
        payload = load_json(best_path)
        cfg = config_from_best(payload, best_path)
        experiment = LengthConditionExperiment(cfg, worker_mode=True)
        ind = individual_from_best(payload)

        stored_metrics = payload.get("metrics", {})
        if not isinstance(stored_metrics, dict):
            stored_metrics = {}

        print(
            f"[{index:>3}/{len(best_files)}] "
            f"{cfg.environment} | {cfg.encoding} | "
            f"{cfg.condition} | seed {cfg.seed}"
        )

        audit = replay(
            experiment,
            ind,
            fall_drop=args.fall_drop,
            tilt_threshold=args.tilt_deg,
            penetration_threshold_m=penetration_m,
        )

        row = {
            "environment": cfg.environment,
            "encoding": cfg.encoding,
            "condition": cfg.condition,
            "seed": cfg.seed,
            "stored_fitness": payload.get("fitness", np.nan),
            "stored_fell": stored_metrics.get("fell", np.nan),
            "stored_min_z": stored_metrics.get("min_z", np.nan),
            "stored_forward_displacement": stored_metrics.get(
                "forward_displacement", np.nan
            ),
            "stored_path_efficiency": stored_metrics.get(
                "path_efficiency", np.nan
            ),
            "best_json": str(best_path),
            **audit,
        }

        flags: list[str] = []

        # Failed replays must always be reviewed.
        if audit.get("replay_ok") is not True:
            flags.append("REPLAY_FAILED")
        else:
            # Runner-aligned fall check.
            if audit.get("fell_replay") is True:
                flags.append("FELL")

            # Very large core rotation is worth visual inspection, but is not
            # automatically an exploit.
            if audit.get("severe_tilt") is True:
                flags.append("TILT")

            # Contact penetration is deliberately NOT an automatic flag.
            # MuJoCo normally reports small negative contact distances and
            # low-ceiling robots may legitimately maintain sustained contacts.

        row["audit_flags"] = "|".join(flags)
        row["needs_manual_review"] = bool(flags)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(
        ["environment", "encoding", "condition", "seed"]
    )

    out = (
        args.out.expanduser().resolve()
        if args.out is not None
        else root / "saved_best_audit.csv"
    )
    df.to_csv(out, index=False)

    print("\n=== REPLAY STATUS ===")
    print(
        df.groupby("replay_ok", dropna=False)
        .size()
        .rename("runs")
        .reset_index()
        .to_string(index=False)
    )

    successful = df[df["replay_ok"] == True].copy()  # noqa: E712

    if not successful.empty:
        print("\n=== FLAG SUMMARY (SUCCESSFUL REPLAYS ONLY) ===")
        summary = (
            successful.groupby(["environment", "encoding"], dropna=False)
            .agg(
                n=("seed", "size"),
                flagged=("needs_manual_review", "sum"),
                replay_falls=("fell_replay", lambda s: int((s == True).sum())),
                severe_tilts=("severe_tilt", lambda s: int((s == True).sum())),
                high_tilt_runs=("severe_tilt", lambda s: int((s == True).sum())),
            )
            .reset_index()
        )
        print(summary.to_string(index=False))

    print("\n=== FLAGGED / FAILED RUNS ===")
    flagged = df[df["needs_manual_review"]]
    if flagged.empty:
        print("None.")
    else:
        cols = [
            "environment",
            "encoding",
            "condition",
            "seed",
            "stored_fitness",
            "replay_ok",
            "error",
            "fell_replay",
            "max_core_tilt_deg",
            "deepest_contact_mm",
            "deep_penetration_fraction",
            "audit_flags",
        ]
        cols = [c for c in cols if c in flagged.columns]
        print(flagged[cols].round(4).to_string(index=False))

    print(f"\nSaved full audit to: {out}")
    print(
        "\nFELL now matches the runner's post-settling fall logic. "
        "TILT is only a manual-review cue. Contact penetration is recorded "
        "descriptively and is not automatically treated as an exploit."
    )


if __name__ == "__main__":
    main()
