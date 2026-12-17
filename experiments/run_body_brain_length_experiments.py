
"""Unified ARIEL body+brain brick-length experiment runner.

Runs body+brain evolution with the same NaCPG controller across:
- encodings: NDE, Tree, CPPN
- environments/tasks: flat/targeted locomotion, gap/gap crossing, step/step traversal, low-ceiling/low-ceiling traversal
- brick-length conditions:
  * fixed-75
  * fixed-150
  * fixed-225
  * evolved-global-length
  * evolved-per-brick-length

The runner can execute one configuration for debugging or a full matrix for
long unattended runs. Every evaluation, generation summary, and final best
individual is written to disk.

Examples
--------
Quick smoke test of one configuration:

    uv run python experiments/run_body_brain_length_experiments.py \
        --environment flat --encoding nde --condition fixed-150 --seed 42 --smoke

Run one realistic configuration:

    uv run python experiments/run_body_brain_length_experiments.py \
        --environment gap --encoding cppn --condition evolved-per-brick-length \
        --seed 42 --pop 30 --generations 30 --dur 15 --eval-workers 6

Run the complete 3 x 5 matrix for 10 consecutive seeds:

    uv run python experiments/run_body_brain_length_experiments.py \
        --environment all --encoding all --condition all --seed 42 --seeds 10 \
        --pop 30 --generations 30 --dur 15 --eval-workers 6

Preview what would run:

    uv run python experiments/run_body_brain_length_experiments.py \
        --environment all --encoding all --condition all --seed 42 --seeds 10 --dry-run

Notes
-----
Keep annotations eagerly evaluated in this file. ARIEL's EAOperation currently
validates callback annotations by object identity, so Population annotations
must remain runtime class objects rather than postponed strings.
"""

import argparse
import contextlib
import copy
import csv
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import torch
from mujoco import viewer
from rich.console import Console
from rich.progress import track

from ariel.body_phenotypes.robogen_lite.collision_validation import is_physically_valid
from ariel.body_phenotypes.robogen_lite.config import (
    ALLOWED_ROTATIONS,
    IDX_OF_CORE,
    NUM_OF_ROTATIONS,
    NUM_OF_TYPES_OF_MODULES,
    ModuleType,
)
from ariel.body_phenotypes.robogen_lite.constructor import construct_mjspec_from_graph
from ariel.body_phenotypes.robogen_lite.cppn_neat.genome import Genome
from ariel.body_phenotypes.robogen_lite.cppn_neat.id_manager import IdManager
from ariel.body_phenotypes.robogen_lite.decoders.cppn_best_first import MorphologyDecoderBestFirst
from ariel.body_phenotypes.robogen_lite.decoders.hi_prob_decoding import HighProbabilityDecoder
from ariel.ec import EA, EAOperation, EASettings, Individual, Population
from ariel.ec.genotypes.nde.nde import NeuralDevelopmentalEncoding
from ariel.ec.genotypes.tree.operators import (
    _prune_invalid_edges,
    crossover_subtree,
    mutate_brick_length,
    mutate_hoist,
    mutate_replace_node,
    mutate_shrink,
    mutate_subtree_replacement,
    random_tree,
)
from ariel.ec.genotypes.tree.tree_genome import TreeGenome
from ariel.ec.genotypes.tree.validation import validate_genome_dict
from ariel.parameters.ariel_modules import ArielModulesConfig
from ariel.simulation.controllers.controller import Controller
from ariel.simulation.controllers.na_cpg import NaCPG, create_fully_connected_adjacency
from ariel.simulation.environments._gap import GapWorld
from ariel.simulation.environments._low_ceiling import LowCeilingWorld
from ariel.simulation.environments._simple_flat_with_target import SimpleFlatWorldWithTarget
from ariel.simulation.environments._step import StepWorld
from ariel.simulation.tasks.gap_crossing import fitness_gap_crossing
from ariel.simulation.tasks.low_ceiling_traversal import fitness_low_ceiling_traversal
from ariel.simulation.tasks.step_traversal import fitness_step_traversal
from ariel.simulation.tasks.targeted_locomotion import distance_to_target
from ariel.utils.tracker import Tracker


console = Console()
ViewerMode = Literal["simple", "launcher"]

ENCODINGS = ("nde", "tree", "cppn")
ENVIRONMENTS = ("flat", "gap", "step", "low-ceiling")
CONDITIONS = (
    "fixed-75",
    "fixed-150",
    "fixed-225",
    "evolved-global-length",
    "evolved-per-brick-length",
)
FIXED_LENGTHS = {
    "fixed-75": 0.075,
    "fixed-150": 0.150,
    "fixed-225": 0.225,
}
INVALID_FITNESS = float("inf")


@dataclass(frozen=True)
class Config:
    encoding: str
    environment: str
    condition: str
    population_size: int
    generations: int
    duration: float
    num_modules: int
    seed: int
    length_mutation_rate: float
    length_sigma: float
    output_root: Path
    visualize: bool
    eval_workers: int


@dataclass
class SimulationMetrics:
    fitness: float = INVALID_FITNESS
    valid: bool = False
    forward_displacement: float = float("nan")
    lateral_displacement: float = float("nan")
    final_distance_to_target: float = float("nan")
    path_length: float = float("nan")
    path_efficiency: float = float("nan")
    mean_speed: float = float("nan")
    min_z: float = float("nan")
    z_range: float = float("nan")
    fell: bool = False
    controller_effort: float = float("nan")
    modules: int = 0
    bricks: int = 0
    hinges: int = 0
    mean_brick_length_mm: float = float("nan")
    std_brick_length_mm: float = float("nan")
    min_brick_length_mm: float = float("nan")
    max_brick_length_mm: float = float("nan")


def scale_length_gene(value: float) -> float:
    config = ArielModulesConfig()
    clipped = float(np.clip(value, 0.0, 1.0))
    return config.BRICK_LENGTH_MIN + clipped * (
        config.BRICK_LENGTH_MAX - config.BRICK_LENGTH_MIN
    )


def reflect_unit(value: float) -> float:
    reflected = float(np.mod(value, 2.0))
    return 2.0 - reflected if reflected > 1.0 else reflected


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


class LengthConditionExperiment:
    """One body+brain evolutionary run for one environment, encoding, and length condition."""

    NDE_GENOTYPE_SIZE = 64
    CPPN_INPUTS = 6

    SPAWN_POSITION = (-0.8, 0.0, 0.1)
    TARGET_POSITION = np.array([5.0, 0.0, 0.5], dtype=float)

    def __init__(self, cfg: Config, worker_mode: bool = False) -> None:
        self.cfg = cfg
        self.worker_mode = worker_mode
        self.rng = np.random.default_rng(cfg.seed)
        self.py_rng = random.Random(cfg.seed)

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.ctrl_genome_size = cfg.num_modules * 4  # phase, frequency, amplitude, asymmetry per joint
        self.per_brick = cfg.condition == "evolved-per-brick-length"
        self.global_length = cfg.condition == "evolved-global-length"
        self.cppn_outputs = 1 + NUM_OF_TYPES_OF_MODULES + NUM_OF_ROTATIONS + (1 if self.per_brick else 0)

        self.output_dir = cfg.output_root / cfg.environment / cfg.encoding / cfg.condition / f"seed_{cfg.seed}"
        self.evaluations_csv = self.output_dir / "evaluations.csv"
        self.generations_csv = self.output_dir / "generations.csv"
        self.best_json = self.output_dir / "best.json"
        self.config_json = self.output_dir / "config.json"
        self.evaluation_round = 0
        self.evaluation_counter = 0
        self.executor: ProcessPoolExecutor | None = None
        self.ea_config: EASettings | None = None

        if not worker_mode:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            for path in (self.evaluations_csv, self.generations_csv):
                if path.exists():
                    path.unlink()
            with self.config_json.open("w", encoding="utf-8") as handle:
                json.dump(json_ready(asdict(cfg)), handle, indent=2)
            self.ea_config = EASettings(is_maximisation=False, num_steps=cfg.generations, target_population_size=cfg.population_size, output_folder=self.output_dir, db_file_name="database.db")
            if cfg.eval_workers > 1:
                self.executor = ProcessPoolExecutor(max_workers=cfg.eval_workers)

        self.nde: NeuralDevelopmentalEncoding | None = None
        self.id_manager: IdManager | None = None

        if cfg.encoding == "nde":
            self.nde = NeuralDevelopmentalEncoding(
                number_of_modules=cfg.num_modules,
                genotype_size=self.NDE_GENOTYPE_SIZE,
            )
        elif cfg.encoding == "cppn":
            self.id_manager = IdManager(
                node_start=self.CPPN_INPUTS + self.cppn_outputs - 1,
                innov_start=(self.CPPN_INPUTS * self.cppn_outputs) - 1,
            )

    def apply_length_condition(
        self,
        graph: Any,
        length_gene: float | None = None,
    ) -> Any:
        if self.cfg.condition in FIXED_LENGTHS:
            length = FIXED_LENGTHS[self.cfg.condition]
        elif self.global_length:
            if length_gene is None:
                raise ValueError("Global-length condition requires length_gene.")
            length = scale_length_gene(length_gene)
        else:
            return graph

        for _, node_data in graph.nodes(data=True):
            if node_data.get("type") == ModuleType.BRICK.name:
                node_data["length"] = length
        return graph

    def decode_nde(
        self,
        genome_data: list[list[float]] | list[np.ndarray],
        length_gene: float | None,
    ):
        assert self.nde is not None

        genotype = [
            np.asarray(chromosome, dtype=np.float32)
            for chromosome in genome_data
        ]

        if self.per_brick:
            outputs = self.nde.forward(genotype)
        else:
            outputs = self.nde.forward(genotype[:3])

        decoder = HighProbabilityDecoder(num_modules=self.cfg.num_modules)
        graph = decoder.probability_matrices_to_graph(*outputs)
        return self.apply_length_condition(graph, length_gene)

    def decode_tree(
        self,
        genome_data: dict | TreeGenome,
        length_gene: float | None,
    ):
        genome = (
            TreeGenome.from_dict(genome_data)
            if isinstance(genome_data, dict)
            else genome_data
        )

        graph = genome.to_networkx()
        return self.apply_length_condition(graph, length_gene)

    def decode_cppn(
        self,
        genome_data: dict | Genome,
        length_gene: float | None,
    ):
        genome = (
            Genome.from_dict(genome_data)
            if isinstance(genome_data, dict)
            else genome_data
        )

        genome.get_node_ordering()

        decoder = MorphologyDecoderBestFirst(
            cppn_genome=genome,
            max_modules=self.cfg.num_modules,
            variable_brick_length=self.per_brick,
        )

        graph = decoder.decode()
        return self.apply_length_condition(graph, length_gene)

    def decode_graph(
        self,
        genome_data: Any,
        length_gene: float | None = None,
    ):
        try:
            if self.cfg.encoding == "nde":
                graph = self.decode_nde(genome_data, length_gene)
            elif self.cfg.encoding == "tree":
                graph = self.decode_tree(genome_data, length_gene)
            elif self.cfg.encoding == "cppn":
                graph = self.decode_cppn(genome_data, length_gene)
            else:
                raise ValueError(f"Unsupported encoding: {self.cfg.encoding}")

            if graph.number_of_nodes() == 0:
                return None

            if not is_physically_valid(graph):
                return None

            return graph

        except (ValueError, RuntimeError, KeyError, IndexError):
            return None

    def decode_individual(self, ind: Individual):
        return self.decode_graph(
            ind.genotype["morph"],
            ind.genotype.get("length_gene"),
        )

    def joint_count(
        self,
        genome_data: Any,
        length_gene: float | None = None,
    ) -> int:
        graph = self.decode_graph(genome_data, length_gene)

        if graph is None:
            return 0

        try:
            return int(
                construct_mjspec_from_graph(graph).spec.compile().nu
            )
        except Exception:
            return 0

    def new_brain_genome(self) -> list[float]:
        return self.rng.uniform(
            -1.0,
            1.0,
            size=self.ctrl_genome_size,
        ).tolist()

    def crossover_brain(
        self,
        first: list[float],
        second: list[float],
    ) -> list[float]:
        a = np.asarray(first, dtype=float)
        b = np.asarray(second, dtype=float)

        size = max(a.size, b.size)

        if a.size != size:
            a = np.resize(a, size)

        if b.size != size:
            b = np.resize(b, size)

        mask = self.rng.random(size) < 0.5
        return np.where(mask, a, b).tolist()

    def mutate_brain(self, ctrl: list[float]) -> list[float]:
        arr = np.asarray(ctrl, dtype=float).copy()
        mask = self.rng.random(arr.shape) < 0.35
        arr[mask] += self.rng.normal(0.0, 0.35, arr.shape)[mask]

        return np.clip(arr, -1.0, 1.0).tolist()

    @staticmethod
    def _slice_brain(ctrl: list[float], n: int) -> np.ndarray:
        params = np.asarray(ctrl, dtype=float)
        required = n * 4

        if params.size < required:
            params = np.resize(params, required)

        return params[:required]

    def make_brain(self, num_joints: int, ctrl: list[float]) -> NaCPG:
        adjacency = create_fully_connected_adjacency(num_joints)

        cpg = NaCPG(
            adjacency_dict=adjacency,
            dt=0.01,
            hard_bounds=(-torch.pi / 2, torch.pi / 2),
            angle_tracking=True,
            seed=self.cfg.seed,
        )

        p = self._slice_brain(ctrl, num_joints)
        n = num_joints

        phase = p[0 * n : 1 * n]
        freq = p[1 * n : 2 * n]
        amp = p[2 * n : 3 * n]
        asym = p[3 * n : 4 * n]

        cpg.set_param_with_dict({"phase": torch.from_numpy(phase * np.pi).float(), "w": torch.from_numpy(0.5 + 3.0 * (freq + 1.0) / 2.0).float(), "amplitudes": torch.from_numpy(0.25 + 1.10 * (amp + 1.0) / 2.0).float(), "ha": torch.from_numpy(asym * 0.75).float()})

        cpg.reset()
        return cpg
    def new_nde_body(self) -> list[list[float]]:
        chromosome_count = 4 if self.per_brick else 3
        chromosomes: list[list[float]] = []

        for idx in range(chromosome_count):
            if idx == 3:
                chromosome = self.rng.uniform(
                    0.0,
                    1.0,
                    self.NDE_GENOTYPE_SIZE,
                )
            else:
                chromosome = self.rng.uniform(
                    -1.0,
                    1.0,
                    self.NDE_GENOTYPE_SIZE,
                )

            chromosomes.append(
                chromosome.astype(np.float32).tolist()
            )

        return chromosomes

    def mutate_nde_body(
        self,
        body: list[list[float]],
    ) -> list[list[float]]:
        child = [
            np.asarray(chromosome, dtype=np.float32).copy()
            for chromosome in body
        ]

        for idx, chromosome in enumerate(child):
            rate = (
                self.cfg.length_mutation_rate
                if idx == 3
                else 0.08
            )

            sigma = (
                self.cfg.length_sigma
                if idx == 3
                else 0.18
            )

            mask = self.rng.random(chromosome.shape) < rate

            chromosome[mask] += self.rng.normal(
                0.0,
                sigma,
                chromosome.shape,
            )[mask]

            if idx == 3:
                chromosome[:] = np.mod(chromosome, 2.0)
                chromosome[:] = np.where(
                    chromosome > 1.0,
                    2.0 - chromosome,
                    chromosome,
                )
            else:
                chromosome[:] = np.clip(
                    chromosome,
                    -4.0,
                    4.0,
                )

        return [
            chromosome.tolist()
            for chromosome in child
        ]

    def crossover_nde_body(
        self,
        first: list[list[float]],
        second: list[list[float]],
    ) -> list[list[float]]:
        child: list[list[float]] = []

        for ch1, ch2 in zip(first, second, strict=True):
            a = np.asarray(ch1, dtype=np.float32)
            b = np.asarray(ch2, dtype=np.float32)

            mask = self.rng.random(a.shape) < 0.5

            child.append(
                np.where(
                    mask,
                    a,
                    b,
                ).astype(np.float32).tolist()
            )

        return child

    def new_tree_body(self) -> TreeGenome:
        return random_tree(self.cfg.num_modules)

    def mutate_tree_body(
        self,
        genome: TreeGenome,
    ) -> TreeGenome:
        child = copy.deepcopy(genome)

        mutation = self.rng.choice(
            ["point", "subtree", "shrink", "hoist"],
            p=[0.65, 0.25, 0.05, 0.05],
        )

        if mutation == "point":
            mutate_replace_node(child)

        elif mutation == "subtree":
            mutate_subtree_replacement(
                child,
                max_modules=self.cfg.num_modules,
            )

        elif mutation == "shrink":
            mutate_shrink(child)

        else:
            mutate_hoist(child)

        if self.rng.random() < 0.35:
            noncore = [
                nid
                for nid in child.nodes
                if nid != IDX_OF_CORE
            ]

            if noncore:
                nid = self.py_rng.choice(noncore)

                module_type = ModuleType[
                    child.nodes[nid]["type"]
                ]

                rotations = [
                    rotation.name
                    for rotation
                    in ALLOWED_ROTATIONS[module_type]
                ]

                if rotations:
                    child.nodes[nid]["rotation"] = (
                        self.py_rng.choice(rotations)
                    )

        if (
            self.per_brick
            and self.rng.random()
            < self.cfg.length_mutation_rate
        ):
            mutate_brick_length(
                child,
                sigma=self.cfg.length_sigma,
            )

        _prune_invalid_edges(child)

        with contextlib.suppress(ValueError):
            validate_genome_dict(child.to_dict())

        return child

    def crossover_tree_body(
        self,
        first: dict,
        second: dict,
    ) -> TreeGenome:
        g1 = TreeGenome.from_dict(first)
        g2 = TreeGenome.from_dict(second)

        c1, c2 = crossover_subtree(g1, g2)

        return (
            c1
            if self.rng.random() < 0.5
            else c2
        )

    def new_cppn_body(self) -> Genome:
        assert self.id_manager is not None

        genome = Genome.random(
            num_inputs=self.CPPN_INPUTS,
            num_outputs=self.cppn_outputs,
            next_node_id=(
                self.id_manager.get_next_node_id()
            ),
            next_innov_id=(
                self.id_manager.get_next_innov_id()
            ),
        )

        for _ in range(3):
            genome.mutate(
                1.0,
                1.0,
                self.id_manager.get_next_innov_id,
                self.id_manager.get_next_node_id,
            )

        return genome

    def mutate_cppn_body(
        self,
        genome: Genome,
    ) -> Genome:
        assert self.id_manager is not None

        child = genome.copy()

        child.mutate(
            0.8,
            0.5,
            self.id_manager.get_next_innov_id,
            self.id_manager.get_next_node_id,
        )

        return child

    @staticmethod
    def crossover_cppn_body(
        first: Individual,
        second: Individual,
    ) -> Genome:
        g1 = Genome.from_dict(
            first.genotype["morph"]
        )

        g2 = Genome.from_dict(
            second.genotype["morph"]
        )

        g1.fitness = (
            first.fitness
            if first.fitness is not None
            else float("inf")
        )

        g2.fitness = (
            second.fitness
            if second.fitness is not None
            else float("inf")
        )

        return g1.crossover(
            g2,
            is_maximisation=False,
        )

    def serialize_body(self, body: Any) -> Any:
        if self.cfg.encoding == "nde":
            return copy.deepcopy(body)

        if isinstance(body, dict):
            return copy.deepcopy(body)

        return body.to_dict()

    def clone_body(self, morph: Any) -> Any:
        if self.cfg.encoding == "nde":
            return copy.deepcopy(morph)

        if self.cfg.encoding == "tree":
            if isinstance(morph, TreeGenome):
                return copy.deepcopy(morph)

            return TreeGenome.from_dict(
                copy.deepcopy(morph)
            )

        if isinstance(morph, Genome):
            return morph.copy()

        return Genome.from_dict(
            copy.deepcopy(morph)
        ).copy()

    def mutate_body(self, body: Any) -> Any:
        if self.cfg.encoding == "nde":
            return self.mutate_nde_body(body)

        if self.cfg.encoding == "tree":
            return self.mutate_tree_body(body)

        return self.mutate_cppn_body(body)

    def crossover_body(
        self,
        first: Individual,
        second: Individual,
    ) -> Any:
        if self.cfg.encoding == "nde":
            return self.crossover_nde_body(
                first.genotype["morph"],
                second.genotype["morph"],
            )

        if self.cfg.encoding == "tree":
            return self.crossover_tree_body(
                first.genotype["morph"],
                second.genotype["morph"],
            )

        return self.crossover_cppn_body(
            first,
            second,
        )

    def make_valid_random_body(
        self,
    ) -> tuple[Any, float | None]:
        attempts = (
            2000
            if self.cfg.encoding == "nde"
            else 200
        )

        for _ in range(attempts):
            try:
                if self.cfg.encoding == "nde":
                    body = self.new_nde_body()

                elif self.cfg.encoding == "tree":
                    body = self.new_tree_body()

                else:
                    body = self.new_cppn_body()

                length_gene = (
                    float(self.rng.random())
                    if self.global_length
                    else None
                )

                if (
                    self.joint_count(
                        body,
                        length_gene,
                    )
                    > 0
                ):
                    return body, length_gene

            except Exception:
                continue

        raise RuntimeError(
            f"Could not create a valid "
            f"{self.cfg.encoding}/"
            f"{self.cfg.condition} body "
            f"with an actuator."
        )

    def create_individual(self) -> Individual:
        body, length_gene = (
            self.make_valid_random_body()
        )

        ind = Individual()

        ind.genotype = {
            "morph": self.serialize_body(body),
            "ctrl": self.new_brain_genome(),
        }

        if self.global_length:
            ind.genotype["length_gene"] = (
                length_gene
            )

        ind.tags["ps"] = False
        ind.tags["valid"] = True
        ind.tags["metrics"] = {}

        return ind

    def mutate_global_length(
        self,
        value: float,
    ) -> float:
        if (
            self.rng.random()
            >= self.cfg.length_mutation_rate
        ):
            return value

        return reflect_unit(
            value
            + float(
                self.rng.normal(
                    0.0,
                    self.cfg.length_sigma,
                )
            )
        )

    def reproduce(
        self,
        population: Population,
    ) -> Population:
        parents = [
            ind
            for ind in population
            if ind.alive
            and ind.tags.get("ps", False)
        ]

        if not parents:
            parents = [
                ind
                for ind in population
                if ind.alive
            ]

        offspring: list[Individual] = []
        target_pool = (
            self.cfg.population_size * 2
        )

        while (
            len(
                [
                    ind
                    for ind in population
                    if ind.alive
                ]
            )
            + len(offspring)
            < target_pool
        ):
            sexual = (
                len(parents) >= 2
                and self.rng.random() < 0.5
            )

            if sexual:
                first, second = (
                    self.py_rng.sample(
                        parents,
                        2,
                    )
                )

                base_body = self.crossover_body(
                    first,
                    second,
                )

                brain = self.crossover_brain(
                    first.genotype["ctrl"],
                    second.genotype["ctrl"],
                )

                if self.global_length:
                    base_length = (
                        float(
                            first.genotype[
                                "length_gene"
                            ]
                        )
                        if self.rng.random()
                        < 0.5
                        else float(
                            second.genotype[
                                "length_gene"
                            ]
                        )
                    )
                else:
                    base_length = None

                fallback_body = self.clone_body(
                    first.genotype["morph"]
                )

                fallback_length = (
                    float(
                        first.genotype[
                            "length_gene"
                        ]
                    )
                    if self.global_length
                    else None
                )

            else:
                parent = self.py_rng.choice(
                    parents
                )

                base_body = self.clone_body(
                    parent.genotype["morph"]
                )

                brain = list(
                    parent.genotype["ctrl"]
                )

                base_length = (
                    float(
                        parent.genotype[
                            "length_gene"
                        ]
                    )
                    if self.global_length
                    else None
                )

                fallback_body = self.clone_body(
                    parent.genotype["morph"]
                )

                fallback_length = base_length

            mutation_attempts = (
                50
                if self.cfg.encoding == "nde"
                else 20
            )

            valid_body = None
            valid_length = None

            for _ in range(
                mutation_attempts
            ):
                candidate_body = (
                    self.mutate_body(
                        self.clone_body(
                            base_body
                        )
                    )
                )

                candidate_length = (
                    self.mutate_global_length(
                        base_length
                    )
                    if self.global_length
                    else None
                )

                if (
                    self.joint_count(
                        candidate_body,
                        candidate_length,
                    )
                    > 0
                ):
                    valid_body = candidate_body
                    valid_length = (
                        candidate_length
                    )
                    break

            if valid_body is None:
                valid_body = fallback_body
                valid_length = (
                    fallback_length
                )

            child = Individual()

            child.genotype = {
                "morph": self.serialize_body(
                    valid_body
                ),
                "ctrl": self.mutate_brain(
                    brain
                ),
            }

            if self.global_length:
                child.genotype[
                    "length_gene"
                ] = valid_length

            child.tags["ps"] = False
            child.tags["valid"] = True
            child.tags["metrics"] = {}

            offspring.append(child)

        population.extend(offspring)
        return population
    @staticmethod
    def fast_physics(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        duration: float,
    ) -> None:
        steps = int(
            duration
            / model.opt.timestep
        )

        for _ in range(steps):
            mujoco.mj_step(
                model,
                data,
            )

    @staticmethod
    def trajectory(
        tracker: Tracker,
    ) -> np.ndarray:
        history = tracker.history.get(
            "xpos",
            {},
        )

        if not history:
            raise ValueError(
                "Tracker produced no xpos history."
            )

        key = next(iter(history))
        trajectory = history[key]

        if not trajectory:
            raise ValueError(
                "Tracker produced an empty trajectory."
            )

        return np.asarray(
            trajectory,
            dtype=float,
        )

    @staticmethod
    def morphology_metrics(
        graph: Any,
    ) -> dict[str, Any]:
        module_types = [
            data.get("type")
            for _, data
            in graph.nodes(data=True)
        ]

        lengths = [
            float(data["length"])
            for _, data
            in graph.nodes(data=True)
            if data.get("type")
            == ModuleType.BRICK.name
            and "length" in data
        ]

        result = {
            "modules": int(
                graph.number_of_nodes()
            ),
            "bricks": int(
                module_types.count(
                    ModuleType.BRICK.name
                )
            ),
            "hinges": int(
                module_types.count(
                    ModuleType.HINGE.name
                )
            ),
            "mean_brick_length_mm": float(
                "nan"
            ),
            "std_brick_length_mm": float(
                "nan"
            ),
            "min_brick_length_mm": float(
                "nan"
            ),
            "max_brick_length_mm": float(
                "nan"
            ),
        }

        if lengths:
            millimetres = (
                np.asarray(lengths)
                * 1000.0
            )

            result.update(
                {
                    "mean_brick_length_mm": float(
                        np.mean(
                            millimetres
                        )
                    ),
                    "std_brick_length_mm": float(
                        np.std(
                            millimetres
                        )
                    ),
                    "min_brick_length_mm": float(
                        np.min(
                            millimetres
                        )
                    ),
                    "max_brick_length_mm": float(
                        np.max(
                            millimetres
                        )
                    ),
                }
            )

        return result

    def make_environment(self):
        if self.cfg.environment == "flat":
            return SimpleFlatWorldWithTarget()
        if self.cfg.environment == "gap":
            return GapWorld()
        if self.cfg.environment == "step":
            return StepWorld()
        if self.cfg.environment == "low-ceiling":
            return LowCeilingWorld()
        raise ValueError(f"Unsupported environment: {self.cfg.environment}")

    def task_fitness(self, positions: np.ndarray, world: Any) -> float:
        if self.cfg.environment == "flat":
            return distance_to_target(positions[-1], self.TARGET_POSITION)
        if self.cfg.environment == "gap":
            return fitness_gap_crossing(positions, gap_width=world.gap_width)
        if self.cfg.environment == "step":
            return fitness_step_traversal(positions, step_height=world.step_height, target_x=world.platform_length / 2.0)
        if self.cfg.environment == "low-ceiling":
            return fitness_low_ceiling_traversal(positions, target_x=world.corridor_length / 2.0 - 0.25, corridor_width=world.corridor_width)
        raise ValueError(f"Unsupported environment: {self.cfg.environment}")

    def evaluate_one(self, ind: Individual, mode: ViewerMode = "simple") -> SimulationMetrics:
        mujoco.set_mjcb_control(None)
        graph = self.decode_individual(ind)
        if graph is None:
            return SimulationMetrics()

        try:
            robot = construct_mjspec_from_graph(graph)
            world = self.make_environment()
            world.spawn(robot.spec, position=self.SPAWN_POSITION)
            model = world.spec.compile()
            if model.nu <= 0:
                return SimulationMetrics()

            data = mujoco.MjData(model)
            cpg = self.make_brain(model.nu, ind.genotype["ctrl"])
            tracker = Tracker(mujoco.mjtObj.mjOBJ_BODY, "core", ["xpos"])
            controller = Controller(controller_callback_function=lambda _m, d, *_a, **_k: np.zeros(model.nu) if self.cfg.environment == "gap" and d.time < 3.0 else cpg.forward(d.time - 3.0 if self.cfg.environment == "gap" else d.time).detach().cpu().numpy(), time_steps_per_ctrl_step=max(1, int(round(0.01 / model.opt.timestep))), tracker=tracker, alpha=1.0)
            controller.tracker.setup(world.spec, data)
            mujoco.set_mjcb_control(lambda m, d: controller.set_control(m, d, duration=self.cfg.duration))
            mujoco.mj_resetData(model, data)

            if mode == "launcher":
                viewer.launch(model=model, data=data)
            else:
                self.fast_physics(model, data, self.cfg.duration)

            tracker.update(data)
            positions = self.trajectory(tracker)
            delay_fraction = min(1.0, self.cfg.duration) / max(self.cfg.duration, 1e-9)
            start_idx = min(len(positions) - 1, max(0, int(len(positions) * delay_fraction)))
            movement_positions = positions[start_idx:]
            start = movement_positions[0]
            end = movement_positions[-1]
            task_positions = positions
            fitness = float(self.task_fitness(task_positions, world))
            planar_steps = np.diff(movement_positions[:, :2], axis=0)
            path_length = float(np.linalg.norm(planar_steps, axis=1).sum())
            straight_displacement = float(np.linalg.norm(end[:2] - start[:2]))
            path_efficiency = straight_displacement / path_length if path_length > 0.0 else 0.0
            min_z = float(np.min(movement_positions[:, 2]))
            fell = min_z < float(start[2]) - 0.08
            controller_effort = float("nan")
            if cpg.angle_history:
                angles = np.asarray(cpg.angle_history, dtype=float)
                if len(angles) > 1:
                    controller_effort = float(np.mean(np.abs(np.diff(angles, axis=0))))

            body = self.morphology_metrics(graph)
            flat_distance = distance_to_target(positions[-1], self.TARGET_POSITION) if self.cfg.environment == "flat" else float("nan")
            return SimulationMetrics(fitness=fitness, valid=True, forward_displacement=float(end[0] - start[0]), lateral_displacement=float(abs(end[1] - start[1])), final_distance_to_target=float(flat_distance), path_length=path_length, path_efficiency=path_efficiency, mean_speed=path_length / max(self.cfg.duration - 1.0, 1e-9), min_z=min_z, z_range=float(np.ptp(movement_positions[:, 2])), fell=fell, controller_effort=controller_effort, **body)
        except (ValueError, RuntimeError, mujoco.FatalError):
            return SimulationMetrics()
        finally:
            mujoco.set_mjcb_control(None)

    @staticmethod
    def fitness(
        ind: Individual,
    ) -> float:
        value = ind.fitness_

        return (
            float("inf")
            if value is None
            else float(value)
        )

    def log_evaluation(
        self,
        ind: Individual,
        metrics: SimulationMetrics,
    ) -> None:
        row = {
            "generation": (
                self.evaluation_round
            ),
            "evaluation": (
                self.evaluation_counter
            ),
            "environment": self.cfg.environment,
            "encoding": self.cfg.encoding,
            "condition": self.cfg.condition,
            "seed": self.cfg.seed,
            **asdict(metrics),
        }

        if self.global_length:
            row[
                "global_length_gene"
            ] = ind.genotype.get(
                "length_gene",
                float("nan"),
            )

            row[
                "global_length_mm"
            ] = (
                scale_length_gene(
                    float(
                        ind.genotype[
                            "length_gene"
                        ]
                    )
                )
                * 1000.0
            )

        append_csv(
            self.evaluations_csv,
            row,
        )

        self.evaluation_counter += 1

    def evaluate(self, population: Population) -> Population:
        candidates = [ind for ind in population if ind.alive and ind.tags.get("valid", True) and ind.requires_eval]
        description = f"{self.cfg.encoding.upper()} | {self.cfg.condition} | generation {self.evaluation_round}"

        if self.executor is None:
            for ind in track(candidates, description=description):
                metrics = self.evaluate_one(ind)
                ind.fitness = metrics.fitness
                ind.tags["metrics"] = asdict(metrics)
                ind.requires_eval = False
                self.log_evaluation(ind, metrics)
        else:
            futures = {self.executor.submit(_evaluate_individual_worker, self.cfg, copy.deepcopy(ind.genotype)): ind for ind in candidates}
            for future in track(as_completed(futures), total=len(futures), description=f"{description} | {self.cfg.eval_workers} workers"):
                ind = futures[future]
                try:
                    metrics = future.result()
                except Exception as error:
                    console.log(f"[red]Worker evaluation failed for individual {ind.id}: {type(error).__name__}: {error}[/red]")
                    metrics = SimulationMetrics()
                ind.fitness = metrics.fitness
                ind.tags["metrics"] = asdict(metrics)
                ind.requires_eval = False
                self.log_evaluation(ind, metrics)

        self.evaluation_round += 1
        return population

    def parent_selection(
        self,
        population: Population,
    ) -> Population:
        population = population.sort(
            sort="min",
            attribute="fitness_",
        )

        alive = [
            ind
            for ind in population
            if ind.alive
        ]

        cutoff = max(
            1,
            len(alive) // 2,
        )

        selected_ids = {
            id(ind)
            for ind
            in alive[:cutoff]
        }

        for ind in population:
            ind.tags["ps"] = (
                id(ind)
                in selected_ids
            )

        return population

    def survivor_selection(
        self,
        population: Population,
    ) -> Population:
        population = population.sort(
            sort="min",
            attribute="fitness_",
        )

        alive = [
            ind
            for ind in population
            if ind.alive
        ]

        survivors = alive[
            : self.cfg.population_size
        ]

        survivor_ids = {
            id(ind)
            for ind in survivors
        }

        for ind in alive:
            if (
                id(ind)
                not in survivor_ids
            ):
                ind.alive = False

        values = np.asarray(
            [
                self.fitness(ind)
                for ind in survivors
            ],
            dtype=float,
        )

        finite = np.isfinite(values)
        finite_values = values[finite]

        metric_rows = [
            ind.tags.get(
                "metrics",
                {},
            )
            for ind in survivors
            if np.isfinite(
                self.fitness(ind)
            )
        ]

        row = {
            "generation": (
                self.evaluation_round - 1
            ),
            "environment": self.cfg.environment,
            "encoding": self.cfg.encoding,
            "condition": self.cfg.condition,
            "seed": self.cfg.seed,
            "best_fitness": (
                float(
                    np.min(
                        finite_values
                    )
                )
                if finite_values.size
                else float("inf")
            ),
            "mean_fitness": (
                float(
                    np.mean(
                        finite_values
                    )
                )
                if finite_values.size
                else float("nan")
            ),
            "median_fitness": (
                float(
                    np.median(
                        finite_values
                    )
                )
                if finite_values.size
                else float("nan")
            ),
            "valid_rate": float(
                np.mean(finite)
            ),
            "fall_rate": (
                float(
                    np.mean(
                        [
                            bool(
                                metrics.get(
                                    "fell",
                                    False,
                                )
                            )
                            for metrics
                            in metric_rows
                        ]
                    )
                )
                if metric_rows
                else float("nan")
            ),
            "mean_modules": (
                self.mean_metric(
                    metric_rows,
                    "modules",
                )
            ),
            "mean_bricks": (
                self.mean_metric(
                    metric_rows,
                    "bricks",
                )
            ),
            "mean_hinges": (
                self.mean_metric(
                    metric_rows,
                    "hinges",
                )
            ),
            "mean_brick_length_mm": (
                self.mean_metric(
                    metric_rows,
                    "mean_brick_length_mm",
                )
            ),
            "mean_path_efficiency": (
                self.mean_metric(
                    metric_rows,
                    "path_efficiency",
                )
            ),
            "mean_forward_displacement": (
                self.mean_metric(
                    metric_rows,
                    "forward_displacement",
                )
            ),
            "mean_controller_effort": (
                self.mean_metric(
                    metric_rows,
                    "controller_effort",
                )
            ),
        }

        append_csv(
            self.generations_csv,
            row,
        )

        if finite_values.size:
            console.log(
                f"[green]"
                f"{self.cfg.encoding.upper()} | "
                f"{self.cfg.condition} | "
                f"best="
                f"{row['best_fitness']:.4f} | "
                f"mean="
                f"{row['mean_fitness']:.4f} | "
                f"valid="
                f"{row['valid_rate']:.1%}"
                f"[/green]"
            )

        else:
            console.log(
                f"[yellow]"
                f"{self.cfg.encoding.upper()} | "
                f"{self.cfg.condition}: "
                f"no finite survivors"
                f"[/yellow]"
            )

        return population

    @staticmethod
    def mean_metric(
        rows: list[dict[str, Any]],
        key: str,
    ) -> float:
        values = np.asarray(
            [
                row.get(
                    key,
                    float("nan"),
                )
                for row in rows
            ],
            dtype=float,
        )

        values = values[
            np.isfinite(values)
        ]

        return (
            float(np.mean(values))
            if values.size
            else float("nan")
        )

    def evolve(
        self,
    ) -> Individual | None:
        population = Population(
            [
                self.create_individual()
                for _ in range(
                    self.cfg.population_size
                )
            ]
        )

        population = self.evaluate(
            population
        )

        operations = [
            EAOperation(
                self.parent_selection
            ),
            EAOperation(
                self.reproduce
            ),
            EAOperation(
                self.evaluate
            ),
            EAOperation(
                self.survivor_selection
            ),
        ]

        assert self.ea_config is not None
        ea = EA(population, operations=operations, num_steps=self.cfg.generations, is_maximisation=False, db_file_path=self.ea_config.db_file_path, db_handling=self.ea_config.db_handling, quiet=self.ea_config.quiet)

        try:
            ea.run()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None

        return ea.get_solution("best", only_alive=False)

    def save_best(
        self,
        best: Individual,
    ) -> dict[str, Any]:
        metrics = self.evaluate_one(
            best
        )

        payload = {
            "environment": self.cfg.environment,
            "encoding": self.cfg.encoding,
            "condition": self.cfg.condition,
            "seed": self.cfg.seed,
            "fitness": float(
                best.fitness_
            ),
            "metrics": (
                asdict(metrics)
            ),
            "genotype": (
                json_ready(
                    best.genotype
                )
            ),
            "config": (
                json_ready(
                    asdict(
                        self.cfg
                    )
                )
            ),
        }

        with self.best_json.open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                json_ready(payload),
                handle,
                indent=2,
                allow_nan=True,
            )

        return payload

    def visualize(self, best: Individual) -> None:
        graph = self.decode_individual(best)
        console.print(f"Environment: {self.cfg.environment} | Encoding: {self.cfg.encoding} | Condition: {self.cfg.condition} | Fitness: {float(best.fitness_):.4f}")
        if graph is not None:
            for node_id, data in graph.nodes(data=True):
                if data.get("type") == ModuleType.BRICK.name and "length" in data:
                    console.print(f"Brick {node_id}: {float(data['length']) * 1000.0:.1f} mm")
        self.evaluate_one(best, "launcher")

def _evaluate_individual_worker(cfg: Config, genotype: dict[str, Any]) -> SimulationMetrics:
    """Evaluate one individual in an isolated worker process."""
    torch.set_num_threads(1)
    worker_cfg = Config(**{**asdict(cfg), "eval_workers": 1})
    experiment = LengthConditionExperiment(worker_cfg, worker_mode=True)
    ind = Individual()
    ind.genotype = genotype
    ind.tags["valid"] = True
    return experiment.evaluate_one(ind)


for _callback_name in ("parent_selection", "reproduce", "evaluate", "survivor_selection",):
    _callback = getattr(
        LengthConditionExperiment,
        _callback_name,
    )

    _callback.__annotations__[
        "population"
    ] = Population

    _callback.__annotations__[
        "return"
    ] = Population


def empty_run_result(
    cfg: Config,
) -> dict[str, Any]:
    result = {
        "environment": cfg.environment,
        "encoding": cfg.encoding,
        "condition": cfg.condition,
        "seed": cfg.seed,
        "fitness": float("inf"),
        "status": "failed",
        "error": "",
    }

    for field_name in (
        SimulationMetrics
        .__dataclass_fields__
    ):
        if field_name != "fitness":
            result[
                f"best_{field_name}"
            ] = float("nan")

    return result


def run_one(
    cfg: Config,
) -> dict[str, Any]:
    console.rule(
        f"[bold cyan]"
        f"{cfg.environment.upper()} | "
        f"{cfg.encoding.upper()} | "
        f"{cfg.condition} | "
        f"seed {cfg.seed}"
    )

    experiment = (
        LengthConditionExperiment(
            cfg
        )
    )

    best = experiment.evolve()

    result = empty_run_result(
        cfg
    )

    if (
        best is not None
        and best.fitness is not None
    ):
        payload = experiment.save_best(
            best
        )

        result["fitness"] = float(
            best.fitness_
        )

        result["status"] = (
            "complete"
        )

        for key, value in payload[
            "metrics"
        ].items():
            if key != "fitness":
                result[
                    f"best_{key}"
                ] = value

        if cfg.visualize:
            experiment.visualize(
                best
            )

    append_csv(
        cfg.output_root
        / "run_summary.csv",
        result,
    )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the NDE/Tree/CPPN x "
            "brick-length-condition "
            "body+brain locomotion "
            "experiment matrix."
        )
    )

    parser.add_argument(
        "--encoding",
        choices=(
            *ENCODINGS,
            "all",
        ),
        default="all",
    )

    parser.add_argument("--environment", choices=(*ENVIRONMENTS, "all"), default="flat")

    parser.add_argument(
        "--condition",
        choices=(
            *CONDITIONS,
            "all",
        ),
        default="all",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help=(
            "Number of consecutive "
            "seeds beginning at --seed."
        ),
    )

    parser.add_argument(
        "--pop",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--generations",
        "--budget",
        dest="generations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--dur",
        "--duration",
        dest="duration",
        type=float,
        default=15.0,
    )

    parser.add_argument(
        "--modules",
        type=int,
        default=10,
    )

    parser.add_argument("--eval-workers", type=int, default=max(1, os.cpu_count() or 1), help="Worker processes used to evaluate individuals in parallel. Use 1 for serial evaluation.")

    parser.add_argument(
        "--length-mutation-rate",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--length-sigma",
        type=float,
        default=0.02,
        help=(
            "Length mutation sigma. "
            "For Tree this is metres; "
            "for NDE/global genes it is "
            "normalized [0,1] units."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path("__data__")
            / "body_brain_length_environment_matrix"
        ),
    )

    parser.add_argument(
        "--visualize",
        action=(
            argparse
            .BooleanOptionalAction
        ),
        default=False,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Use pop=8, generations=2, "
            "duration=5 for a quick check."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Rerun configurations whose "
            "best.json already exists."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Print the configuration "
            "matrix without running it."
        ),
    )

    return parser.parse_args()


def build_configs(
    args: argparse.Namespace,
) -> list[Config]:
    encodings = (
        ENCODINGS
        if args.encoding == "all"
        else (args.encoding,)
    )

    environments = ENVIRONMENTS if args.environment == "all" else (args.environment,)
    conditions = CONDITIONS if args.condition == "all" else (args.condition,)

    population_size = (
        8
        if args.smoke
        else args.pop
    )

    generations = (
        2
        if args.smoke
        else args.generations
    )

    duration = (
        5.0
        if args.smoke
        else args.duration
    )

    return [
        Config(
            encoding=encoding,
            environment=environment,
            condition=condition,
            population_size=(
                population_size
            ),
            generations=generations,
            duration=duration,
            num_modules=args.modules,
            seed=seed,
            length_mutation_rate=(
                args.length_mutation_rate
            ),
            length_sigma=(
                args.length_sigma
            ),
            output_root=(
                args.output
            ),
            visualize=(
                args.visualize
            ),
            eval_workers=max(1, min(args.eval_workers, population_size)),
        )
        for seed
        in range(
            args.seed,
            args.seed + args.seeds,
        )
        for environment in environments
        for encoding in encodings
        for condition in conditions
    ]


def main() -> None:
    args = parse_args()
    configs = build_configs(args)

    console.rule(
        "[bold]Experiment matrix"
    )

    console.print(
        f"{len(configs)} run(s): "
        f"{len({cfg.environment for cfg in configs})} environment(s) x "
        f"{len({cfg.encoding for cfg in configs})} encoding(s) x "
        f"{len({cfg.condition for cfg in configs})} "
        f"condition(s) x "
        f"{len({cfg.seed for cfg in configs})} "
        f"seed(s) | "
        f"up to {max(cfg.eval_workers for cfg in configs)} evaluation worker(s)"
    )

    for index, cfg in enumerate(
        configs,
        start=1,
    ):
        console.print(
            f"{index:>3}/"
            f"{len(configs)}  "
            f"{cfg.environment:<12}  "
            f"{cfg.encoding:<4}  "
            f"{cfg.condition:<25}  "
            f"seed={cfg.seed}"
        )

    if args.dry_run:
        return

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (
        args.output
        / "matrix_manifest.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            [
                json_ready(
                    asdict(cfg)
                )
                for cfg in configs
            ],
            handle,
            indent=2,
        )

    results: list[
        dict[str, Any]
    ] = []

    for index, cfg in enumerate(
        configs,
        start=1,
    ):
        best_path = (
            cfg.output_root
            / cfg.environment
            / cfg.encoding
            / cfg.condition
            / f"seed_{cfg.seed}"
            / "best.json"
        )

        if (
            best_path.exists()
            and not args.force
        ):
            console.log(
                f"[cyan]"
                f"Skipping completed run "
                f"{index}/{len(configs)}: "
                f"{cfg.environment}/"
                f"{cfg.encoding}/"
                f"{cfg.condition}/"
                f"seed_{cfg.seed}"
                f"[/cyan]"
            )

            continue

        try:
            results.append(
                run_one(cfg)
            )

        except KeyboardInterrupt:
            console.log(
                "[yellow]"
                "Interrupted by user."
                "[/yellow]"
            )
            raise

        except Exception as error:
            console.log(
                f"[red]"
                f"Run failed: "
                f"{cfg.environment}/"
                f"{cfg.encoding}/"
                f"{cfg.condition}/"
                f"seed_{cfg.seed}: "
                f"{type(error).__name__}: "
                f"{error}"
                f"[/red]"
            )

            failure = (
                empty_run_result(cfg)
            )

            failure["status"] = (
                "error"
            )

            failure["error"] = (
                f"{type(error).__name__}: "
                f"{error}"
            )

            append_csv(
                cfg.output_root
                / "run_summary.csv",
                failure,
            )

            results.append(
                failure
            )

    console.rule(
        "[bold]Finished"
    )

    if results:
        completed = sum(
            result.get("status")
            == "complete"
            for result in results
        )

        console.print(
            f"Completed "
            f"{completed}/"
            f"{len(results)} "
            f"attempted run(s)."
        )

    console.print(
        f"Results: "
        f"{args.output.resolve()}"
    )


if __name__ == "__main__":
    main()