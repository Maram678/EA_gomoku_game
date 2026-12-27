"""Co-evolution of a black and a white population of move-scoring networks.

Each generation every black network plays games against white networks, a network's
fitness is the number of games it won, the fitness is shared among similar networks to
keep the population diverse, and the next generation is bred with roulette-wheel
selection, one-point crossover and sparse additive mutation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gomoku_ea.board import BLACK, WHITE
from gomoku_ea.game import play_game
from gomoku_ea.network import HIDDEN_SIZE, N_CELLS, Network


@dataclass(frozen=True)
class EvolutionSettings:
    """Hyperparameters of the genetic algorithm.

    `opponents` is the number of games each network plays per generation; None means
    every black network meets every white network. `share_radius` is the fitness-sharing
    radius as a multiple of the mean pairwise distance in the population. `elite` is the
    number of networks per colour with the most wins that are copied unchanged into the
    next generation; the default 0 replaces the whole population, as in the original.
    """

    population_size: int = 20
    hidden_size: int = HIDDEN_SIZE
    opponents: int | None = None
    mutation_rate: float = 0.01
    mutation_scale: float = 0.1
    share_radius: float = 1.0
    elite: int = 0

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.opponents is not None and not 1 <= self.opponents <= self.population_size:
            raise ValueError("opponents must be between 1 and population_size")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if self.share_radius < 0:
            raise ValueError("share_radius must not be negative")
        if not 0 <= self.elite < self.population_size:
            raise ValueError("elite must be at least 0 and smaller than population_size")


@dataclass(frozen=True)
class GenerationStats:
    """Summary of the games played to evaluate one generation."""

    games: int
    black_wins: int
    white_wins: int
    draws: int
    mean_moves: float


def genome_distance(a: Network, b: Network) -> float:
    """Distance between two networks: the sum of the norms of their weight differences."""
    return float(
        np.linalg.norm(a.input_hidden - b.input_hidden)
        + np.linalg.norm(a.hidden_output - b.hidden_output)
    )


def adjusted_fitness(
    wins: np.ndarray, population: list[Network], share_radius: float = 1.0
) -> np.ndarray:
    """Divide each network's wins by its niche count (fitness sharing).

    The niche count of a network is the sum of sh(d) = max(0, 1 - d / radius) over the
    whole population, itself included, so it is at least 1 and the result is always
    finite. A network surrounded by near copies shares its wins with them; an isolated
    network keeps them.
    """
    n = len(population)
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            distances[i, j] = distances[j, i] = genome_distance(population[i], population[j])

    mean_distance = distances[np.triu_indices(n, k=1)].mean() if n > 1 else 0.0
    radius = share_radius * mean_distance
    if radius > 0:
        sharing = np.clip(1.0 - distances / radius, 0.0, 1.0)
    else:
        # No radius to scale by (identical population, or sharing switched off):
        # only exact copies count as the same niche.
        sharing = (distances == 0).astype(np.float64)
    return np.asarray(wins, dtype=np.float64) / sharing.sum(axis=1)


def selection_probabilities(fitness: np.ndarray) -> np.ndarray:
    """Roulette-wheel probabilities; uniform when nobody has positive fitness."""
    fitness = np.clip(np.asarray(fitness, dtype=np.float64), 0.0, None)
    total = fitness.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full(fitness.size, 1.0 / fitness.size)
    return fitness / total


def crossover(parent1: Network, parent2: Network, rng: np.random.Generator) -> Network:
    """One-point crossover on the flat genome: the head of parent1, the tail of parent2."""
    genome1, genome2 = parent1.genome(), parent2.genome()
    if genome1.shape != genome2.shape:
        raise ValueError("parents must have the same architecture")
    # The point is in [1, size - 1], so each parent contributes at least one weight.
    point = int(rng.integers(1, genome1.size))
    child = np.concatenate((genome1[:point], genome2[point:]))
    return Network.from_genome(child, parent1.hidden_size, parent1.n_cells)


def mutate(
    network: Network, rng: np.random.Generator, rate: float = 0.01, scale: float = 0.1
) -> Network:
    """Return a copy where each weight is shifted by U(-scale, scale) with probability `rate`."""
    genome = network.genome()
    mask = rng.random(genome.size) < rate
    genome[mask] += rng.uniform(-scale, scale, size=int(mask.sum()))
    return Network.from_genome(genome, network.hidden_size, network.n_cells)


class CoEvolution:
    """Two populations, one per colour, that are evaluated against each other."""

    def __init__(self, settings: EvolutionSettings, rng: np.random.Generator) -> None:
        self.settings = settings
        self.rng = rng
        size = settings.population_size
        self.black_population = [Network.random(rng, settings.hidden_size) for _ in range(size)]
        self.white_population = [Network.random(rng, settings.hidden_size) for _ in range(size)]
        self.black_wins = np.zeros(size)
        self.white_wins = np.zeros(size)
        self._evaluated = False

    def evaluate(self) -> GenerationStats:
        """Play this generation's games and credit each win to the network that earned it.

        Black network i meets `opponents` distinct white networks taken from a shuffled
        ring, which gives every network of either colour the same number of games.
        The networks are deterministic, so one game per pairing is enough.
        """
        size = self.settings.population_size
        rounds = self.settings.opponents or size
        ring = self.rng.permutation(size)
        self.black_wins = np.zeros(size)
        self.white_wins = np.zeros(size)
        draws = 0
        total_moves = 0
        for i in range(size):
            for shift in range(rounds):
                j = int(ring[(i + shift) % size])
                result = play_game(self.black_population[i], self.white_population[j])
                total_moves += result.moves
                if result.winner == BLACK:
                    self.black_wins[i] += 1
                elif result.winner == WHITE:
                    self.white_wins[j] += 1
                else:
                    draws += 1
        self._evaluated = True
        games = size * rounds
        return GenerationStats(
            games=games,
            black_wins=int(self.black_wins.sum()),
            white_wins=int(self.white_wins.sum()),
            draws=draws,
            mean_moves=total_moves / games,
        )

    def evolve(self) -> None:
        """Replace both populations with children bred from the evaluated generation."""
        self._require_evaluation("evolve")
        self.black_population = self._breed(self.black_population, self.black_wins)
        self.white_population = self._breed(self.white_population, self.white_wins)
        self.black_wins = np.zeros(self.settings.population_size)
        self.white_wins = np.zeros(self.settings.population_size)
        self._evaluated = False

    def best(self) -> tuple[Network, Network]:
        """Return the black and the white network with the most wins this generation."""
        self._require_evaluation("best")
        return (
            self.black_population[int(np.argmax(self.black_wins))],
            self.white_population[int(np.argmax(self.white_wins))],
        )

    def _breed(self, population: list[Network], wins: np.ndarray) -> list[Network]:
        fitness = adjusted_fitness(wins, population, self.settings.share_radius)
        probabilities = selection_probabilities(fitness)
        # Elitism (off by default): the top scorers by raw wins survive unchanged.
        order = np.argsort(-np.asarray(wins), kind="stable")
        children = [population[int(i)] for i in order[: self.settings.elite]]
        for _ in range(len(population) - self.settings.elite):
            first, second = self.rng.choice(len(population), size=2, p=probabilities)
            child = crossover(population[first], population[second], self.rng)
            child = mutate(
                child, self.rng, self.settings.mutation_rate, self.settings.mutation_scale
            )
            children.append(child)
        return children

    def _require_evaluation(self, action: str) -> None:
        if not self._evaluated:
            raise RuntimeError(f"call evaluate() before {action}(): the populations have no wins")


_GENOME_KEYS = (
    "black_input_hidden",
    "black_hidden_output",
    "white_input_hidden",
    "white_hidden_output",
)


def save_genomes(path: str | Path, black: Network, white: Network) -> Path:
    """Write the weights of one black and one white network to a NumPy .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Writing through a file handle keeps the exact name; np.savez would append ".npz".
    with path.open("wb") as handle:
        np.savez(
            handle,
            black_input_hidden=black.input_hidden,
            black_hidden_output=black.hidden_output,
            white_input_hidden=white.input_hidden,
            white_hidden_output=white.hidden_output,
        )
    return path


def load_genomes(path: str | Path) -> tuple[Network, Network]:
    """Read the (black, white) networks written by `save_genomes`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"genome file not found: {path}. Create one with "
            f"`python -m gomoku_ea.train --output {path}`."
        )
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in _GENOME_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{path} is not a genome file: missing arrays {missing}")
        arrays = [data[key] for key in _GENOME_KEYS]
    networks = (Network(arrays[0], arrays[1]), Network(arrays[2], arrays[3]))
    for colour, network in zip(("black", "white"), networks, strict=True):
        if network.n_cells != N_CELLS:
            raise ValueError(
                f"{path}: the {colour} network has {network.n_cells} inputs, "
                f"expected {N_CELLS} for a 15x15 board"
            )
    return networks
