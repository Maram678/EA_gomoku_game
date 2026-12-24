"""Run the co-evolution and save the best black and white networks.

Example:
    python -m gomoku_ea.train --generations 30 --population-size 20 --seed 42
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np

from gomoku_ea.evolution import CoEvolution, EvolutionSettings, save_genomes
from gomoku_ea.network import HIDDEN_SIZE, Network


def run_evolution(
    settings: EvolutionSettings,
    generations: int,
    seed: int,
    log: Callable[[str], None] = print,
) -> tuple[Network, Network]:
    """Evaluate `generations` generations and return the best (black, white) of the last one.

    Generation 1 is the random initial population. Fitness is relative to the current
    opponent population, so wins are not comparable across generations and the networks
    returned are simply the top scorers of the final generation.
    """
    if generations < 1:
        raise ValueError("generations must be at least 1")
    # The single source of randomness: initial weights, pairings, selection and mutation.
    rng = np.random.default_rng(seed)
    evolution = CoEvolution(settings, rng)
    for generation in range(1, generations + 1):
        stats = evolution.evaluate()
        log(
            f"generation {generation:>3}/{generations}  games {stats.games}  "
            f"black wins {stats.black_wins}  white wins {stats.white_wins}  "
            f"draws {stats.draws}  mean moves {stats.mean_moves:.1f}  "
            f"best black {int(evolution.black_wins.max())}  "
            f"best white {int(evolution.white_wins.max())}"
        )
        if generation < generations:
            evolution.evolve()
    return evolution.best()


def build_parser() -> argparse.ArgumentParser:
    """Command-line options.

    Population size, hidden size, mutation rate and mutation scale default to the values
    in the original script. The original never ran generations, so that default is new.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--population-size", type=int, default=20, help="networks per colour")
    parser.add_argument(
        "--opponents",
        type=int,
        default=None,
        help="games per network per generation (default: every black against every white)",
    )
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--mutation-rate", type=float, default=0.01)
    parser.add_argument("--mutation-scale", type=float, default=0.1)
    parser.add_argument(
        "--share-radius",
        type=float,
        default=1.0,
        help="fitness-sharing radius as a multiple of the mean pairwise distance (0 disables it)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/best_genomes.npz"))
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point of `python -m gomoku_ea.train`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = EvolutionSettings(
            population_size=args.population_size,
            hidden_size=args.hidden_size,
            opponents=args.opponents,
            mutation_rate=args.mutation_rate,
            mutation_scale=args.mutation_scale,
            share_radius=args.share_radius,
        )
        if args.generations < 1:
            raise ValueError("generations must be at least 1")
    except ValueError as error:
        parser.error(str(error))
    black, white = run_evolution(settings, args.generations, args.seed)
    path = save_genomes(args.output, black, white)
    print(f"saved the best black and white networks of the final generation to {path}")


if __name__ == "__main__":
    main()
