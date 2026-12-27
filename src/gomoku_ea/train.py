"""Run the co-evolution and save the best black and white networks.

Example:
    python -m gomoku_ea.train --generations 30 --population-size 20 --seed 42
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from gomoku_ea.board import BLACK, WHITE
from gomoku_ea.evaluate import score_against_random
from gomoku_ea.evolution import CoEvolution, EvolutionSettings, GenerationStats, save_genomes
from gomoku_ea.network import HIDDEN_SIZE, Network


def run_evolution(
    settings: EvolutionSettings,
    generations: int,
    seed: int,
    log: Callable[[str], None] = print,
    history: list[dict] | None = None,
    probe_every: int = 0,
    probe_games: int = 100,
) -> tuple[Network, Network]:
    """Evaluate `generations` generations and return the best (black, white) of the last one.

    Generation 1 is the random initial population. Fitness is relative to the current
    opponent population, so wins are not comparable across generations and the networks
    returned are simply the top scorers of the final generation.

    When `history` is a list, one dict per generation is appended to it with the game
    counts and the best and mean wins of each colour. When `probe_every` is positive, the
    best black and best white network of generation 1, of every `probe_every`-th
    generation and of the last one also play `probe_games` games against a random mover,
    half per colour. The probe games draw from their own generator, so they never change
    the course of the evolution.
    """
    if generations < 1:
        raise ValueError("generations must be at least 1")
    # The single source of randomness: initial weights, pairings, selection and mutation.
    rng = np.random.default_rng(seed)
    probe_rng = np.random.default_rng([seed, 1])
    evolution = CoEvolution(settings, rng)
    for generation in range(1, generations + 1):
        stats = evolution.evaluate()
        if history is not None:
            probe = probe_every > 0 and (
                generation % probe_every == 0 or generation in (1, generations)
            )
            history.append(
                _history_entry(evolution, generation, stats, probe_games if probe else 0, probe_rng)
            )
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


def _history_entry(
    evolution: CoEvolution,
    generation: int,
    stats: GenerationStats,
    probe_games: int,
    rng: np.random.Generator,
) -> dict:
    """Statistics of one evaluated generation, with a probe against a random mover if asked."""
    entry = {
        "generation": generation,
        **asdict(stats),
        "best_black_wins": int(evolution.black_wins.max()),
        "mean_black_wins": float(evolution.black_wins.mean()),
        "best_white_wins": int(evolution.white_wins.max()),
        "mean_white_wins": float(evolution.white_wins.mean()),
    }
    if probe_games:
        black, white = evolution.best()
        as_black = score_against_random(lambda: black, BLACK, (probe_games + 1) // 2, rng)
        as_white = score_against_random(lambda: white, WHITE, probe_games // 2, rng)
        entry["probe_black"] = asdict(as_black)
        entry["probe_white"] = asdict(as_white)
    return entry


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
    parser.add_argument(
        "--elite",
        type=int,
        default=0,
        help="networks per colour copied unchanged into the next generation (default 0: none)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/best_genomes.npz"))
    parser.add_argument(
        "--history",
        type=Path,
        default=None,
        help="write per-generation statistics to this JSON file (default: not written)",
    )
    parser.add_argument(
        "--probe-every",
        type=int,
        default=0,
        help="with --history: every N generations, and in the first and last, play the best "
        "networks against a random mover (default 0: never)",
    )
    parser.add_argument(
        "--probe-games", type=int, default=100, help="games per probe, half per colour"
    )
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
            elite=args.elite,
        )
        if args.generations < 1:
            raise ValueError("generations must be at least 1")
        if args.probe_every < 0 or args.probe_games < 2:
            raise ValueError("--probe-every must not be negative and --probe-games must be >= 2")
    except ValueError as error:
        parser.error(str(error))
    history: list[dict] | None = [] if args.history is not None else None
    black, white = run_evolution(
        settings,
        args.generations,
        args.seed,
        history=history,
        probe_every=args.probe_every,
        probe_games=args.probe_games,
    )
    path = save_genomes(args.output, black, white)
    print(f"saved the best black and white networks of the final generation to {path}")
    if history is not None:
        record = {
            "seed": args.seed,
            "generations": args.generations,
            "settings": asdict(settings),
            "history": history,
        }
        args.history.parent.mkdir(parents=True, exist_ok=True)
        args.history.write_text(json.dumps(record, indent=1))
        print(f"wrote the per-generation history to {args.history}")


if __name__ == "__main__":
    main()
