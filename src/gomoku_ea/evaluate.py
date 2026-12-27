"""Play the evolved networks against a random-move baseline and print the win rate.

Example:
    python -m gomoku_ea.evaluate --genomes outputs/best_genomes.npz --games 200
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from gomoku_ea.board import BLACK, EMPTY, WHITE
from gomoku_ea.evolution import load_genomes
from gomoku_ea.game import Player, RandomPlayer, play_game
from gomoku_ea.network import Network


@dataclass(frozen=True)
class Score:
    """Wins, draws and losses of one side over a set of games."""

    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def games(self) -> int:
        """Number of games played."""
        return self.wins + self.draws + self.losses

    @property
    def win_rate(self) -> float:
        """Share of games won; a draw counts as not won."""
        return self.wins / self.games if self.games else 0.0

    def __add__(self, other: Score) -> Score:
        return Score(self.wins + other.wins, self.draws + other.draws, self.losses + other.losses)


def score_against_random(
    make_player: Callable[[], Player], piece: int, games: int, rng: np.random.Generator
) -> Score:
    """Play `games` games as `piece` against a random mover and count the outcomes.

    `make_player` is called once per game, so a reference such as "an untrained network"
    can be averaged over fresh networks instead of depending on a single one.
    """
    baseline = RandomPlayer(rng)
    wins = draws = losses = 0
    for _ in range(games):
        player = make_player()
        result = play_game(player, baseline) if piece == BLACK else play_game(baseline, player)
        if result.winner == piece:
            wins += 1
        elif result.winner == EMPTY:
            draws += 1
        else:
            losses += 1
    return Score(wins, draws, losses)


def evaluate(
    black: Network, white: Network, games: int, rng: np.random.Generator
) -> dict[str, tuple[Score, Score]]:
    """Score the evolved pair and two references, each as (black score, white score).

    Half of the games are played as black with the black network and half as white with
    the white network. The references show what the same schedule gives for an untrained
    network of the same shape and for a random mover; black moves first, so a win rate
    is only meaningful next to them.
    """
    black_games = (games + 1) // 2
    white_games = games // 2

    def run(make_black: Callable[[], Player], make_white: Callable[[], Player]):
        return (
            score_against_random(make_black, BLACK, black_games, rng),
            score_against_random(make_white, WHITE, white_games, rng),
        )

    def untrained() -> Network:
        return Network.random(rng, black.hidden_size, black.n_cells)

    def random_mover() -> RandomPlayer:
        return RandomPlayer(rng)

    return {
        "evolved networks": run(lambda: black, lambda: white),
        "untrained networks": run(untrained, untrained),
        "random mover": run(random_mover, random_mover),
    }


def format_report(results: dict[str, tuple[Score, Score]]) -> str:
    """Render the scores as a plain-text table."""
    lines = [
        "Opponent in every game: random mover",
        f"{'player':<20} {'as black W/D/L':>16} {'as white W/D/L':>16} {'win rate':>9}",
    ]
    for name, (as_black, as_white) in results.items():
        total = as_black + as_white
        lines.append(
            f"{name:<20} "
            f"{f'{as_black.wins}/{as_black.draws}/{as_black.losses}':>16} "
            f"{f'{as_white.wins}/{as_white.draws}/{as_white.losses}':>16} "
            f"{total.win_rate:>9.3f}"
        )
    return "\n".join(lines)


def results_to_dict(results: dict[str, tuple[Score, Score]]) -> dict[str, dict]:
    """The scores as plain numbers, for a JSON file."""
    out = {}
    for name, (as_black, as_white) in results.items():
        total = as_black + as_white
        out[name] = {
            "as_black": {**asdict(as_black), "win_rate": as_black.win_rate},
            "as_white": {**asdict(as_white), "win_rate": as_white.win_rate},
            "win_rate": total.win_rate,
        }
    return out


def main(argv: list[str] | None = None) -> None:
    """Entry point of `python -m gomoku_ea.evaluate`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--genomes", type=Path, default=Path("outputs/best_genomes.npz"))
    parser.add_argument("--games", type=int, default=200, help="total games, half per colour")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--json", type=Path, default=None, help="also write the scores to this JSON file"
    )
    args = parser.parse_args(argv)
    if args.games < 2:
        parser.error("--games must be at least 2 (one game per colour)")
    try:
        black, white = load_genomes(args.genomes)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    results = evaluate(black, white, args.games, np.random.default_rng(args.seed))
    print(format_report(results))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results_to_dict(results), indent=1))


if __name__ == "__main__":
    main()
