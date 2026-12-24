"""Play one game between two move choosers, and the random-move baseline player."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from gomoku_ea.board import (
    BLACK,
    EMPTY,
    WHITE,
    create_board,
    is_winning_move,
    legal_moves,
    opponent,
    place_stone,
)


class Player(Protocol):
    """Anything that can choose a move for a colour on a board."""

    def select_move(self, board: np.ndarray, piece: int) -> tuple[int, int]: ...


class RandomPlayer:
    """Chooses uniformly among the empty cells."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def select_move(self, board: np.ndarray, piece: int) -> tuple[int, int]:
        """Return a random empty cell as (row, col)."""
        moves = legal_moves(board)
        if not moves:
            raise ValueError("no legal move: the board is full")
        return moves[int(self.rng.integers(len(moves)))]


@dataclass(frozen=True)
class GameResult:
    """Outcome of one game. `winner` is BLACK, WHITE, or EMPTY for a draw."""

    winner: int
    moves: int
    board: np.ndarray


def play_game(black: Player, white: Player) -> GameResult:
    """Play a full game, black first, until five in a row or a full board.

    A player that returns an illegal move raises ValueError through `place_stone`
    instead of being asked again, so a game can never loop forever.
    """
    board = create_board()
    players = {BLACK: black, WHITE: white}
    piece = BLACK
    for move_number in range(1, board.size + 1):
        row, col = players[piece].select_move(board, piece)
        place_stone(board, row, col, piece)
        if is_winning_move(board, row, col):
            return GameResult(piece, move_number, board)
        piece = opponent(piece)
    return GameResult(EMPTY, board.size, board)
