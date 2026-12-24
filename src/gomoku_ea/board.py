"""Gomoku rules: a 15x15 board, a stone on any empty cell, five or more in a row wins."""

from __future__ import annotations

import numpy as np

EMPTY = 0
BLACK = 1
WHITE = 2
BOARD_SIZE = 15
WIN_LENGTH = 5

# Horizontal, vertical and the two diagonals. Each is followed both ways from a stone.
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def create_board(size: int = BOARD_SIZE) -> np.ndarray:
    """Return an empty size x size board."""
    return np.zeros((size, size), dtype=np.int8)


def opponent(piece: int) -> int:
    """Return the other colour."""
    return WHITE if piece == BLACK else BLACK


def is_legal(board: np.ndarray, row: int, col: int) -> bool:
    """A move is legal when the cell is on the board and empty."""
    rows, cols = board.shape
    return 0 <= row < rows and 0 <= col < cols and board[row, col] == EMPTY


def legal_mask(board: np.ndarray) -> np.ndarray:
    """Return a boolean array that is True where a stone may be placed."""
    return board == EMPTY


def legal_moves(board: np.ndarray) -> list[tuple[int, int]]:
    """Return every empty cell as (row, col), in row-major order."""
    return [(int(row), int(col)) for row, col in np.argwhere(board == EMPTY)]


def place_stone(board: np.ndarray, row: int, col: int, piece: int) -> None:
    """Put a stone on the board, or raise ValueError when the move is not legal."""
    if piece not in (BLACK, WHITE):
        raise ValueError(f"piece must be BLACK ({BLACK}) or WHITE ({WHITE}), got {piece}")
    if not is_legal(board, row, col):
        raise ValueError(f"illegal move: cell ({row}, {col}) is occupied or off the board")
    board[row, col] = piece


def is_winning_move(board: np.ndarray, row: int, col: int) -> bool:
    """Return True when the stone at (row, col) is part of five or more in a row.

    Only lines through this stone are checked: a move can complete a line only if the
    line passes through the cell that was just filled.
    """
    if board[row, col] == EMPTY:
        return False
    for d_row, d_col in _DIRECTIONS:
        length = 1 + _run(board, row, col, d_row, d_col) + _run(board, row, col, -d_row, -d_col)
        if length >= WIN_LENGTH:
            return True
    return False


def is_full(board: np.ndarray) -> bool:
    """Return True when no empty cell is left."""
    return not (board == EMPTY).any()


def _run(board: np.ndarray, row: int, col: int, d_row: int, d_col: int) -> int:
    """Count the stones of the same colour that follow (row, col) in one direction."""
    piece = board[row, col]
    rows, cols = board.shape
    count = 0
    r, c = row + d_row, col + d_col
    while 0 <= r < rows and 0 <= c < cols and board[r, c] == piece:
        count += 1
        r += d_row
        c += d_col
    return count
