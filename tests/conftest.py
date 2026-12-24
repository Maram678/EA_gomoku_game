"""Shared helpers: an independent five-in-a-row scanner and a full board with no winner."""

import numpy as np
import pytest

from gomoku_ea.board import BLACK, BOARD_SIZE, WHITE

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def scan_for_five(board: np.ndarray, piece: int) -> bool:
    """Brute-force check of every window of five cells, written separately from board.py."""
    size = board.shape[0]
    for row in range(size):
        for col in range(size):
            for d_row, d_col in DIRECTIONS:
                end_row, end_col = row + 4 * d_row, col + 4 * d_col
                if not (0 <= end_row < size and 0 <= end_col < size):
                    continue
                if all(board[row + k * d_row, col + k * d_col] == piece for k in range(5)):
                    return True
    return False


def make_drawn_board() -> np.ndarray:
    """A full 15x15 board with 113 black and 112 white stones and no run longer than two."""
    rows, cols = np.indices((BOARD_SIZE, BOARD_SIZE))
    return np.where((cols + 2 * rows) % 4 < 2, BLACK, WHITE).astype(np.int8)


@pytest.fixture
def five_scanner():
    return scan_for_five


@pytest.fixture
def drawn_board():
    return make_drawn_board()
