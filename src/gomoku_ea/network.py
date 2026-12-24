"""The move-scoring network: 225 board inputs, one sigmoid hidden layer, one score per cell."""

from __future__ import annotations

import numpy as np

from gomoku_ea.board import BOARD_SIZE, EMPTY, legal_mask

N_CELLS = BOARD_SIZE * BOARD_SIZE
HIDDEN_SIZE = 100


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function. The input is clipped so that np.exp cannot overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def encode_board(board: np.ndarray, piece: int) -> np.ndarray:
    """Flatten the board from one player's point of view: own stones +1, opponent -1, empty 0."""
    flat = board.ravel()
    encoded = np.zeros(flat.shape, dtype=np.float64)
    encoded[flat == piece] = 1.0
    encoded[(flat != piece) & (flat != EMPTY)] = -1.0
    return encoded


class Network:
    """Two weight matrices and no biases, as in the original project.

    The genetic algorithm treats the two matrices, flattened and joined, as the genome.
    """

    def __init__(self, input_hidden: np.ndarray, hidden_output: np.ndarray) -> None:
        input_hidden = np.asarray(input_hidden, dtype=np.float64)
        hidden_output = np.asarray(hidden_output, dtype=np.float64)
        if input_hidden.ndim != 2 or hidden_output.ndim != 2:
            raise ValueError("both weight arrays must be two-dimensional")
        if hidden_output.shape != input_hidden.shape[::-1]:
            raise ValueError(
                f"weight shapes do not fit together: input-hidden {input_hidden.shape}, "
                f"hidden-output {hidden_output.shape}"
            )
        self.input_hidden = input_hidden
        self.hidden_output = hidden_output

    @classmethod
    def random(
        cls, rng: np.random.Generator, hidden_size: int = HIDDEN_SIZE, n_cells: int = N_CELLS
    ) -> Network:
        """Create a network with standard-normal weights."""
        return cls(
            rng.standard_normal((n_cells, hidden_size)),
            rng.standard_normal((hidden_size, n_cells)),
        )

    @classmethod
    def from_genome(
        cls, genome: np.ndarray, hidden_size: int = HIDDEN_SIZE, n_cells: int = N_CELLS
    ) -> Network:
        """Rebuild a network from a flat genome produced by `genome()`."""
        split = n_cells * hidden_size
        if genome.size != 2 * split:
            raise ValueError(f"genome has {genome.size} values, expected {2 * split}")
        return cls(
            genome[:split].reshape(n_cells, hidden_size).copy(),
            genome[split:].reshape(hidden_size, n_cells).copy(),
        )

    @property
    def n_cells(self) -> int:
        """Number of board cells the network reads and scores."""
        return self.input_hidden.shape[0]

    @property
    def hidden_size(self) -> int:
        """Number of hidden units."""
        return self.input_hidden.shape[1]

    def genome(self) -> np.ndarray:
        """Return all weights as one flat vector (a copy)."""
        return np.concatenate((self.input_hidden.ravel(), self.hidden_output.ravel()))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Return one score in (0, 1) per board cell for an encoded board."""
        hidden = sigmoid(x @ self.input_hidden)
        return sigmoid(hidden @ self.hidden_output)

    def select_move(self, board: np.ndarray, piece: int) -> tuple[int, int]:
        """Return the empty cell with the highest score as (row, col).

        Occupied cells are masked out before the argmax, so the choice is always legal.
        """
        if board.size != self.n_cells:
            raise ValueError(f"network expects {self.n_cells} cells, board has {board.size}")
        legal = legal_mask(board).ravel()
        if not legal.any():
            raise ValueError("no legal move: the board is full")
        scores = np.where(legal, self.forward(encode_board(board, piece)), -np.inf)
        row, col = divmod(int(np.argmax(scores)), board.shape[1])
        return row, col
