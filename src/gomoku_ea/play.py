"""Tkinter board: play against an evolved network or a random mover, or watch two of them.

Examples:
    python -m gomoku_ea.play --black human --white network
    python -m gomoku_ea.play --black human --white random
    python -m gomoku_ea.play --black network --white network

tkinter is imported only when a window is opened, so this module can be imported, and
its helpers tested, on a machine without a display.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gomoku_ea.board import (
    BLACK,
    BOARD_SIZE,
    WHITE,
    create_board,
    is_full,
    is_legal,
    is_winning_move,
    opponent,
    place_stone,
)
from gomoku_ea.evolution import load_genomes
from gomoku_ea.game import Player, RandomPlayer

PLAYER_KINDS = ("human", "network", "random")
SQUARE = 30
RADIUS = SQUARE // 2 - 2
COLOUR_NAMES = {BLACK: "Black", WHITE: "White"}


def build_player(kind: str, piece: int, genomes: Path, rng: np.random.Generator) -> Player | None:
    """Return the move chooser for one colour, or None when a human plays it."""
    if kind == "human":
        return None
    if kind == "random":
        return RandomPlayer(rng)
    if kind == "network":
        black, white = load_genomes(genomes)
        return black if piece == BLACK else white
    raise ValueError(f"unknown player kind {kind!r}; choose from {PLAYER_KINDS}")


def cell_at(x: float, y: float) -> tuple[int, int] | None:
    """Convert canvas pixel coordinates to (row, col), or None outside the board."""
    row, col = int(y // SQUARE), int(x // SQUARE)
    if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
        return row, col
    return None


class GomokuWindow:
    """The board window. A colour whose player is None is moved by mouse clicks."""

    def __init__(self, root, black: Player | None, white: Player | None, delay_ms: int = 300):
        import tkinter as tk

        self.root = root
        self.players = {BLACK: black, WHITE: white}
        self.delay_ms = delay_ms
        self._pending = None

        root.title("Gomoku")
        side = BOARD_SIZE * SQUARE
        self.canvas = tk.Canvas(
            root, width=side, height=side, background="burlywood", highlightthickness=0
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)
        self.status = tk.Label(root, anchor="w")
        self.status.pack(fill="x", padx=6, pady=4)
        tk.Button(root, text="New game", command=self.new_game).pack(pady=(0, 6))
        self.new_game()

    def new_game(self) -> None:
        """Clear the board and let black start."""
        if self._pending is not None:
            self.root.after_cancel(self._pending)
            self._pending = None
        self.board = create_board()
        self.turn = BLACK
        self.finished = False
        self.last_move = None
        self._set_turn_status()
        self.draw()
        self._schedule_computer_move()

    def on_click(self, event) -> None:
        """Place a stone for the human player on the clicked cell, if that is allowed."""
        if self.finished or self.players[self.turn] is not None:
            return
        cell = cell_at(event.x, event.y)
        if cell is not None and is_legal(self.board, *cell):
            self.play(*cell)

    def play(self, row: int, col: int) -> None:
        """Apply a move for the side to move, then end the game or pass the turn."""
        place_stone(self.board, row, col, self.turn)
        self.last_move = (row, col)
        if is_winning_move(self.board, row, col):
            self.finished = True
            self.status.config(text=f"{COLOUR_NAMES[self.turn]} wins with five in a row.")
        elif is_full(self.board):
            self.finished = True
            self.status.config(text="Draw: the board is full.")
        else:
            self.turn = opponent(self.turn)
            self._set_turn_status()
        self.draw()
        self._schedule_computer_move()

    def draw(self) -> None:
        """Redraw the grid and every stone."""
        self.canvas.delete("all")
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                x, y = col * SQUARE, row * SQUARE
                self.canvas.create_rectangle(x, y, x + SQUARE, y + SQUARE, outline="black")
                piece = self.board[row, col]
                if piece in (BLACK, WHITE):
                    centre_x, centre_y = x + SQUARE // 2, y + SQUARE // 2
                    self.canvas.create_oval(
                        centre_x - RADIUS,
                        centre_y - RADIUS,
                        centre_x + RADIUS,
                        centre_y + RADIUS,
                        fill="black" if piece == BLACK else "white",
                        outline="red" if (row, col) == self.last_move else "black",
                        width=2 if (row, col) == self.last_move else 1,
                    )

    def _set_turn_status(self) -> None:
        mover = "click a cell" if self.players[self.turn] is None else "computer"
        self.status.config(text=f"{COLOUR_NAMES[self.turn]} to move ({mover}).")

    def _schedule_computer_move(self) -> None:
        # A timer instead of a loop keeps the window responsive while two programs play.
        if not self.finished and self.players[self.turn] is not None:
            self._pending = self.root.after(self.delay_ms, self._computer_move)

    def _computer_move(self) -> None:
        self._pending = None
        self.play(*self.players[self.turn].select_move(self.board, self.turn))


def main(argv: list[str] | None = None) -> None:
    """Entry point of `python -m gomoku_ea.play`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--black", choices=PLAYER_KINDS, default="human")
    parser.add_argument("--white", choices=PLAYER_KINDS, default="network")
    parser.add_argument("--genomes", type=Path, default=Path("outputs/best_genomes.npz"))
    parser.add_argument("--delay-ms", type=int, default=300, help="pause before a computer move")
    parser.add_argument("--seed", type=int, default=None, help="seed for the random mover")
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    try:
        black = build_player(args.black, BLACK, args.genomes, rng)
        white = build_player(args.white, WHITE, args.genomes, rng)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    import tkinter as tk

    root = tk.Tk()
    GomokuWindow(root, black, white, delay_ms=args.delay_ms)
    root.mainloop()


if __name__ == "__main__":
    main()
