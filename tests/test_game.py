import numpy as np
import pytest

from gomoku_ea.board import BLACK, EMPTY, WHITE
from gomoku_ea.game import RandomPlayer, play_game


class ScriptedPlayer:
    """Plays a fixed list of cells in order."""

    def __init__(self, cells):
        self.cells = iter(cells)

    def select_move(self, board, piece):
        return next(self.cells)


def cells_of(board, piece):
    return [(int(row), int(col)) for row, col in np.argwhere(board == piece)]


@pytest.mark.parametrize("seed", range(8))
def test_random_against_random_always_terminates_with_a_consistent_result(seed, five_scanner):
    rng = np.random.default_rng(seed)
    result = play_game(RandomPlayer(rng), RandomPlayer(rng))

    assert result.winner in (BLACK, WHITE, EMPTY)
    assert 9 <= result.moves <= 225
    black_stones = int((result.board == BLACK).sum())
    white_stones = int((result.board == WHITE).sum())
    assert black_stones + white_stones == result.moves
    assert black_stones - white_stones in (0, 1)

    if result.winner == EMPTY:
        assert result.moves == 225
        assert not five_scanner(result.board, BLACK)
        assert not five_scanner(result.board, WHITE)
    else:
        loser = WHITE if result.winner == BLACK else BLACK
        assert five_scanner(result.board, result.winner)
        assert not five_scanner(result.board, loser)
        # The winner made the last move.
        assert (black_stones > white_stones) == (result.winner == BLACK)


def test_a_game_is_reproducible_from_the_seed():
    def run(seed):
        rng = np.random.default_rng(seed)
        return play_game(RandomPlayer(rng), RandomPlayer(rng))

    first, second, other = run(3), run(3), run(4)
    assert first.winner == second.winner
    assert first.moves == second.moves
    assert np.array_equal(first.board, second.board)
    assert not np.array_equal(first.board, other.board)


def test_black_moves_first_and_the_game_stops_at_five():
    black = ScriptedPlayer([(7, col) for col in range(5)])
    white = ScriptedPlayer([(0, col) for col in range(5)])
    result = play_game(black, white)
    assert result.winner == BLACK
    assert result.moves == 9
    assert (result.board == WHITE).sum() == 4


def test_white_can_win():
    black = ScriptedPlayer([(7, 0), (7, 1), (7, 2), (7, 3), (9, 9)])
    white = ScriptedPlayer([(col, col) for col in range(5)])
    result = play_game(black, white)
    assert result.winner == WHITE
    assert result.moves == 10


def test_full_board_without_five_is_a_draw(drawn_board):
    black = ScriptedPlayer(cells_of(drawn_board, BLACK))
    white = ScriptedPlayer(cells_of(drawn_board, WHITE))
    result = play_game(black, white)
    assert result.winner == EMPTY
    assert result.moves == 225
    assert np.array_equal(result.board, drawn_board)


def test_an_illegal_move_raises_instead_of_looping():
    black = ScriptedPlayer([(7, 7), (8, 8)])
    white = ScriptedPlayer([(7, 7)])
    with pytest.raises(ValueError, match="illegal move"):
        play_game(black, white)


def test_random_player_only_returns_empty_cells(drawn_board):
    drawn_board[2, 5] = EMPTY
    drawn_board[11, 0] = EMPTY
    player = RandomPlayer(np.random.default_rng(1))
    chosen = {player.select_move(drawn_board, BLACK) for _ in range(50)}
    assert chosen == {(2, 5), (11, 0)}


def test_random_player_rejects_a_full_board(drawn_board):
    with pytest.raises(ValueError, match="full"):
        RandomPlayer(np.random.default_rng(0)).select_move(drawn_board, BLACK)
