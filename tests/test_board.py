import numpy as np
import pytest

from gomoku_ea.board import (
    BLACK,
    BOARD_SIZE,
    EMPTY,
    WHITE,
    create_board,
    is_full,
    is_legal,
    is_winning_move,
    legal_mask,
    legal_moves,
    opponent,
    place_stone,
)

DIRECTIONS = {
    "horizontal": (0, 1),
    "vertical": (1, 0),
    "diagonal": (1, 1),
    "anti-diagonal": (1, -1),
}


def line(start, direction, length=5):
    row, col = start
    d_row, d_col = direction
    return [(row + k * d_row, col + k * d_col) for k in range(length)]


def board_with(cells, piece=BLACK):
    board = create_board()
    for row, col in cells:
        place_stone(board, row, col, piece)
    return board


def stones(board):
    return [(int(row), int(col)) for row, col in np.argwhere(board != EMPTY)]


def test_empty_board_has_225_legal_moves():
    board = create_board()
    assert board.shape == (BOARD_SIZE, BOARD_SIZE) == (15, 15)
    assert (board == EMPTY).all()
    assert len(legal_moves(board)) == 225
    assert legal_mask(board).all()


@pytest.mark.parametrize("cell", [(7, 7), (0, 0), (0, 14), (14, 0), (14, 14), (3, 11)])
def test_a_stone_can_be_placed_on_any_empty_cell(cell):
    # Gomoku, not Connect Four: a stone needs no support from the cells around it.
    board = create_board()
    assert is_legal(board, *cell)
    place_stone(board, *cell, WHITE)
    assert board[cell] == WHITE
    assert (board != EMPTY).sum() == 1


def test_placing_a_stone_removes_only_that_cell_from_the_legal_moves():
    board = create_board()
    place_stone(board, 4, 9, BLACK)
    assert not is_legal(board, 4, 9)
    assert not legal_mask(board)[4, 9]
    assert legal_mask(board).sum() == 224
    assert (4, 9) not in legal_moves(board)
    assert len(legal_moves(board)) == 224


def test_occupied_cell_is_rejected_and_left_unchanged():
    board = create_board()
    place_stone(board, 2, 2, BLACK)
    with pytest.raises(ValueError, match="illegal move"):
        place_stone(board, 2, 2, WHITE)
    assert board[2, 2] == BLACK


@pytest.mark.parametrize("cell", [(-1, 0), (0, -1), (15, 0), (0, 15), (20, 20)])
def test_cells_off_the_board_are_rejected(cell):
    board = create_board()
    assert not is_legal(board, *cell)
    with pytest.raises(ValueError, match="illegal move"):
        place_stone(board, *cell, BLACK)
    assert (board == EMPTY).all()


def test_only_black_or_white_can_be_placed():
    with pytest.raises(ValueError, match="piece"):
        place_stone(create_board(), 0, 0, EMPTY)


def test_opponent_swaps_colours():
    assert opponent(BLACK) == WHITE
    assert opponent(WHITE) == BLACK


@pytest.mark.parametrize("name", DIRECTIONS)
@pytest.mark.parametrize("piece", [BLACK, WHITE])
def test_five_in_a_row_wins_in_every_direction(name, piece):
    cells = line((5, 6), DIRECTIONS[name])
    board = board_with(cells, piece)
    # The result must not depend on which of the five stones was placed last.
    assert all(is_winning_move(board, row, col) for row, col in cells)


@pytest.mark.parametrize(
    "start, name",
    [
        ((0, 0), "horizontal"),
        ((0, 10), "horizontal"),
        ((14, 0), "horizontal"),
        ((14, 10), "horizontal"),
        ((0, 0), "vertical"),
        ((10, 0), "vertical"),
        ((0, 14), "vertical"),
        ((10, 14), "vertical"),
        ((0, 0), "diagonal"),
        ((10, 10), "diagonal"),
        ((0, 10), "diagonal"),
        ((10, 0), "diagonal"),
        ((0, 14), "anti-diagonal"),
        ((10, 4), "anti-diagonal"),
        ((0, 4), "anti-diagonal"),
        ((10, 14), "anti-diagonal"),
    ],
)
def test_five_in_a_row_wins_at_edges_and_corners(start, name):
    cells = line(start, DIRECTIONS[name])
    board = board_with(cells)
    assert all(is_winning_move(board, row, col) for row, col in cells)


def test_every_possible_line_of_five_is_detected(five_scanner):
    count = 0
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            for direction in DIRECTIONS.values():
                cells = line((row, col), direction)
                if not all(0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE for r, c in cells):
                    continue
                board = board_with(cells, WHITE)
                assert five_scanner(board, WHITE)
                assert all(is_winning_move(board, r, c) for r, c in cells)
                count += 1
    assert count == 572


@pytest.mark.parametrize("name", DIRECTIONS)
@pytest.mark.parametrize("start", [(5, 6), (0, 4), (11, 4)])
def test_four_in_a_row_is_not_a_win(name, start):
    cells = line(start, DIRECTIONS[name], length=4)
    board = board_with(cells)
    assert not any(is_winning_move(board, row, col) for row, col in cells)


def test_four_at_the_edge_is_not_completed_by_the_next_row():
    # (0, 11)..(0, 14) and (1, 0) are consecutive in the flattened board but not in a line.
    board = board_with([(0, 11), (0, 12), (0, 13), (0, 14), (1, 0)])
    assert not any(is_winning_move(board, row, col) for row, col in stones(board))


def test_five_with_a_gap_is_not_a_win():
    board = board_with([(7, 3), (7, 4), (7, 6), (7, 7), (7, 8)])
    assert not any(is_winning_move(board, row, col) for row, col in stones(board))


def test_five_cells_of_mixed_colours_is_not_a_win():
    board = board_with([(7, 3), (7, 4), (7, 6), (7, 7)])
    place_stone(board, 7, 5, WHITE)
    assert not any(is_winning_move(board, row, col) for row, col in stones(board))


def test_more_than_five_in_a_row_also_wins():
    cells = line((3, 2), DIRECTIONS["diagonal"], length=6)
    board = board_with(cells)
    assert all(is_winning_move(board, row, col) for row, col in cells)


def test_an_empty_cell_is_never_a_winning_move():
    board = board_with(line((5, 6), DIRECTIONS["horizontal"]))
    assert not is_winning_move(board, 0, 0)


def test_win_check_agrees_with_a_brute_force_scan_on_random_boards(five_scanner):
    rng = np.random.default_rng(0)
    for _ in range(60):
        board = rng.choice([EMPTY, BLACK, WHITE], size=(15, 15), p=[0.3, 0.35, 0.35]).astype(
            np.int8
        )
        for piece in (BLACK, WHITE):
            cells = np.argwhere(board == piece)
            by_stone = any(is_winning_move(board, int(row), int(col)) for row, col in cells)
            assert by_stone == five_scanner(board, piece)


def test_full_board_without_five_is_a_draw_position(drawn_board, five_scanner):
    assert is_full(drawn_board)
    assert legal_moves(drawn_board) == []
    assert not five_scanner(drawn_board, BLACK)
    assert not five_scanner(drawn_board, WHITE)
    assert not any(
        is_winning_move(drawn_board, row, col)
        for row in range(BOARD_SIZE)
        for col in range(BOARD_SIZE)
    )


def test_board_is_not_full_while_a_cell_is_empty(drawn_board):
    drawn_board[6, 6] = EMPTY
    assert not is_full(drawn_board)
    assert legal_moves(drawn_board) == [(6, 6)]
