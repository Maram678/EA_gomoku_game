import numpy as np
import pytest

from gomoku_ea.board import BLACK, EMPTY, WHITE, create_board, is_legal, place_stone
from gomoku_ea.network import HIDDEN_SIZE, N_CELLS, Network, encode_board, sigmoid


def random_position(rng, stones):
    board = create_board()
    cells = rng.choice(N_CELLS, size=stones, replace=False)
    for index, cell in enumerate(cells):
        place_stone(board, *divmod(int(cell), 15), BLACK if index % 2 == 0 else WHITE)
    return board


def test_default_architecture_is_225_100_225():
    network = Network.random(np.random.default_rng(0))
    assert (N_CELLS, HIDDEN_SIZE) == (225, 100)
    assert network.input_hidden.shape == (225, 100)
    assert network.hidden_output.shape == (100, 225)
    assert network.genome().shape == (45000,)


def test_forward_returns_one_score_per_cell_between_zero_and_one():
    rng = np.random.default_rng(0)
    network = Network.random(rng)
    scores = network.forward(encode_board(random_position(rng, 40), BLACK))
    assert scores.shape == (225,)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_sigmoid_is_stable_for_extreme_inputs():
    with np.errstate(all="raise"):
        values = sigmoid(np.array([-1e6, -50.0, 0.0, 50.0, 1e6]))
    assert np.isfinite(values).all()
    assert values[0] < 1e-200
    assert values[2] == 0.5
    assert values[4] == 1.0


def test_board_is_encoded_from_the_mover_point_of_view():
    board = create_board()
    place_stone(board, 0, 0, BLACK)
    place_stone(board, 0, 1, WHITE)
    as_black = encode_board(board, BLACK)
    as_white = encode_board(board, WHITE)
    assert as_black.shape == (225,)
    assert (as_black[0], as_black[1]) == (1.0, -1.0)
    assert (as_white[0], as_white[1]) == (-1.0, 1.0)
    assert np.array_equal(as_black, -as_white)
    assert (as_black[2:] == 0).all()


def test_selected_move_is_always_an_empty_cell():
    rng = np.random.default_rng(1)
    for stones in (0, 1, 50, 120, 200, 223, 224):
        for _ in range(10):
            network = Network.random(rng)
            board = random_position(rng, stones)
            for piece in (BLACK, WHITE):
                row, col = network.select_move(board, piece)
                assert is_legal(board, row, col)


def test_the_last_empty_cell_is_selected():
    rng = np.random.default_rng(2)
    board = random_position(rng, 224)
    ((row, col),) = [(int(r), int(c)) for r, c in np.argwhere(board == EMPTY)]
    assert Network.random(rng).select_move(board, BLACK) == (row, col)


def test_occupied_cell_is_masked_even_when_it_has_the_highest_score():
    # Weights built so that cell 112 (the centre) always scores highest and cell 30 second.
    hidden_output = np.zeros((4, 225))
    hidden_output[:, 112] = 5.0
    hidden_output[:, 30] = 2.0
    network = Network(np.zeros((225, 4)), hidden_output)
    board = create_board()

    assert network.select_move(board, BLACK) == (7, 7)
    place_stone(board, 7, 7, BLACK)
    assert network.select_move(board, WHITE) == (2, 0)
    place_stone(board, 2, 0, WHITE)
    assert is_legal(board, *network.select_move(board, BLACK))


def test_saturated_scores_still_give_a_legal_move():
    # Every output saturates at exactly 1.0, so the argmax is decided by the mask alone.
    network = Network(np.zeros((225, 3)), np.full((3, 225), 1e4))
    board = create_board()
    place_stone(board, 0, 0, BLACK)
    place_stone(board, 0, 1, WHITE)
    assert network.select_move(board, BLACK) == (0, 2)


def test_selecting_a_move_on_a_full_board_raises(drawn_board):
    with pytest.raises(ValueError, match="full"):
        Network.random(np.random.default_rng(0)).select_move(drawn_board, BLACK)


def test_board_of_the_wrong_size_is_rejected():
    network = Network.random(np.random.default_rng(0))
    with pytest.raises(ValueError, match="225"):
        network.select_move(create_board(9), BLACK)


def test_selection_is_deterministic():
    rng = np.random.default_rng(3)
    network = Network.random(rng)
    board = random_position(rng, 30)
    assert network.select_move(board, BLACK) == network.select_move(board.copy(), BLACK)


def test_genome_round_trip_keeps_weights_and_shapes():
    network = Network.random(np.random.default_rng(4), hidden_size=7)
    rebuilt = Network.from_genome(network.genome(), hidden_size=7)
    assert rebuilt.input_hidden.shape == (225, 7)
    assert rebuilt.hidden_output.shape == (7, 225)
    assert np.array_equal(rebuilt.input_hidden, network.input_hidden)
    assert np.array_equal(rebuilt.hidden_output, network.hidden_output)


def test_genome_is_a_copy():
    network = Network.random(np.random.default_rng(5), hidden_size=3)
    before = network.input_hidden.copy()
    genome = network.genome()
    genome[:] = 0
    assert np.array_equal(network.input_hidden, before)


def test_bad_weight_shapes_are_rejected():
    with pytest.raises(ValueError, match="fit together"):
        Network(np.zeros((225, 10)), np.zeros((9, 225)))
    with pytest.raises(ValueError, match="two-dimensional"):
        Network(np.zeros(225), np.zeros(225))
    with pytest.raises(ValueError, match="expected"):
        Network.from_genome(np.zeros(100), hidden_size=10)
