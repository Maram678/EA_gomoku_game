import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gomoku_ea import evaluate, play, train
from gomoku_ea.board import BLACK, EMPTY, WHITE
from gomoku_ea.evolution import EvolutionSettings, load_genomes
from gomoku_ea.game import RandomPlayer
from gomoku_ea.network import Network

SRC = Path(__file__).resolve().parents[1] / "src"
TINY = ["--population-size", "3", "--hidden-size", "6"]


@pytest.fixture
def genomes(tmp_path):
    path = tmp_path / "best.npz"
    train.main(["--generations", "2", *TINY, "--seed", "1", "--output", str(path)])
    return path


def test_train_writes_loadable_genomes_and_logs_each_generation(tmp_path, capsys):
    path = tmp_path / "out" / "best.npz"
    train.main(["--generations", "3", *TINY, "--seed", "1", "--output", str(path)])
    output = capsys.readouterr().out

    assert [line.split()[1] for line in output.splitlines()[:3]] == ["1/3", "2/3", "3/3"]
    assert "games 9" in output
    assert str(path) in output
    black, white = load_genomes(path)
    assert black.input_hidden.shape == white.input_hidden.shape == (225, 6)


def test_training_is_reproducible_from_the_seed():
    settings = EvolutionSettings(population_size=3, hidden_size=6)

    def run(seed):
        black, white = train.run_evolution(settings, 3, seed, log=lambda line: None)
        return np.concatenate((black.genome(), white.genome()))

    assert np.array_equal(run(5), run(5))
    assert not np.array_equal(run(5), run(6))


def test_history_records_every_generation_without_changing_the_evolution():
    settings = EvolutionSettings(population_size=3, hidden_size=6)
    history = []
    plain = train.run_evolution(settings, 4, 7, log=lambda line: None)
    logged = train.run_evolution(
        settings, 4, 7, log=lambda line: None, history=history, probe_every=3, probe_games=4
    )

    for a, b in zip(plain, logged, strict=True):
        assert np.array_equal(a.genome(), b.genome())
    assert [entry["generation"] for entry in history] == [1, 2, 3, 4]
    for entry in history:
        assert entry["black_wins"] + entry["white_wins"] + entry["draws"] == entry["games"] == 9
        assert entry["best_black_wins"] >= entry["mean_black_wins"]
    # Probes in the first generation, every third one and the last one.
    probed = [entry["generation"] for entry in history if "probe_black" in entry]
    assert probed == [1, 3, 4]
    for entry in history:
        if "probe_black" in entry:
            assert sum(entry["probe_black"].values()) == 2
            assert sum(entry["probe_white"].values()) == 2


def test_train_writes_the_history_file(tmp_path, capsys):
    history_path = tmp_path / "history.json"
    train.main(
        [
            "--generations", "2", *TINY, "--seed", "1",
            "--output", str(tmp_path / "best.npz"),
            "--history", str(history_path), "--probe-every", "1", "--probe-games", "2",
        ]
    )
    capsys.readouterr()
    record = json.loads(history_path.read_text())
    assert record["seed"] == 1
    assert record["settings"]["population_size"] == 3
    assert len(record["history"]) == 2
    assert all("probe_white" in entry for entry in record["history"])


def test_train_rejects_invalid_arguments(tmp_path, capsys):
    for arguments in (["--generations", "0"], ["--population-size", "1"]):
        with pytest.raises(SystemExit):
            train.main([*arguments, "--output", str(tmp_path / "never.npz")])
    assert not (tmp_path / "never.npz").exists()
    capsys.readouterr()


def test_evaluate_prints_a_win_rate_for_the_evolved_networks(genomes, capsys):
    evaluate.main(["--genomes", str(genomes), "--games", "6", "--seed", "0"])
    lines = capsys.readouterr().out.splitlines()

    assert "win rate" in lines[1]
    rows = {line[:20].strip(): line[20:].split() for line in lines[2:]}
    assert set(rows) == {"evolved networks", "untrained networks", "random mover"}
    for as_black, as_white, win_rate in rows.values():
        assert sum(map(int, as_black.split("/"))) == 3
        assert sum(map(int, as_white.split("/"))) == 3
        assert 0.0 <= float(win_rate) <= 1.0


def test_evaluate_writes_the_scores_to_json(genomes, tmp_path, capsys):
    path = tmp_path / "eval.json"
    evaluate.main(["--genomes", str(genomes), "--games", "4", "--json", str(path)])
    capsys.readouterr()
    scores = json.loads(path.read_text())
    assert set(scores) == {"evolved networks", "untrained networks", "random mover"}
    for row in scores.values():
        for side in ("as_black", "as_white"):
            assert row[side]["wins"] + row[side]["draws"] + row[side]["losses"] == 2
        assert 0.0 <= row["win_rate"] <= 1.0


def test_score_against_random_counts_every_game_from_the_right_side():
    rng = np.random.default_rng(0)
    network = Network.random(rng, hidden_size=6)
    for piece in (BLACK, WHITE):
        score = evaluate.score_against_random(lambda: network, piece, 5, rng)
        assert score.games == 5
        assert score.win_rate == score.wins / 5


def test_score_win_rate_counts_draws_as_not_won(monkeypatch):
    outcomes = iter([BLACK, EMPTY, WHITE, BLACK])
    monkeypatch.setattr(
        evaluate, "play_game", lambda black, white: SimpleNamespace(winner=next(outcomes))
    )
    score = evaluate.score_against_random(lambda: None, BLACK, 4, np.random.default_rng(0))
    assert (score.wins, score.draws, score.losses) == (2, 1, 1)
    assert score.win_rate == 0.5
    assert evaluate.Score().win_rate == 0.0


def test_evaluate_reports_a_missing_genome_file(tmp_path, capsys):
    with pytest.raises(SystemExit):
        evaluate.main(["--genomes", str(tmp_path / "missing.npz")])
    assert "gomoku_ea.train" in capsys.readouterr().err


def test_play_module_does_not_import_tkinter_until_a_window_is_opened():
    code = "import sys, gomoku_ea.play; sys.exit('tkinter' in sys.modules)"
    environment = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run([sys.executable, "-c", code], env=environment, check=False)
    assert result.returncode == 0


def test_build_player_returns_the_right_chooser_for_each_kind(genomes):
    rng = np.random.default_rng(0)
    black, white = load_genomes(genomes)

    assert play.build_player("human", BLACK, genomes, rng) is None
    assert isinstance(play.build_player("random", WHITE, genomes, rng), RandomPlayer)
    as_black = play.build_player("network", BLACK, genomes, rng)
    as_white = play.build_player("network", WHITE, genomes, rng)
    assert np.array_equal(as_black.input_hidden, black.input_hidden)
    assert np.array_equal(as_white.input_hidden, white.input_hidden)
    with pytest.raises(ValueError, match="unknown player kind"):
        play.build_player("minimax", BLACK, genomes, rng)


def test_play_reports_a_missing_genome_file_before_opening_a_window(tmp_path, capsys):
    with pytest.raises(SystemExit):
        play.main(["--white", "network", "--genomes", str(tmp_path / "missing.npz")])
    assert "gomoku_ea.train" in capsys.readouterr().err


def test_pixels_map_to_cells():
    assert play.cell_at(0, 0) == (0, 0)
    assert play.cell_at(29, 29) == (0, 0)
    assert play.cell_at(30, 0) == (0, 1)
    assert play.cell_at(449, 449) == (14, 14)
    # x is the column and y is the row.
    assert play.cell_at(100, 250) == (8, 3)
    assert play.cell_at(450, 10) is None
    assert play.cell_at(-1, 10) is None


@pytest.fixture
def tk_root():
    tkinter = pytest.importorskip("tkinter")
    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        pytest.skip("no display available")
    root.withdraw()
    yield root
    root.destroy()


def click(window, row, col):
    window.on_click(SimpleNamespace(x=col * play.SQUARE + 5, y=row * play.SQUARE + 5))


def test_window_human_move_is_answered_by_the_computer(tk_root):
    window = play.GomokuWindow(tk_root, None, RandomPlayer(np.random.default_rng(0)), delay_ms=0)

    click(window, 7, 7)
    assert window.board[7, 7] == BLACK
    assert window.turn == WHITE

    # It is the computer's turn, so a second click must be ignored.
    click(window, 0, 0)
    assert window.board[0, 0] == EMPTY

    window._computer_move()
    assert (window.board == WHITE).sum() == 1
    assert window.turn == BLACK

    # A click on an occupied cell changes nothing.
    click(window, 7, 7)
    assert (window.board != EMPTY).sum() == 2
    assert window.turn == BLACK


def test_window_detects_a_win_and_starts_a_new_game(tk_root):
    window = play.GomokuWindow(tk_root, None, None)
    for col in range(4):
        click(window, 7, col)
        click(window, 0, col)
    click(window, 7, 4)

    assert window.finished
    assert "Black wins" in window.status.cget("text")
    click(window, 10, 10)
    assert window.board[10, 10] == EMPTY, "no stone may be placed after the game is over"

    window.new_game()
    assert not window.finished
    assert (window.board == EMPTY).all()
    assert window.turn == BLACK


def test_window_can_play_two_programs_to_the_end(tk_root):
    rng = np.random.default_rng(3)
    window = play.GomokuWindow(tk_root, RandomPlayer(rng), RandomPlayer(rng), delay_ms=0)
    for _ in range(225):
        if window.finished:
            break
        window._computer_move()
    assert window.finished
    assert window.status.cget("text").endswith(("five in a row.", "the board is full."))
