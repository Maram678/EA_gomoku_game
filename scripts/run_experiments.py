"""Run train + evaluate for several seeds in parallel and collect the result files.

This is the script behind the numbers in the README. It was run in a Kaggle CPU kernel
(4 vCPU) after `pip install -e .`, for example:

    python scripts/run_experiments.py --tag baseline --seeds 42 43 44 45 46 \
        -- --generations 30 --population-size 20

Everything after `--` is passed to `python -m gomoku_ea.train` unchanged. For each seed it
writes, under results/<tag>/seed_<seed>/:
    train.log      the training output
    history.json   per-generation statistics (`--history`, probe every generation)
    eval.txt       the table printed by `python -m gomoku_ea.evaluate --games 200`
    eval.json      the same scores as JSON
    game.json      the move list of one game between the saved black and white networks
and results/<tag>/run_info.json with the commands, timings, date and machine.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from gomoku_ea.board import BLACK, WHITE
from gomoku_ea.evolution import load_genomes
from gomoku_ea.game import play_game


class Recorder:
    """Wrap a player and keep the moves it makes."""

    def __init__(self, player, piece, moves):
        self.player, self.piece, self.moves = player, piece, moves

    def select_move(self, board, piece):
        row, col = self.player.select_move(board, piece)
        self.moves.append([int(row), int(col), int(piece)])
        return row, col


def record_game(genomes: Path, path: Path) -> None:
    black, white = load_genomes(genomes)
    moves: list[list[int]] = []
    result = play_game(Recorder(black, BLACK, moves), Recorder(white, WHITE, moves))
    path.write_text(json.dumps({"winner": int(result.winner), "moves": moves}))


def run_seed(seed: int, out: Path, train_args: list[str], eval_games: int, work: Path) -> dict:
    seed_dir = out / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    genomes = work / f"genomes_seed_{seed}.npz"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}
    train_cmd = [sys.executable, "-m", "gomoku_ea.train", *train_args, "--seed", str(seed),
                 "--output", str(genomes), "--history", str(seed_dir / "history.json"),
                 "--probe-every", "1", "--probe-games", "100"]
    eval_cmd = [sys.executable, "-m", "gomoku_ea.evaluate", "--genomes", str(genomes),
                "--games", str(eval_games), "--seed", str(seed),
                "--json", str(seed_dir / "eval.json")]
    start = time.time()
    with (seed_dir / "train.log").open("w") as log:
        subprocess.run(train_cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    train_seconds = time.time() - start
    start = time.time()
    report = subprocess.run(eval_cmd, capture_output=True, text=True, env=env, check=True)
    eval_seconds = time.time() - start
    (seed_dir / "eval.txt").write_text(report.stdout)
    record_game(genomes, seed_dir / "game.json")
    print(f"seed {seed}: train {train_seconds:.0f}s, evaluate {eval_seconds:.0f}s\n"
          f"{report.stdout}", flush=True)
    return {"seed": seed, "train_command": " ".join(train_cmd[1:]),
            "evaluate_command": " ".join(eval_cmd[1:]),
            "train_seconds": round(train_seconds, 1), "evaluate_seconds": round(eval_seconds, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/gomoku_work"))
    parser.add_argument("train_args", nargs="*")
    args = parser.parse_args()
    out = args.results / args.tag
    out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc)
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(
            lambda seed: run_seed(seed, out, args.train_args, args.eval_games, args.work),
            args.seeds,
        ))
    info = {
        "tag": args.tag,
        "seeds": args.seeds,
        "train_args": args.train_args,
        "eval_games": args.eval_games,
        "started_utc": started.isoformat(timespec="seconds"),
        "wall_seconds": round(time.time() - start, 1),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "cpu_count": os.cpu_count(), "python": platform.python_version(),
                    "numpy": np.__version__},
        "parallel_workers": args.workers,
        "runs": runs,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
