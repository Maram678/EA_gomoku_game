# Co-evolving Neural Networks for Gomoku

A Gomoku (five in a row, 15 x 15 board) player whose move-scoring neural networks are not trained by gradient descent but evolved: a population of black players and a population of white players play each other, and a genetic algorithm breeds the next generation from the winners. It includes the evolution loop, an evaluation against a random-move baseline, and a Tkinter board to play against a network or watch two programs play.

This is a corrected rewrite of a university course project. No playing-strength results are recorded yet (see [Results](#results)), and the method as it stands should be expected to produce a weak player (see [Limitations](#limitations)).

## Problem

Gomoku has a simple rule and a large search space: 225 cells, and a game can last well over a hundred moves. The question this project explores is whether a small feed-forward network can learn to choose moves with no game knowledge, no labelled games and no gradients, using only the outcome of games between two populations that evolve against each other.

## Where it is useful

- As a compact, readable example of neuroevolution and competitive co-evolution written in plain NumPy.
- As a starting point for experiments with fitness sharing, selection schemes or network shapes on a board game.
- It is a learning project, not a strong Gomoku engine.

## Key features

- Gomoku rules with free placement on any empty cell, a win check in all four directions, and draw detection on a full board.
- A 225-100-225 network that scores every cell; occupied cells are masked, so a network can only choose a legal move.
- Two co-evolving populations (black and white) with win-count fitness, fitness sharing, roulette-wheel selection, one-point crossover and sparse mutation.
- One seed controls the whole run: initial weights, pairings, selection, crossover and mutation.
- Command-line tools to evolve, to evaluate against a random mover, and to play in a Tkinter window.
- Tests that run without a display, a dataset or any download.

## How it works

```mermaid
flowchart LR
    A[Black population<br/>20 networks] --> C[Games:<br/>black i vs white j]
    B[White population<br/>20 networks] --> C
    C --> D[Wins per network]
    D --> E[Fitness sharing:<br/>wins / niche count]
    E --> F[Roulette selection,<br/>one-point crossover,<br/>mutation]
    F --> A
    F --> B
    D --> G[Best black and white<br/>of the final generation<br/>saved as .npz]
```

A network sees the board from the side of the player to move: its own stones are +1, the opponent's are -1 and empty cells are 0. It returns one score per cell, and the move is the empty cell with the highest score. The networks are deterministic, so one game decides each pairing.

There is no dataset. The only training signal is who won each game.

| Setting | Value |
|---|---|
| Board and rules | 15 x 15, a stone on any empty cell, black moves first, five or more in a row wins, a full board is a draw |
| Network | 225 inputs, 100 sigmoid hidden units, 225 sigmoid outputs, no biases (45,000 weights), standard-normal initial weights |
| Population | 20 black and 20 white networks |
| Games per generation | Every black network against every white network (400 games), or `--opponents k` games per network |
| Fitness | Number of games won, divided by the network's niche count |
| Niche count | Sum over the population of `max(0, 1 - d / radius)`, where `d` is the sum of the norms of the two weight-matrix differences and `radius` is 1.0 x the mean pairwise distance |
| Selection | Roulette wheel on the shared fitness, two parents per child, uniform when nobody won |
| Crossover | One point on the flattened weights |
| Mutation | Each weight changes with probability 0.01 by a value drawn from U(-0.1, 0.1) |
| Replacement | The whole population is replaced each generation (no elitism) |
| Generations / seed | 30 / 42 (command-line defaults) |

Population size, hidden size, mutation rate and mutation range are the values in the original script. The number of generations, the game schedule and the sharing radius did not exist there and are choices made in this rewrite.

## Results

No results are recorded for this project. The original script could not run (see [Changes from the original code](#changes-from-the-original-code)) and left no logs, and the corrected code has not been run for a full evolution.

The pipeline has been run end to end as a smoke test (a few generations with a small population, then the evaluation and the board window), which shows that the code works and nothing about how well the evolved networks play. To produce results:

```bash
python -m gomoku_ea.train --generations 30 --population-size 20 --seed 42
python -m gomoku_ea.evaluate --genomes outputs/best_genomes.npz --games 200
```

The evaluation plays the saved networks against a player that picks a random empty cell, half of the games as black and half as white, and prints wins, draws and losses. It prints the same figures for untrained networks and for a random mover in the same seats, because black moves first and a win rate means little without those references. Any claim that evolution helped should rest on the evolved row being clearly above the untrained row over several seeds.

## Getting started

Requires Python 3.10 or later and NumPy. The board window uses Tkinter, which comes with the python.org installers; some Linux distributions package it separately. Everything runs on a CPU; with the default settings a generation is 400 games and takes a few seconds.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```bash
# Evolve the two populations and save the best networks of the final generation
python -m gomoku_ea.train --generations 30 --population-size 20 --seed 42 --output outputs/best_genomes.npz

# Win rate against a random mover
python -m gomoku_ea.evaluate --genomes outputs/best_genomes.npz --games 200

# Play black against the evolved white network (click a cell to place a stone)
python -m gomoku_ea.play --black human --white network

# Play against a random mover; no saved networks needed
python -m gomoku_ea.play --black human --white random

# Watch the two evolved networks play each other
python -m gomoku_ea.play --black network --white network

# Run the tests
pytest
```

`python -m gomoku_ea.train --help` lists the remaining options (`--opponents`, `--hidden-size`, `--mutation-rate`, `--mutation-scale`, `--share-radius`).

## Project structure

```
├── pyproject.toml
├── src/gomoku_ea/
│   ├── board.py        # rules: legal moves, placement, win check, full board
│   ├── network.py      # the 225-100-225 network, board encoding, masked move choice
│   ├── game.py         # one game between two players; the random mover
│   ├── evolution.py    # populations, games, fitness sharing, selection, crossover, mutation, save/load
│   ├── train.py        # command line: run the evolution
│   ├── evaluate.py     # command line: win rate against a random mover
│   └── play.py         # command line: Tkinter board
└── tests/
```

## Changes from the original code

The original submission was one script, `code.py`. It crashed on the first move, so everything below describes what the code said, not behaviour that was ever observed.

| Original | This version | Reason |
|---|---|---|
| Both classes defined `_init_` instead of `__init__`, and the genetic algorithm was created without its population size. | Normal constructors. | The constructors never ran, so no weights or populations existed and the first move raised `AttributeError`. |
| A move was a column: the network had 15 outputs and the stone went to the first free cell of that column, as in Connect Four. | The network has 225 outputs, one per cell, and a stone can go on any empty cell. | The project is Gomoku, where stones are not dropped down a column. |
| When the chosen column was full the move was skipped and another network was asked; a full board was never detected. | Occupied cells are masked before the argmax, a full board is a draw, and an illegal move raises an error. | Nothing guaranteed that a game would end. |
| Every single move was made by a network picked at random from the population, and a win added 1 to the win count of all networks of that colour. | A game is played by one black and one white network from start to finish, and the win is credited to the winner only. | With shared credit every network has the same fitness, so selection cannot prefer anything. |
| `evolve()` was never called. Each of the five runs built new random populations and played one game. | `train.py` evaluates a generation, breeds the next one and repeats. | No evolution took place. |
| Adjusted fitness was wins divided by the summed distance to all other networks. | Fitness sharing: wins divided by the niche count (described above). | The original lowered the fitness of networks that differ from the rest, which removes diversity instead of protecting it, and divided by zero when the networks were identical. The sharing radius is a new setting. |
| Roulette selection failed with `ValueError` when no network of a colour had a win. | Uniform selection in that case. | A population that loses every game must still be able to reproduce. |
| The crossover comment said "arithmetic" and "intermediate". | Named one-point crossover. | That is what the code did; the behaviour is unchanged. |
| The win check scanned the whole board after every move. | Only the lines through the last stone are checked. | Speed. The original check was correct, and the rule is the same (five or more). |
| Each run drew a new random seed and printed it. | One `--seed` feeds a single NumPy generator. | Reproducible runs. |
| The script opened a Tkinter window as soon as it started and only displayed the programs' games. | The window is a separate command where a person can also play by clicking; Tkinter is imported only when the window opens. | To let a person play, and so that training and tests need no display. |
| No way to keep a network. | The best black and white networks of the final generation are saved to and loaded from a `.npz` file. | Needed to evaluate and to play. |
| No evaluation. | `evaluate.py` and the test suite. | Needed to measure anything. |

Kept as in the original: the NumPy network with one sigmoid hidden layer of 100 units and no biases, standard-normal initial weights, the +1 / -1 / 0 board encoding from the mover's side, two populations of 20, the distance measure between networks, roulette-wheel selection of two parents, one-point crossover, the mutation rate and range, and full replacement of the population each generation. The sigmoid now clips its input so that extreme weights cannot overflow.

The board helpers in the original script (`create_board`, `drop_piece`, `is_valid_location`, `get_next_open_row`, `winning_move` and the constants around them) have the same names and structure as Keith Galli's Connect Four tutorial code (the Connect4-Python repository), which is where the column-drop rule came from. Those helpers are not used in this version. Fitness sharing is the standard technique introduced by Goldberg and Richardson (1987).

## Limitations

- **Expect a weak player.** A 225-100-225 network with no search and no knowledge of lines, threats or blocking is a poor fit for Gomoku, and 20 networks are a very small sample of a 45,000-dimensional weight space. Nothing measured so far shows that the evolved networks beat untrained ones.
- **The fitness signal is coarse and relative.** A network scores by beating opponents that are themselves close to random, and a narrow win counts the same as a dominant one. Wins are only comparable within one generation.
- **No elitism or archive.** The whole population is replaced, so a good network can be lost, and the saved networks are the top scorers of the last generation, not the best seen during the run.
- **Saturated activations.** With standard-normal weights (kept from the original) most output units, and after the opening most hidden units, sit close to 0 or 1, which makes a network insensitive to small changes of the board.
- **A random mover is a low bar.** It almost never blocks, so a good win rate against it would say little about play against a person.
- **Simplified rules.** Free-style Gomoku only: six or more in a row also wins, and there are no opening restrictions for black.
- **Board window.** It is covered by automated checks of its click and turn handling, not by a usability review.

## Next steps

- Run the evolution for several seeds and report the evaluation with its spread.
- Keep the best networks (elitism or a hall of fame) and evaluate against past champions to detect cycling.
- Compare runs with and without fitness sharing, and with different sharing radii.
- Scale the initial weights and add biases to avoid saturation.
- Give the network a better view of the board, for example line or pattern features, or convolutional weights shared across cells.

## Source

Rewritten from a university course project that was first uploaded in May 2024 as a single script, `code.py`. The course presentation, `presentation.pptm`, is kept unchanged from that upload.

## Licence

Released under the [MIT License](LICENSE).
