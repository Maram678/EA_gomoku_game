# Co-evolving Neural Networks for Gomoku

A Gomoku (five in a row, 15 x 15 board) player whose move-scoring neural networks are not trained by gradient descent but evolved: a population of black players and a population of white players play each other, and a genetic algorithm breeds the next generation from the winners. It includes the evolution loop, an evaluation against a random-move baseline, and a Tkinter board to play against a network or watch two programs play.

This is a corrected rewrite of a university course project. It has now been run for 8 seeds (see [Results](#results)). Main result: with the documented settings (30 generations, no elitism) the evolved networks win 63% of games against a random mover, against 50% for untrained networks, but the best network of the very first, random generation already wins 63%, so the 29 generations of evolution add nothing measurable. With two of the networks kept between generations, 100 generations and stronger mutation, the evolved networks win 84% (range 68% to 94% over the 8 seeds). The player is still weak: the bar is a random mover.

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
| Replacement | The whole population is replaced each generation (no elitism). `--elite k` optionally copies the k networks with the most wins unchanged into the next generation; the default is 0 |
| Generations / seed | 30 / 42 (command-line defaults) |

Population size, hidden size, mutation rate and mutation range are the values in the original script. The number of generations, the game schedule and the sharing radius did not exist there and are choices made in this rewrite.

## Results

All numbers below come from runs made on 27 December 2026 in a Kaggle CPU kernel (4 vCPU, Python 3.13, NumPy 2.1.3), four seeds at a time, one per core. Seeds 42 to 49 were used for every configuration. The raw files are in [`results/`](results): for each configuration and seed the training log, a per-generation history, the evaluation table and its JSON, and the move list of one game between the two saved networks; `run_info.json` holds the exact commands, timings and machine, and `summary.json` the means and spreads. The runs were driven by [`scripts/run_experiments.py`](scripts/run_experiments.py) and the figures drawn by [`scripts/plot_results.py`](scripts/plot_results.py).

For each seed:

```bash
python -m gomoku_ea.train --generations 30 --population-size 20 --seed <s> \
    --history history.json --probe-every 1 --probe-games 100
python -m gomoku_ea.evaluate --genomes outputs/best_genomes.npz --games 200 --seed <s> --json eval.json
```

`--history` and `--probe-every` only record statistics; the probe games use their own random generator, so the evolution is the same as without them (this is tested). The evaluation used `--seed <s>` instead of the default 0 so that the untrained and random-mover rows are drawn independently for each seed.

### Evaluation against a random mover

Win rate over 200 games per seed (100 as black, 100 as white), mean ± standard deviation over 8 seeds. There were no draws. With 100 games one seed's win rate has a sampling error of about ±0.05, so single seeds are noisy.

| Configuration | Player | As black | As white | Overall | Seeds above untrained |
|---|---|---|---|---|---|
| Documented: 30 generations, no elitism | evolved networks | 0.646 ± 0.124 | 0.611 ± 0.081 | 0.629 ± 0.078 | 7 of 8 |
| | untrained networks | 0.507 ± 0.039 | 0.488 ± 0.065 | 0.497 ± 0.040 | |
| | random mover | 0.514 ± 0.063 | 0.481 ± 0.054 | 0.498 ± 0.045 | |
| Control: 1 generation (best of the random initial population) | selected networks | 0.634 ± 0.082 | 0.627 ± 0.100 | 0.631 ± 0.075 | 8 of 8 |
| Improvement 1: `--elite 2 --generations 100` | evolved networks | 0.765 ± 0.086 | 0.705 ± 0.138 | 0.735 ± 0.052 | 8 of 8 |
| Improvement 2: `--elite 2 --generations 100 --mutation-rate 0.05 --mutation-scale 0.5` | evolved networks | 0.849 ± 0.099 | 0.821 ± 0.083 | 0.835 ± 0.085 | 8 of 8 |

The untrained and random-mover rows were measured again in every configuration; their overall win rates stay between 0.486 and 0.506 (see each `summary.json`).

![Bar chart of win rates against a random mover, as black and as white, for the documented configuration, the generation-1 control, the two improved configurations, untrained networks and a random mover. The documented configuration and the control are both near 0.63, the improved configurations near 0.74 and 0.84, untrained networks and the random mover near 0.5.](assets/evaluation.png)

**Did evolution help?** With the documented settings, the evolved networks are clearly above untrained networks (0.63 against 0.50 overall, higher in 7 of 8 seeds). But that gap is explained by selection alone. The control, which saves the top scorers of generation 1 without any breeding, reaches the same 0.63, and seed by seed the 30-generation networks are on average 0.002 below it (higher in 4 of 8 seeds). The training curve shows the same thing: the win rate of each generation's best network against a random mover stays flat at about 0.6 for all 30 generations. So the documented configuration does not show that evolution helped.

With elitism and more generations it does. Keeping the two best networks of each colour and running 100 generations raises the overall win rate to 0.735, 0.10 above the generation-1 control on average (higher in 7 of 8 seeds). Adding a stronger mutation (5% of the weights changed by up to ±0.5 instead of 1% by up to ±0.1) gives 0.835, 0.20 above the control (higher in 7 of 8 seeds). The two improved recipes change three settings together, so these runs do not show how much each setting contributes. The defaults of the command line are unchanged.

### Training curves

![Two panels for the documented configuration over 30 generations. Left: the win rate of each generation's best black and best white network against a random mover, mean and standard deviation over 8 seeds; both stay between about 0.55 and 0.67 with no trend. Right: the best and mean number of wins per network in the co-evolution games; the best stays around 15 and the mean at 10.](assets/training_curves.png)

![The same two panels for the two improved configurations over 100 generations. The win rate of the best networks against a random mover rises from about 0.62 in generation 1 to between 0.73 and 0.84 in generation 100. In the co-evolution games the black population gradually wins more and the white population less.](assets/training_curves_improved.png)

The left panels are probes: every generation, the best black and the best white network play 50 games each against a random mover. The right panels show the fitness signal itself, which is relative to the current opponents. With the documented settings every network plays 20 games and the mean is fixed at 10 wins per network because there are no draws. With elitism the black population slowly pulls ahead of the white one in the co-evolution games, and games between the two populations get shorter (a mean of about 110 moves in generation 1, between 16 and 79 moves in generation 100 depending on the seed and the configuration).

### One game between the evolved networks

![Animated replay of a 78-move game between the evolved black and white networks of seed 42 of improvement 2, ending with five white stones in a row.](assets/evolved_game.gif)

The game between the saved black and white networks of seed 42, improvement 2, replayed from the recorded move list (`results/improved_elite2_g100_mut/seed_42/game.json`). The final position is also in [`assets/evolved_game_final.png`](assets/evolved_game_final.png). Neither network plays recognisable Gomoku: stones are spread over the board and threats are rarely blocked. In two other seeds of the same configuration the game ended after 10 and 13 moves because the losing network never blocked the line.

The board window (`gomoku_ea.play`) was not used for these results and is still only covered by the automated checks of its click and turn handling.

## Getting started

Requires Python 3.10 or later and NumPy. The board window uses Tkinter, which comes with the python.org installers; some Linux distributions package it separately. Everything runs on a CPU. With the default settings a generation is 400 games; on one core of a Kaggle CPU kernel a generation took about 10 seconds, including the 100 probe games used for the history, and the documented 30-generation run about 5 minutes.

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

`python -m gomoku_ea.train --help` lists the remaining options (`--opponents`, `--hidden-size`, `--mutation-rate`, `--mutation-scale`, `--share-radius`, `--elite`, and `--history`, `--probe-every`, `--probe-games` for the per-generation statistics). `python -m gomoku_ea.evaluate --json scores.json` also writes the scores to a file.

The best recipe measured so far (improvement 2 in [Results](#results)):

```bash
python -m gomoku_ea.train --generations 100 --population-size 20 --elite 2 \
    --mutation-rate 0.05 --mutation-scale 0.5 --seed 42
```

To repeat all runs of the results section and redraw the figures (the plotting script needs matplotlib and Pillow):

```bash
python scripts/run_experiments.py --tag baseline --seeds 42 43 44 45 46 47 48 49 -- --generations 30 --population-size 20
python scripts/run_experiments.py --tag gen1_selection_only --seeds 42 43 44 45 46 47 48 49 -- --generations 1 --population-size 20
python scripts/run_experiments.py --tag improved_elite2_g100 --seeds 42 43 44 45 46 47 48 49 -- --generations 100 --population-size 20 --elite 2
python scripts/run_experiments.py --tag improved_elite2_g100_mut --seeds 42 43 44 45 46 47 48 49 -- --generations 100 --population-size 20 --elite 2 --mutation-rate 0.05 --mutation-scale 0.5
```

The commands used for the figures are listed at the top of `scripts/plot_results.py`.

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
├── scripts/
│   ├── run_experiments.py  # train + evaluate several seeds in parallel, collect result files
│   └── plot_results.py     # summaries and README figures from results/
├── results/            # raw result files of every run in the Results section
├── assets/             # README figures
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

Added after the rewrite, for the measured runs: an optional per-generation history with probes against a random mover (`--history`, `--probe-every`, `--probe-games`), JSON output for the evaluation (`--json`), and optional elitism (`--elite`, default 0, which leaves the original full replacement unchanged). No bug had to be fixed to run the code on the real settings.

Kept as in the original: the NumPy network with one sigmoid hidden layer of 100 units and no biases, standard-normal initial weights, the +1 / -1 / 0 board encoding from the mover's side, two populations of 20, the distance measure between networks, roulette-wheel selection of two parents, one-point crossover, the mutation rate and range, and full replacement of the population each generation. The sigmoid now clips its input so that extreme weights cannot overflow.

The board helpers in the original script (`create_board`, `drop_piece`, `is_valid_location`, `get_next_open_row`, `winning_move` and the constants around them) have the same names and structure as Keith Galli's Connect Four tutorial code (the Connect4-Python repository), which is where the column-drop rule came from. Those helpers are not used in this version. Fitness sharing is the standard technique introduced by Goldberg and Richardson (1987).

## Limitations

- **A weak player.** The best recipe wins 84% of games against a random mover, which almost never blocks. Nothing here was measured against a person or a Gomoku program, and the sample game shows play without recognisable Gomoku structure. A 225-100-225 network with no search and no knowledge of lines, threats or blocking is a poor fit for Gomoku.
- **The documented settings do not improve over selection.** With 30 generations and full replacement, the evolved networks are no better than the top scorers of the random initial population. The gain appears only with elitism, 100 generations and stronger mutation, and those three changes were not tested separately.
- **Few seeds and short evaluations.** 8 seeds and 200 evaluation games per seed; the spread between seeds (standard deviation 0.05 to 0.09 overall) is larger than the sampling error of one seed.
- **The fitness signal is coarse and relative.** A network scores by beating opponents that are themselves weak, and a narrow win counts the same as a dominant one. Wins are only comparable within one generation, which is why the curves use a random-mover probe. With elitism the two populations drift apart (black wins more and more of the co-evolution games), and in two seeds a game between the saved networks ended after 10 and 13 moves.
- **No archive.** With `--elite` the best networks survive, but there is no hall of fame and no evaluation against past champions, so cycling is not measured. The saved networks are the top scorers of the last generation, not the best seen during the run.
- **Saturated activations.** With standard-normal weights (kept from the original) most output units, and after the opening most hidden units, sit close to 0 or 1, which makes a network insensitive to small changes of the board. Smaller initial weights were not tried.
- **Simplified rules.** Free-style Gomoku only: six or more in a row also wins, and there are no opening restrictions for black.
- **Board window.** It is covered by automated checks of its click and turn handling, not by a usability review, and it was not used for the results.

## Next steps

- Separate the effects of elitism, the number of generations and the mutation settings with one change at a time, over more seeds.
- Add a hall of fame and evaluate against past champions to detect cycling.
- Evaluate against a stronger reference than a random mover, for example a simple player that completes or blocks lines of four.
- Compare runs with and without fitness sharing, and with different sharing radii.
- Scale the initial weights and add biases to avoid saturation.
- Give the network a better view of the board, for example line or pattern features, or convolutional weights shared across cells.

## Source

Rewritten from a university course project that was first uploaded in May 2024 as a single script, `code.py`. The course presentation, `presentation.pptm`, is kept unchanged from that upload.

## Licence

Released under the [MIT License](LICENSE).
