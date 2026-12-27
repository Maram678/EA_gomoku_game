r"""Draw the README figures and write summary.json from the files under results/.

The README figures were drawn with these two commands (the second one redraws
evaluation.png and the game unchanged and adds the second curve figure):

    python scripts/plot_results.py \
        --bars "baseline=evolved, 30 gen.
    (documented)" "gen1_selection_only=best of gen. 1
    (selection only)" "improved_elite2_g100=elite 2,
    100 gen." "improved_elite2_g100_mut=elite 2, 100 gen.,
    stronger mutation" \
        --curves baseline --curves-file training_curves.png \
        --game-tag improved_elite2_g100_mut --game-seed 42

    python scripts/plot_results.py --bars <same as above> \
        --curves "improved_elite2_g100=elite 2" \
                 "improved_elite2_g100_mut=elite 2, stronger mutation" \
        --curves-file training_curves_improved.png \
        --game-tag improved_elite2_g100_mut --game-seed 42

The line breaks inside the --bars labels are part of the labels.

Needs matplotlib and Pillow (not dependencies of the package).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROWS = ("evolved networks", "untrained networks", "random mover")
SIDES = ("as_black", "as_white")


def load_tag(results: Path, tag: str) -> list[dict]:
    runs = []
    for seed_dir in sorted((results / tag).glob("seed_*")):
        runs.append({
            "seed": int(seed_dir.name.split("_")[1]),
            "history": json.loads((seed_dir / "history.json").read_text())["history"],
            "eval": json.loads((seed_dir / "eval.json").read_text()),
            "game": json.loads((seed_dir / "game.json").read_text()),
        })
    return runs


def summarise(runs: list[dict]) -> dict:
    summary = {"seeds": [run["seed"] for run in runs], "evaluation": {}}
    for row in ROWS:
        summary["evaluation"][row] = {}
        for side in (*SIDES, "overall"):
            rates = [
                run["eval"][row][side]["win_rate"] if side != "overall"
                else run["eval"][row]["win_rate"]
                for run in runs
            ]
            summary["evaluation"][row][side] = {
                "per_seed": rates,
                "mean": float(np.mean(rates)),
                "std": float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0,
                "min": float(np.min(rates)),
                "max": float(np.max(rates)),
            }
    evolved = summary["evaluation"]["evolved networks"]
    untrained = summary["evaluation"]["untrained networks"]
    summary["seeds_where_evolved_beats_untrained"] = {
        side: int(sum(e > u for e, u in zip(evolved[side]["per_seed"],
                                            untrained[side]["per_seed"], strict=True)))
        for side in (*SIDES, "overall")
    }
    return summary


def curves(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    gens = [e["generation"] for e in runs[0]["history"] if key in e]
    values = np.array([[e[key]["wins"] / sum(e[key].values()) for e in run["history"] if key in e]
                       for run in runs])
    return np.array(gens), values


def plot_training(tag_runs: dict[str, list[dict]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8 + 0.25 * len(tag_runs)), sharey=False)
    colours = {"as_black": "#333333", "as_white": "#1f77b4"}
    styles = ["-", "--", ":"]
    for t, (tag, runs) in enumerate(tag_runs.items()):
        for key, side in (("probe_black", "as_black"), ("probe_white", "as_white")):
            gens, values = curves(runs, key)
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            label = f"best {side[3:]} network" + (f" ({tag})" if len(tag_runs) > 1 else "")
            axes[0].plot(gens, mean, styles[t], color=colours[side], label=label)
            axes[0].fill_between(gens, mean - std, mean + std, color=colours[side], alpha=0.15)
        for colour, side in (("black", "as_black"), ("white", "as_white")):
            gens = np.array([e["generation"] for e in runs[0]["history"]])
            best = np.array([[e[f"best_{colour}_wins"] for e in run["history"]] for run in runs])
            mean_w = np.array([[e[f"mean_{colour}_wins"] for e in run["history"]] for run in runs])
            label_suffix = f" ({tag})" if len(tag_runs) > 1 else ""
            axes[1].plot(gens, best.mean(axis=0), styles[t], color=colours[side],
                         label=f"best {colour}{label_suffix}")
            axes[1].fill_between(gens, best.mean(axis=0) - best.std(axis=0, ddof=1),
                                 best.mean(axis=0) + best.std(axis=0, ddof=1),
                                 color=colours[side], alpha=0.15)
            axes[1].plot(gens, mean_w.mean(axis=0), styles[t], color=colours[side], alpha=0.5,
                         linewidth=1, label=f"mean {colour}{label_suffix}")
    n = len(next(iter(tag_runs.values())))
    games = next(iter(tag_runs.values()))[0]["history"][0]["probe_black"]
    axes[0].set_title(f"Best network of each generation vs random mover\n"
                      f"({sum(games.values())} games per colour, mean ± sd over {n} seeds)",
                      fontsize=10)
    axes[0].set_xlabel("generation")
    axes[0].set_ylabel("win rate")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    axes[1].set_title(f"Wins in the co-evolution games\n(mean ± sd over {n} seeds)",
                      fontsize=10)
    axes[1].set_xlabel("generation")
    axes[1].set_ylabel("wins per network")
    axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_evaluation(bars: list[tuple[str, dict]], references: dict, path: Path) -> None:
    """Bars for each evolved configuration, then the two references of the first one."""
    groups = [(label, summary["evaluation"]["evolved networks"]) for label, summary in bars]
    groups += [(row, references["evaluation"][row]) for row in ROWS[1:]]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.38
    x = np.arange(len(groups))
    for k, (side, colour) in enumerate((("as_black", "#333333"), ("as_white", "#9ecae1"))):
        means = [g[side]["mean"] for _, g in groups]
        stds = [g[side]["std"] for _, g in groups]
        pos = x + (k - 0.5) * width
        ax.bar(pos, means, width, color=colour, edgecolor="#333333", label=f"playing {side[3:]}")
        ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor="#d62728", capsize=3)
        for p, (_, g) in zip(pos, groups, strict=True):
            ax.scatter(np.full(len(g[side]["per_seed"]), p), g[side]["per_seed"], s=8,
                       color="#ff7f0e", zorder=3)
    n = len(references["seeds"])
    ax.set_xticks(x, [label for label, _ in groups], fontsize=8)
    ax.set_ylabel("win rate against a random mover")
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_title(f"Evaluation: 100 games per colour per seed against a random mover\n"
                 f"(bars: mean, red: ± sd over {n} seeds, orange dots: single seeds)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def draw_board(moves: list[list[int]], upto: int, title: str) -> Image.Image:
    fig, ax = plt.subplots(figsize=(3.6, 3.9), dpi=80)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#e3c08d")
    for i in range(15):
        ax.plot([0, 14], [i, i], color="#5a4630", linewidth=0.6)
        ax.plot([i, i], [0, 14], color="#5a4630", linewidth=0.6)
    for n, (row, col, piece) in enumerate(moves[:upto]):
        face = "black" if piece == 1 else "white"
        ax.scatter(col, 14 - row, s=70, color=face, edgecolors="black", linewidths=0.6, zorder=3)
        if n == upto - 1:
            ax.scatter(col, 14 - row, s=12, color="#d62728", zorder=4)
    ax.set_xlim(-0.7, 14.7)
    ax.set_ylim(-0.7, 14.7)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return image


def render_game(game: dict, gif: Path, png: Path, label: str) -> None:
    moves = game["moves"]
    outcome = {1: "black wins", 2: "white wins", 0: "draw"}[game["winner"]]
    frames = []
    for upto in range(1, len(moves) + 1):
        title = f"{label}\nmove {upto} of {len(moves)}"
        if upto == len(moves):
            title += f": {outcome}"
        frames.append(draw_board(moves, upto, title).convert("P", palette=Image.ADAPTIVE,
                                                              colors=16))
    durations = [180] * (len(frames) - 1) + [3000]
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=True)
    final = f"{label}\nfinal position after {len(moves)} moves: {outcome}"
    draw_board(moves, len(moves), final).save(png)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--bars", nargs="+", default=["baseline=evolved, 30 generations"],
                        help="TAG=LABEL for each evolved bar; the first gives the references")
    parser.add_argument("--curves", nargs="+", default=["baseline"],
                        help="TAG[=LABEL] for each training-curve figure group")
    parser.add_argument("--curves-file", default="training_curves.png")
    parser.add_argument("--game-tag", default="baseline")
    parser.add_argument("--game-seed", type=int, default=42)
    args = parser.parse_args()
    args.assets.mkdir(exist_ok=True)
    bars = [item.split("=", 1) for item in args.bars]
    curve_items = [(item.split("=", 1) + [item])[:2] for item in args.curves]
    tags = dict.fromkeys([tag for tag, _ in bars] + [tag for tag, _ in curve_items])
    tag_runs = {tag: load_tag(args.results, tag) for tag in tags}
    summaries = {}
    for tag, runs in tag_runs.items():
        summaries[tag] = summarise(runs)
        (args.results / tag / "summary.json").write_text(json.dumps(summaries[tag], indent=1))
        print(f"== {tag} ({len(runs)} seeds)")
        for row, sides in summaries[tag]["evaluation"].items():
            print(f"{row:<20} " + "  ".join(
                f"{side} {v['mean']:.3f} +- {v['std']:.3f} [{v['min']:.2f}, {v['max']:.2f}]"
                for side, v in sides.items()))
        print("seeds where evolved > untrained:",
              summaries[tag]["seeds_where_evolved_beats_untrained"])
    plot_training({label: tag_runs[tag] for tag, label in curve_items},
                  args.assets / args.curves_file)
    plot_evaluation([(label, summaries[tag]) for tag, label in bars], summaries[bars[0][0]],
                    args.assets / "evaluation.png")
    game_run = next(r for r in tag_runs[args.game_tag] if r["seed"] == args.game_seed)
    render_game(game_run["game"], args.assets / "evolved_game.gif",
                args.assets / "evolved_game_final.png",
                f"evolved black vs evolved white, seed {args.game_seed}")


if __name__ == "__main__":
    main()
