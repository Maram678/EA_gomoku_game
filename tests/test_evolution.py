import numpy as np
import pytest

from gomoku_ea.evolution import (
    CoEvolution,
    EvolutionSettings,
    adjusted_fitness,
    crossover,
    genome_distance,
    load_genomes,
    mutate,
    save_genomes,
    selection_probabilities,
)
from gomoku_ea.network import Network

# A small hidden layer keeps the games fast; the board is still 15x15.
SMALL = EvolutionSettings(population_size=4, hidden_size=8)


def random_network(seed, hidden_size=8):
    return Network.random(np.random.default_rng(seed), hidden_size=hidden_size)


def same_weights(a, b):
    return np.array_equal(a.input_hidden, b.input_hidden) and np.array_equal(
        a.hidden_output, b.hidden_output
    )


def test_crossover_keeps_shapes_and_joins_head_of_one_parent_to_tail_of_the_other():
    parent1, parent2 = random_network(1), random_network(2)
    child = crossover(parent1, parent2, np.random.default_rng(0))

    assert child.input_hidden.shape == parent1.input_hidden.shape == (225, 8)
    assert child.hidden_output.shape == parent1.hidden_output.shape == (8, 225)

    genome1, genome2, genome = parent1.genome(), parent2.genome(), child.genome()
    point = int((genome == genome1).sum())
    assert 1 <= point <= genome.size - 1
    assert np.array_equal(genome[:point], genome1[:point])
    assert np.array_equal(genome[point:], genome2[point:])


def test_crossover_respects_the_seed_and_leaves_the_parents_alone():
    parent1, parent2 = random_network(1), random_network(2)
    before1, before2 = parent1.genome(), parent2.genome()

    first = crossover(parent1, parent2, np.random.default_rng(7))
    second = crossover(parent1, parent2, np.random.default_rng(7))
    other = crossover(parent1, parent2, np.random.default_rng(8))

    assert same_weights(first, second)
    assert not same_weights(first, other)
    assert np.array_equal(parent1.genome(), before1)
    assert np.array_equal(parent2.genome(), before2)


def test_crossover_always_takes_at_least_one_weight_from_each_parent():
    parent1 = Network(np.zeros((225, 1)), np.zeros((1, 225)))
    parent2 = Network(np.ones((225, 1)), np.ones((1, 225)))
    rng = np.random.default_rng(0)
    for _ in range(200):
        total = crossover(parent1, parent2, rng).genome().sum()
        assert 1 <= total <= 449


def test_crossover_rejects_parents_of_different_sizes():
    with pytest.raises(ValueError, match="same architecture"):
        crossover(random_network(1, 8), random_network(2, 9), np.random.default_rng(0))


def test_mutation_keeps_shapes_and_changes_about_one_percent_of_the_weights():
    network = random_network(3, hidden_size=100)
    before = network.genome()
    mutated = mutate(network, np.random.default_rng(0), rate=0.01, scale=0.1)

    assert mutated.input_hidden.shape == (225, 100)
    assert mutated.hidden_output.shape == (100, 225)
    delta = mutated.genome() - before
    changed = int((delta != 0).sum())
    # 45,000 weights at rate 0.01: mean 450, standard deviation about 21.
    assert 340 <= changed <= 560
    assert np.abs(delta).max() <= 0.1
    assert np.array_equal(network.genome(), before), "the input network must not be modified"


def test_mutation_respects_the_seed():
    network = random_network(3)
    first = mutate(network, np.random.default_rng(5))
    second = mutate(network, np.random.default_rng(5))
    other = mutate(network, np.random.default_rng(6), rate=0.5)
    assert same_weights(first, second)
    assert not same_weights(first, other)


def test_mutation_rate_zero_changes_nothing_and_rate_one_changes_everything():
    network = random_network(3)
    assert same_weights(mutate(network, np.random.default_rng(0), rate=0.0), network)
    everything = mutate(network, np.random.default_rng(0), rate=1.0).genome() - network.genome()
    assert (everything != 0).mean() > 0.99


def test_distance_is_zero_for_copies_and_symmetric():
    a, b = random_network(1), random_network(2)
    assert genome_distance(a, a) == 0.0
    assert genome_distance(a, b) == pytest.approx(genome_distance(b, a))
    expected = np.linalg.norm(a.input_hidden - b.input_hidden) + np.linalg.norm(
        a.hidden_output - b.hidden_output
    )
    assert genome_distance(a, b) == pytest.approx(expected)


def test_adjusted_fitness_is_finite_when_all_individuals_are_identical():
    # The original divided by the summed distance to the others, which is 0 here.
    network = random_network(1)
    population = [network, network, network, network]
    wins = np.array([3.0, 0.0, 1.0, 2.0])
    with np.errstate(all="raise"):
        fitness = adjusted_fitness(wins, population)
    assert np.isfinite(fitness).all()
    assert fitness == pytest.approx(wins / 4)


def test_adjusted_fitness_is_finite_for_a_single_individual():
    assert adjusted_fitness(np.array([5.0]), [random_network(1)]) == pytest.approx([5.0])


def test_sharing_lowers_the_fitness_of_crowded_networks_not_of_isolated_ones():
    clone = random_network(1)
    near_clone = mutate(clone, np.random.default_rng(0), rate=0.01, scale=0.1)
    isolated = random_network(2)
    population = [clone, clone, near_clone, isolated]
    fitness = adjusted_fitness(np.full(4, 6.0), population)

    assert np.isfinite(fitness).all()
    assert fitness[3] == pytest.approx(6.0), "an isolated network keeps its wins"
    assert fitness[0] == pytest.approx(fitness[1])
    assert fitness[0] < 6.0 / 2, "three near-identical networks share their wins"
    assert fitness[3] > fitness[:3].max()


def test_adjusted_fitness_never_exceeds_the_raw_wins_and_keeps_zeros():
    population = [random_network(seed) for seed in range(6)]
    wins = np.array([0.0, 1.0, 2.0, 0.0, 4.0, 3.0])
    fitness = adjusted_fitness(wins, population)
    assert (fitness <= wins).all()
    assert (fitness[wins == 0] == 0).all()
    assert (fitness[wins > 0] > 0).all()


def test_share_radius_zero_only_groups_exact_copies():
    a, b = random_network(1), random_network(2)
    fitness = adjusted_fitness(np.array([4.0, 4.0, 4.0]), [a, a, b], share_radius=0.0)
    assert fitness == pytest.approx([2.0, 2.0, 4.0])


def test_selection_probabilities_are_proportional_and_fall_back_to_uniform():
    assert selection_probabilities(np.array([1.0, 3.0, 0.0])) == pytest.approx([0.25, 0.75, 0.0])
    assert selection_probabilities(np.zeros(4)) == pytest.approx([0.25] * 4)
    assert selection_probabilities(np.array([np.nan, 1.0])) == pytest.approx([0.5, 0.5])


def test_evaluation_credits_each_game_to_one_individual():
    evolution = CoEvolution(SMALL, np.random.default_rng(0))
    stats = evolution.evaluate()

    assert stats.games == 16
    assert stats.black_wins + stats.white_wins + stats.draws == 16
    assert evolution.black_wins.sum() == stats.black_wins
    assert evolution.white_wins.sum() == stats.white_wins
    assert 9 <= stats.mean_moves <= 225
    # Every network plays four games, so no one can have more than four wins.
    assert evolution.black_wins.max() <= 4
    assert evolution.white_wins.max() <= 4


def test_opponents_setting_limits_the_games_per_network():
    settings = EvolutionSettings(population_size=4, hidden_size=8, opponents=2)
    evolution = CoEvolution(settings, np.random.default_rng(0))
    stats = evolution.evaluate()
    assert stats.games == 8
    assert evolution.black_wins.max() <= 2
    assert evolution.white_wins.max() <= 2


def test_one_generation_runs_and_keeps_the_population_size_and_shapes():
    evolution = CoEvolution(SMALL, np.random.default_rng(0))
    old_black = list(evolution.black_population)
    evolution.evaluate()
    evolution.evolve()

    for population in (evolution.black_population, evolution.white_population):
        assert len(population) == 4
        for network in population:
            assert network.input_hidden.shape == (225, 8)
            assert network.hidden_output.shape == (8, 225)
            assert np.isfinite(network.genome()).all()
    assert all(child is not parent for child in evolution.black_population for parent in old_black)
    assert evolution.black_wins.sum() == 0 and evolution.white_wins.sum() == 0

    # The new generation can be evaluated in turn.
    assert evolution.evaluate().games == 16


def test_children_are_built_from_the_weights_of_the_previous_generation():
    settings = EvolutionSettings(population_size=4, hidden_size=8, mutation_rate=0.0)
    evolution = CoEvolution(settings, np.random.default_rng(0))
    parent_genomes = np.stack([network.genome() for network in evolution.black_population])
    evolution.evaluate()
    evolution.evolve()
    for child in evolution.black_population:
        # Without mutation every weight is inherited from a parent at the same position.
        assert (child.genome() == parent_genomes).any(axis=0).all()


def test_evolution_is_reproducible_from_the_seed():
    def run(seed):
        evolution = CoEvolution(SMALL, np.random.default_rng(seed))
        evolution.evaluate()
        evolution.evolve()
        return np.stack([network.genome() for network in evolution.black_population])

    assert np.array_equal(run(11), run(11))
    assert not np.array_equal(run(11), run(12))


def test_elite_networks_survive_unchanged_and_default_keeps_no_one():
    settings = EvolutionSettings(population_size=4, hidden_size=8, elite=2)
    evolution = CoEvolution(settings, np.random.default_rng(0))
    evolution.evaluate()
    evolution.black_wins = np.array([1.0, 3.0, 0.0, 2.0])
    old_black = list(evolution.black_population)
    evolution.evolve()
    assert evolution.black_population[0] is old_black[1]
    assert evolution.black_population[1] is old_black[3]
    assert len(evolution.black_population) == 4
    assert all(child is not parent for child in evolution.black_population[2:]
               for parent in old_black)


def test_elite_zero_gives_the_same_run_as_before():
    def run(settings):
        evolution = CoEvolution(settings, np.random.default_rng(3))
        evolution.evaluate()
        evolution.evolve()
        return np.stack([network.genome() for network in evolution.black_population])

    assert np.array_equal(run(SMALL), run(EvolutionSettings(population_size=4, hidden_size=8,
                                                            elite=0)))


def test_evolve_and_best_require_an_evaluation_first():
    evolution = CoEvolution(SMALL, np.random.default_rng(0))
    with pytest.raises(RuntimeError, match="evaluate"):
        evolution.evolve()
    with pytest.raises(RuntimeError, match="evaluate"):
        evolution.best()
    evolution.evaluate()
    evolution.evolve()
    with pytest.raises(RuntimeError, match="evaluate"):
        evolution.evolve()


def test_evolve_works_when_a_population_has_no_wins_or_is_identical():
    evolution = CoEvolution(SMALL, np.random.default_rng(0))
    evolution.evaluate()
    # The original raised here: roulette selection over all-zero weights.
    evolution.black_wins[:] = 0
    evolution.white_population = [evolution.white_population[0]] * 4
    with np.errstate(all="raise"):
        evolution.evolve()
    assert len(evolution.black_population) == len(evolution.white_population) == 4


def test_best_returns_the_networks_with_the_most_wins():
    evolution = CoEvolution(SMALL, np.random.default_rng(0))
    evolution.evaluate()
    evolution.black_wins = np.array([0.0, 3.0, 1.0, 2.0])
    evolution.white_wins = np.array([2.0, 0.0, 0.0, 4.0])
    black, white = evolution.best()
    assert black is evolution.black_population[1]
    assert white is evolution.white_population[3]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"population_size": 1},
        {"population_size": 4, "opponents": 0},
        {"population_size": 4, "opponents": 5},
        {"mutation_rate": 1.5},
        {"share_radius": -1.0},
        {"population_size": 4, "elite": 4},
        {"elite": -1},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        EvolutionSettings(**kwargs)


def test_save_and_load_round_trip(tmp_path):
    black, white = random_network(1), random_network(2)
    # No ".npz" suffix on purpose: the file must be written under exactly this name.
    path = save_genomes(tmp_path / "nested" / "genomes.bin", black, white)

    assert path == tmp_path / "nested" / "genomes.bin"
    assert [item.name for item in path.parent.iterdir()] == ["genomes.bin"]
    loaded_black, loaded_white = load_genomes(path)
    assert same_weights(loaded_black, black)
    assert same_weights(loaded_white, white)
    assert not same_weights(loaded_black, loaded_white)


def test_loading_a_missing_file_explains_how_to_create_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="gomoku_ea.train"):
        load_genomes(tmp_path / "missing.npz")


def test_loading_a_file_without_the_genome_arrays_is_rejected(tmp_path):
    path = tmp_path / "other.npz"
    np.savez(path, something=np.zeros(3))
    with pytest.raises(ValueError, match="not a genome file"):
        load_genomes(path)


def test_loading_networks_for_another_board_size_is_rejected(tmp_path):
    small = Network(np.zeros((81, 4)), np.zeros((4, 81)))
    path = save_genomes(tmp_path / "small.npz", small, small)
    with pytest.raises(ValueError, match="expected 225"):
        load_genomes(path)
