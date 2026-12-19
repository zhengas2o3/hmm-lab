"""Tests for hmm_lab.core.

The inference tests cross-check the scaled forward-backward and Viterbi
implementations against brute-force enumeration over all state paths,
which is exact (but exponential) for the small sequences used here.
"""

import itertools
import math
import unittest

from hmm_lab import HMM


def coin_model():
    return HMM(
        pi=[0.5, 0.5],
        transition=[[0.9, 0.1], [0.1, 0.9]],
        emission=[[0.5, 0.5], [0.75, 0.25]],
        states=["Fair", "Loaded"],
        symbols=["Heads", "Tails"],
    )


def brute_force(model, obs):
    """Return (likelihood, best_path, best_prob, gamma, xi) by enumeration."""
    n = model.n_states
    likelihood = 0.0
    best_path, best_prob = None, -1.0
    gamma = [[0.0] * n for _ in obs]
    xi = [[[0.0] * n for _ in range(n)] for _ in range(len(obs) - 1)]
    for path in itertools.product(range(n), repeat=len(obs)):
        prob = model.pi[path[0]] * model.emission[path[0]][obs[0]]
        for t in range(1, len(obs)):
            prob *= model.transition[path[t - 1]][path[t]]
            prob *= model.emission[path[t]][obs[t]]
        likelihood += prob
        if prob > best_prob:
            best_path, best_prob = list(path), prob
        for t, state in enumerate(path):
            gamma[t][state] += prob
        for t in range(len(obs) - 1):
            xi[t][path[t]][path[t + 1]] += prob
    if likelihood > 0:
        gamma = [[v / likelihood for v in row] for row in gamma]
        xi = [[[v / likelihood for v in row] for row in mat] for mat in xi]
    return likelihood, best_path, best_prob, gamma, xi


class TestValidation(unittest.TestCase):
    def test_valid_model_attributes(self):
        model = coin_model()
        self.assertEqual(model.n_states, 2)
        self.assertEqual(model.n_symbols, 2)
        self.assertEqual(model.A, model.transition)
        self.assertEqual(model.B, model.emission)
        self.assertEqual(model.state_name(1), "Loaded")
        self.assertEqual(model.symbol_name(0), "Heads")

    def test_pi_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            HMM([0.5, 0.4], [[0.5, 0.5]] * 2, [[0.5, 0.5]] * 2)

    def test_pi_negative_entry(self):
        with self.assertRaises(ValueError):
            HMM([1.2, -0.2], [[0.5, 0.5]] * 2, [[0.5, 0.5]] * 2)

    def test_pi_empty(self):
        with self.assertRaises(ValueError):
            HMM([], [], [])

    def test_pi_non_finite(self):
        with self.assertRaises(ValueError):
            HMM([float("nan"), 1.0], [[0.5, 0.5]] * 2, [[0.5, 0.5]] * 2)

    def test_pi_bool_entry_rejected(self):
        with self.assertRaises(ValueError):
            HMM([True, 0.0], [[0.5, 0.5]] * 2, [[0.5, 0.5]] * 2)

    def test_transition_wrong_row_count(self):
        with self.assertRaises(ValueError):
            HMM([0.5, 0.5], [[0.5, 0.5]], [[0.5, 0.5]] * 2)

    def test_transition_not_square(self):
        with self.assertRaises(ValueError):
            HMM(
                [0.5, 0.5],
                [[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]],
                [[0.5, 0.5]] * 2,
            )

    def test_transition_row_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            HMM([0.5, 0.5], [[0.9, 0.2], [0.1, 0.9]], [[0.5, 0.5]] * 2)

    def test_emission_row_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            HMM([0.5, 0.5], [[0.5, 0.5]] * 2, [[0.5, 0.6], [0.5, 0.5]])

    def test_emission_ragged_rows(self):
        with self.assertRaises(ValueError):
            HMM(
                [0.5, 0.5],
                [[0.5, 0.5]] * 2,
                [[0.5, 0.5], [0.2, 0.3, 0.5]],
            )

    def test_emission_negative_entry(self):
        with self.assertRaises(ValueError):
            HMM([0.5, 0.5], [[0.5, 0.5]] * 2, [[1.1, -0.1], [0.5, 0.5]])

    def test_states_wrong_length(self):
        with self.assertRaises(ValueError):
            HMM([0.5, 0.5], [[0.5, 0.5]] * 2, [[0.5, 0.5]] * 2, states=["only"])

    def test_states_must_be_unique(self):
        with self.assertRaises(ValueError):
            HMM(
                [0.5, 0.5],
                [[0.5, 0.5]] * 2,
                [[0.5, 0.5]] * 2,
                states=["same", "same"],
            )

    def test_symbols_wrong_length(self):
        with self.assertRaises(ValueError):
            HMM(
                [0.5, 0.5],
                [[0.5, 0.5]] * 2,
                [[0.5, 0.5]] * 2,
                symbols=["a", "b", "c"],
            )

    def test_single_state_model(self):
        model = HMM([1.0], [[1.0]], [[0.3, 0.7]])
        self.assertEqual(model.n_states, 1)
        self.assertAlmostEqual(model.log_likelihood([0, 1, 1]), math.log(0.3 * 0.7 * 0.7))

    def test_to_dict_from_dict_roundtrip(self):
        model = coin_model()
        clone = HMM.from_dict(model.to_dict())
        self.assertEqual(clone.to_dict(), model.to_dict())

    def test_from_dict_aliases(self):
        model = HMM.from_dict(
            {"initial": [1.0], "A": [[1.0]], "B": [[0.25, 0.75]]}
        )
        self.assertEqual(model.emission, [[0.25, 0.75]])

    def test_from_dict_missing_keys(self):
        with self.assertRaises(ValueError):
            HMM.from_dict({"pi": [1.0]})

    def test_random_model_is_stochastic_and_seeded(self):
        a = HMM.random(3, 4, seed=11)
        b = HMM.random(3, 4, seed=11)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertAlmostEqual(sum(a.pi), 1.0)
        for row in a.transition + a.emission:
            self.assertAlmostEqual(sum(row), 1.0)
            self.assertTrue(all(p > 0 for p in row))

    def test_random_model_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            HMM.random(0, 2)
        with self.assertRaises(ValueError):
            HMM.random(2, 0)


class TestObservationHandling(unittest.TestCase):
    def setUp(self):
        self.model = coin_model()

    def test_empty_observations_rejected(self):
        with self.assertRaises(ValueError):
            self.model.log_likelihood([])

    def test_out_of_range_observation_rejected(self):
        with self.assertRaises(ValueError):
            self.model.log_likelihood([0, 2])

    def test_negative_observation_rejected(self):
        with self.assertRaises(ValueError):
            self.model.log_likelihood([-1])

    def test_non_integer_observation_rejected(self):
        with self.assertRaises(ValueError):
            self.model.log_likelihood([0.0, 1.0])

    def test_encode_symbol_names(self):
        self.assertEqual(self.model.encode(["Heads", "Tails", "Heads"]), [0, 1, 0])

    def test_encode_integer_strings_and_ints(self):
        self.assertEqual(self.model.encode(["0", 1, "1"]), [0, 1, 1])

    def test_encode_unknown_symbol(self):
        with self.assertRaises(ValueError):
            self.model.encode(["Edge"])


class TestForward(unittest.TestCase):
    def test_log_likelihood_matches_brute_force(self):
        model = coin_model()
        obs = [0, 0, 1, 0, 0, 0, 1, 0]
        likelihood, *_ = brute_force(model, obs)
        self.assertAlmostEqual(model.log_likelihood(obs), math.log(likelihood), places=12)

    def test_log_likelihood_matches_brute_force_three_states(self):
        model = HMM.random(3, 3, seed=5)
        obs = [0, 2, 1, 1, 2, 0]
        likelihood, *_ = brute_force(model, obs)
        self.assertAlmostEqual(model.log_likelihood(obs), math.log(likelihood), places=12)

    def test_single_observation(self):
        model = coin_model()
        expected = math.log(0.5 * 0.5 + 0.5 * 0.75)
        self.assertAlmostEqual(model.log_likelihood([0]), expected, places=12)

    def test_alpha_rows_sum_to_one(self):
        model = coin_model()
        alpha, scales, _ = model.forward([0, 1, 0, 0, 1])
        self.assertEqual(len(alpha), 5)
        self.assertEqual(len(scales), 5)
        for row in alpha:
            self.assertAlmostEqual(sum(row), 1.0, places=12)

    def test_scales_product_is_likelihood(self):
        model = coin_model()
        obs = [0, 0, 1, 0]
        _, scales, loglik = model.forward(obs)
        product = 1.0
        for scale in scales:
            product *= scale
        self.assertAlmostEqual(product, math.exp(loglik), places=12)
        self.assertAlmostEqual(model.likelihood(obs), product, places=12)

    def test_long_sequence_does_not_underflow(self):
        model = coin_model()
        _, obs = model.sample(5000, seed=3)
        loglik = model.log_likelihood(obs)
        self.assertTrue(math.isfinite(loglik))
        self.assertLess(loglik, 0.0)

    def test_zero_probability_sequence(self):
        model = HMM([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(model.log_likelihood([1]), float("-inf"))
        self.assertEqual(model.likelihood([1]), 0.0)
        self.assertEqual(model.log_likelihood([0, 1]), float("-inf"))


class TestForwardBackward(unittest.TestCase):
    def test_gamma_matches_brute_force(self):
        model = coin_model()
        obs = [0, 0, 1, 0, 0, 1]
        _, _, _, expected_gamma, _ = brute_force(model, obs)
        gamma = model.posteriors(obs)
        for got_row, exp_row in zip(gamma, expected_gamma):
            for got, exp in zip(got_row, exp_row):
                self.assertAlmostEqual(got, exp, places=10)

    def test_gamma_rows_sum_to_one(self):
        model = HMM.random(3, 2, seed=9)
        gamma, _, _ = model.forward_backward([0, 1, 1, 0, 1, 0, 0])
        for row in gamma:
            self.assertAlmostEqual(sum(row), 1.0, places=12)

    def test_xi_matches_brute_force(self):
        model = coin_model()
        obs = [0, 1, 0, 0, 1]
        _, _, _, _, expected_xi = brute_force(model, obs)
        _, xi, _ = model.forward_backward(obs)
        self.assertEqual(len(xi), len(obs) - 1)
        for got_mat, exp_mat in zip(xi, expected_xi):
            for got_row, exp_row in zip(got_mat, exp_mat):
                for got, exp in zip(got_row, exp_row):
                    self.assertAlmostEqual(got, exp, places=10)

    def test_xi_marginals_match_gamma(self):
        model = HMM.random(3, 3, seed=4)
        gamma, xi, _ = model.forward_backward([2, 0, 1, 1, 2])
        for t, mat in enumerate(xi):
            self.assertAlmostEqual(sum(sum(row) for row in mat), 1.0, places=12)
            for i in range(3):
                self.assertAlmostEqual(sum(mat[i]), gamma[t][i], places=10)
                self.assertAlmostEqual(
                    sum(mat[i2][i] for i2 in range(3)), gamma[t + 1][i], places=10
                )

    def test_single_observation_posterior(self):
        model = coin_model()
        gamma, xi, _ = model.forward_backward([0])
        self.assertEqual(xi, [])
        # P(Fair | Heads) = .25 / (.25 + .375) = 0.4
        self.assertAlmostEqual(gamma[0][0], 0.4, places=12)
        self.assertAlmostEqual(gamma[0][1], 0.6, places=12)

    def test_backward_final_row_is_ones(self):
        model = coin_model()
        beta = model.backward([0, 1, 0])
        self.assertEqual(beta[-1], [1.0, 1.0])
        self.assertEqual(len(beta), 3)

    def test_zero_probability_posteriors_raise(self):
        model = HMM([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            model.forward_backward([1])
        with self.assertRaises(ValueError):
            model.backward([1])


class TestViterbi(unittest.TestCase):
    def test_matches_brute_force(self):
        model = coin_model()
        obs = [0, 0, 1, 0, 0, 0, 1, 0]
        _, expected_path, expected_prob, _, _ = brute_force(model, obs)
        path, logprob = model.viterbi(obs)
        self.assertEqual(path, expected_path)
        self.assertAlmostEqual(logprob, math.log(expected_prob), places=12)

    def test_matches_brute_force_three_states(self):
        model = HMM.random(3, 3, seed=17)
        obs = [1, 0, 2, 2, 1, 0]
        _, expected_path, expected_prob, _, _ = brute_force(model, obs)
        path, logprob = model.viterbi(obs)
        self.assertAlmostEqual(logprob, math.log(expected_prob), places=10)
        # Path itself must attain the brute-force optimum.
        prob = model.pi[path[0]] * model.emission[path[0]][obs[0]]
        for t in range(1, len(obs)):
            prob *= model.transition[path[t - 1]][path[t]] * model.emission[path[t]][obs[t]]
        self.assertAlmostEqual(prob, expected_prob, places=12)

    def test_single_observation(self):
        path, logprob = coin_model().viterbi([0])
        self.assertEqual(path, [1])  # Loaded: 0.5 * 0.75 > 0.5 * 0.5
        self.assertAlmostEqual(logprob, math.log(0.375), places=12)

    def test_viterbi_logprob_not_above_log_likelihood(self):
        model = HMM.random(3, 2, seed=23)
        obs = [0, 1, 0, 0, 1, 1, 0]
        _, logprob = model.viterbi(obs)
        self.assertLessEqual(logprob, model.log_likelihood(obs) + 1e-12)

    def test_zero_probability_path(self):
        model = HMM([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
        path, logprob = model.viterbi([0, 1])
        self.assertEqual(len(path), 2)
        self.assertEqual(logprob, float("-inf"))

    def test_ties_break_to_lowest_index(self):
        model = HMM([0.5, 0.5], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]])
        path, _ = model.viterbi([0, 1, 0])
        self.assertEqual(path, [0, 0, 0])


class TestSampling(unittest.TestCase):
    def test_deterministic_with_seed(self):
        model = coin_model()
        self.assertEqual(model.sample(50, seed=42), model.sample(50, seed=42))

    def test_different_seeds_differ(self):
        model = coin_model()
        self.assertNotEqual(model.sample(50, seed=1), model.sample(50, seed=2))

    def test_lengths_and_ranges(self):
        states, obs = coin_model().sample(100, seed=0)
        self.assertEqual(len(states), 100)
        self.assertEqual(len(obs), 100)
        self.assertTrue(all(s in (0, 1) for s in states))
        self.assertTrue(all(o in (0, 1) for o in obs))

    def test_generate_alias(self):
        model = coin_model()
        self.assertEqual(model.generate(10, seed=5), model.sample(10, seed=5))

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            coin_model().sample(0)
        with self.assertRaises(ValueError):
            coin_model().sample(-3)

    def test_single_state_sampling(self):
        model = HMM([1.0], [[1.0]], [[0.0, 1.0]])
        states, obs = model.sample(5, seed=1)
        self.assertEqual(states, [0] * 5)
        self.assertEqual(obs, [1] * 5)


class TestBaumWelch(unittest.TestCase):
    def setUp(self):
        self.true_model = coin_model()
        _, self.train_obs = self.true_model.sample(300, seed=7)
        # Asymmetric emission rows: identical rows would make the states
        # indistinguishable and EM would stay at the symmetric saddle.
        self.start = HMM(
            pi=[0.5, 0.5],
            transition=[[0.7, 0.3], [0.3, 0.7]],
            emission=[[0.55, 0.45], [0.65, 0.35]],
            states=["Fair", "Loaded"],
            symbols=["Heads", "Tails"],
        )

    def test_log_likelihood_history_is_monotonic(self):
        _, history = self.start.train(self.train_obs, max_iter=50, tol=0.0)
        for earlier, later in zip(history, history[1:]):
            self.assertGreaterEqual(later, earlier - 1e-9)

    def test_training_improves_likelihood(self):
        _, history = self.start.train(self.train_obs, max_iter=50)
        self.assertGreater(history[-1], history[0])

    def test_history_length_with_zero_tolerance(self):
        _, history = self.start.train(self.train_obs, max_iter=5, tol=0.0)
        self.assertEqual(len(history), 6)

    def test_early_stopping_with_large_tolerance(self):
        _, history = self.start.train(self.train_obs, max_iter=100, tol=1e9)
        self.assertEqual(len(history), 2)

    def test_zero_iterations_returns_start(self):
        trained, history = self.start.train(self.train_obs, max_iter=0)
        self.assertEqual(len(history), 1)
        self.assertEqual(trained.to_dict(), self.start.to_dict())

    def test_original_model_unchanged(self):
        before = self.start.to_dict()
        self.start.train(self.train_obs, max_iter=10)
        self.assertEqual(self.start.to_dict(), before)

    def test_trained_model_is_stochastic_and_named(self):
        trained, _ = self.start.train(self.train_obs, max_iter=20)
        self.assertAlmostEqual(sum(trained.pi), 1.0, places=12)
        for row in trained.transition + trained.emission:
            self.assertAlmostEqual(sum(row), 1.0, places=12)
        self.assertEqual(trained.states, ["Fair", "Loaded"])
        self.assertEqual(trained.symbols, ["Heads", "Tails"])

    def test_multiple_sequences_monotonic(self):
        sequences = [self.train_obs[:100], self.train_obs[100:200], self.train_obs[200:]]
        _, history = self.start.train(sequences, max_iter=30, tol=0.0)
        for earlier, later in zip(history, history[1:]):
            self.assertGreaterEqual(later, earlier - 1e-9)

    def test_flat_and_wrapped_sequence_agree(self):
        _, history_flat = self.start.train(self.train_obs, max_iter=3, tol=0.0)
        _, history_wrapped = self.start.train([self.train_obs], max_iter=3, tol=0.0)
        self.assertEqual(history_flat, history_wrapped)

    def test_smoothing_keeps_probabilities_positive(self):
        # Training data contains only symbol 0; without smoothing the
        # emission probability of symbol 1 collapses to exactly 0.
        trained, _ = self.start.train([0] * 40, max_iter=5, smoothing=0.1)
        for row in trained.pi, *trained.transition, *trained.emission:
            if isinstance(row, float):
                self.assertGreater(row, 0.0)
            else:
                self.assertTrue(all(p > 0.0 for p in row))
        unsmoothed, _ = self.start.train([0] * 40, max_iter=5, smoothing=0.0)
        self.assertTrue(
            any(p == 0.0 for row in unsmoothed.emission for p in row)
        )

    def test_recovers_loaded_coin_emission_ordering(self):
        trained, _ = self.start.train(self.train_obs, max_iter=100, tol=1e-7)
        heads = [row[0] for row in trained.emission]
        # One state should end up clearly more Heads-biased than the other.
        self.assertGreater(max(heads) - min(heads), 0.1)

    def test_baum_welch_alias(self):
        _, history_a = self.start.train(self.train_obs, max_iter=3, tol=0.0)
        _, history_b = self.start.baum_welch(self.train_obs, max_iter=3, tol=0.0)
        self.assertEqual(history_a, history_b)

    def test_invalid_training_arguments(self):
        with self.assertRaises(ValueError):
            self.start.train(self.train_obs, max_iter=-1)
        with self.assertRaises(ValueError):
            self.start.train(self.train_obs, smoothing=-0.1)
        with self.assertRaises(ValueError):
            self.start.train([], max_iter=5)

    def test_zero_probability_training_sequence_raises(self):
        model = HMM([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            model.train([0, 1], max_iter=5)


if __name__ == "__main__":
    unittest.main()
