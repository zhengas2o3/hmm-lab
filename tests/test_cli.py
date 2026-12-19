"""Tests for the hmm-lab command-line interface."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from hmm_lab.cli import demo_model, main

COIN = {
    "pi": [0.5, 0.5],
    "transition": [[0.9, 0.1], [0.1, 0.9]],
    "emission": [[0.5, 0.5], [0.75, 0.25]],
    "states": ["Fair", "Loaded"],
    "symbols": ["Heads", "Tails"],
}


def run_cli(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class CliTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model_path = self.write_json("coin.json", COIN)

    def write_json(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        return path


class TestDemo(CliTestCase):
    def test_demo_text(self):
        code, out, _ = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("fair coin vs. loaded coin", out)
        self.assertIn("Viterbi path:", out)
        self.assertIn("Baum-Welch", out)

    def test_demo_json(self):
        code, out, _ = run_cli(["demo", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(len(payload["viterbi_path"]), 8)
        self.assertEqual(len(payload["posteriors"]), 8)
        self.assertGreater(
            payload["training"]["final_log_likelihood"],
            payload["training"]["initial_log_likelihood"],
        )

    def test_demo_is_deterministic(self):
        _, first, _ = run_cli(["demo"])
        _, second, _ = run_cli(["demo"])
        self.assertEqual(first, second)


class TestDecodeAndLikelihood(CliTestCase):
    def test_decode_symbol_names(self):
        code, out, _ = run_cli(
            ["decode", "--model", self.model_path, "--obs", "Heads,Heads,Tails"]
        )
        self.assertEqual(code, 0)
        self.assertIn("viterbi path:", out)

    def test_decode_integer_indices_json(self):
        code, out, _ = run_cli(
            ["decode", "--model", self.model_path, "--obs", "0,0,1,0", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        expected_path, _ = demo_model().viterbi([0, 0, 1, 0])
        self.assertEqual(payload["path"], expected_path)
        self.assertEqual(len(payload["path_names"]), 4)

    def test_likelihood_matches_library(self):
        code, out, _ = run_cli(
            ["likelihood", "--model", self.model_path, "--obs", "Heads Tails Heads", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertAlmostEqual(
            payload["log_likelihood"], demo_model().log_likelihood([0, 1, 0])
        )

    def test_likelihood_impossible_sequence_json_null(self):
        model_path = self.write_json(
            "det.json",
            {
                "pi": [1.0, 0.0],
                "transition": [[1.0, 0.0], [0.0, 1.0]],
                "emission": [[1.0, 0.0], [0.0, 1.0]],
            },
        )
        code, out, _ = run_cli(
            ["likelihood", "--model", model_path, "--obs", "1", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIsNone(payload["log_likelihood"])
        self.assertEqual(payload["likelihood"], 0.0)


class TestGenerate(CliTestCase):
    def test_generate_default_model_seeded(self):
        code, out, _ = run_cli(["generate", "--length", "12", "--seed", "42", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        states, obs = demo_model().sample(12, seed=42)
        self.assertEqual(payload["states"], states)
        self.assertEqual(payload["observations"], obs)

    def test_generate_with_model_file_text(self):
        code, out, _ = run_cli(
            ["generate", "--model", self.model_path, "--length", "5", "--seed", "1"]
        )
        self.assertEqual(code, 0)
        self.assertIn("states:", out)
        self.assertIn("observations:", out)


class TestTrain(CliTestCase):
    def test_train_json_and_output_file(self):
        data_path = self.write_json(
            "data.json",
            {"sequences": [["Heads", "Heads", "Tails", "Heads"] * 5, [0, 1, 0, 0] * 5]},
        )
        output_path = os.path.join(self.tmp.name, "trained.json")
        code, out, _ = run_cli(
            [
                "train",
                "--model", self.model_path,
                "--data", data_path,
                "--iterations", "20",
                "--output", output_path,
                "--json",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["sequences"], 2)
        self.assertGreaterEqual(
            payload["final_log_likelihood"], payload["initial_log_likelihood"]
        )
        with open(output_path, encoding="utf-8") as fh:
            trained = json.load(fh)
        self.assertEqual(trained["states"], ["Fair", "Loaded"])
        for row in trained["transition"] + trained["emission"]:
            self.assertAlmostEqual(sum(row), 1.0, places=9)

    def test_train_bare_list_data_text(self):
        data_path = self.write_json("data.json", [[0, 0, 1, 0], [1, 0, 0, 0]])
        code, out, _ = run_cli(
            ["train", "--model", self.model_path, "--data", data_path, "--iterations", "5"]
        )
        self.assertEqual(code, 0)
        self.assertIn("log-likelihood:", out)

    def test_train_single_flat_sequence(self):
        data_path = self.write_json("data.json", [0, 0, 1, 0, 0])
        code, out, _ = run_cli(
            ["train", "--model", self.model_path, "--data", data_path, "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["sequences"], 1)


class TestErrors(CliTestCase):
    def test_no_subcommand_returns_2(self):
        code, out, _ = run_cli([])
        self.assertEqual(code, 2)
        self.assertIn("usage:", out)

    def test_missing_model_file(self):
        code, _, err = run_cli(
            ["decode", "--model", os.path.join(self.tmp.name, "nope.json"), "--obs", "0"]
        )
        self.assertEqual(code, 2)
        self.assertIn("file not found", err)

    def test_invalid_json_model(self):
        path = os.path.join(self.tmp.name, "bad.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        code, _, err = run_cli(["likelihood", "--model", path, "--obs", "0"])
        self.assertEqual(code, 2)
        self.assertIn("invalid JSON", err)

    def test_unknown_symbol(self):
        code, _, err = run_cli(
            ["decode", "--model", self.model_path, "--obs", "Heads,Edge"]
        )
        self.assertEqual(code, 2)
        self.assertIn("unknown observation symbol", err)

    def test_invalid_model_rows(self):
        path = self.write_json(
            "bad-model.json",
            {"pi": [0.5, 0.6], "transition": [[0.5, 0.5]] * 2, "emission": [[0.5, 0.5]] * 2},
        )
        code, _, err = run_cli(["likelihood", "--model", path, "--obs", "0"])
        self.assertEqual(code, 2)
        self.assertIn("must sum to 1", err)


if __name__ == "__main__":
    unittest.main()
