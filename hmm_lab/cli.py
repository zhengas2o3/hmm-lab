"""Command-line interface for hmm-lab.

Subcommands: ``demo``, ``decode``, ``likelihood``, ``train``, ``generate``.

Model files are JSON objects::

    {
      "pi": [0.5, 0.5],
      "transition": [[0.9, 0.1], [0.1, 0.9]],
      "emission": [[0.5, 0.5], [0.75, 0.25]],
      "states": ["Fair", "Loaded"],
      "symbols": ["Heads", "Tails"]
    }

``states`` and ``symbols`` are optional.  Observations on the command line
are comma- or space-separated symbol names (when the model defines
``symbols``) or integer symbol indices, e.g. ``--obs Heads,Heads,Tails``
or ``--obs 0,0,1``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import List, Optional, Sequence

from .core import HMM

__all__ = ["main", "demo_model"]


def demo_model() -> HMM:
    """The built-in fair/loaded coin example used by ``demo``/``generate``."""
    return HMM(
        pi=[0.5, 0.5],
        transition=[[0.9, 0.1], [0.1, 0.9]],
        emission=[[0.5, 0.5], [0.75, 0.25]],
        states=["Fair", "Loaded"],
        symbols=["Heads", "Tails"],
    )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _load_model(path: str) -> HMM:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return HMM.from_dict(data)


def _parse_observations(model: HMM, text: str) -> List[int]:
    tokens = [tok for tok in text.replace(",", " ").split() if tok]
    if not tokens:
        raise ValueError("no observations given")
    return model.encode(tokens)


def _fmt(value: float) -> str:
    if value == float("-inf"):
        return "-inf"
    return f"{value:.6f}"


def _jsonable(value: float):
    """JSON has no -inf; emit null for impossible sequences."""
    return None if value == float("-inf") else value


def _print_model(model: HMM) -> None:
    print("pi:         " + " ".join(f"{p:.4f}" for p in model.pi))
    print("transition:")
    for i, row in enumerate(model.transition):
        print(f"  {model.state_name(i):>10}  " + " ".join(f"{p:.4f}" for p in row))
    print("emission:")
    for i, row in enumerate(model.emission):
        print(f"  {model.state_name(i):>10}  " + " ".join(f"{p:.4f}" for p in row))


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------

def _cmd_demo(args: argparse.Namespace) -> int:
    model = demo_model()
    observations = model.encode(
        ["Heads", "Heads", "Tails", "Heads", "Heads", "Heads", "Tails", "Heads"]
    )
    loglik = model.log_likelihood(observations)
    path, path_logprob = model.viterbi(observations)
    gamma = model.posteriors(observations)
    gen_states, gen_obs = model.sample(12, seed=42)

    # Baum-Welch: generate sequences from the true model, then train a
    # perturbed starting model on them and watch the likelihood climb.
    train_seqs = [model.sample(100, seed=100 + i)[1] for i in range(10)]
    # Note the deliberately asymmetric start: with identical emission rows
    # the two states are indistinguishable and EM stays at the symmetric
    # saddle point forever.
    start = HMM(
        pi=[0.5, 0.5],
        transition=[[0.7, 0.3], [0.3, 0.7]],
        emission=[[0.55, 0.45], [0.65, 0.35]],
        states=model.states,
        symbols=model.symbols,
    )
    trained, history = start.train(train_seqs, max_iter=50, tol=1e-7)

    if args.json:
        payload = {
            "model": model.to_dict(),
            "observations": observations,
            "observation_names": [model.symbol_name(o) for o in observations],
            "log_likelihood": loglik,
            "viterbi_path": path,
            "viterbi_path_names": [model.state_name(s) for s in path],
            "viterbi_log_probability": path_logprob,
            "posteriors": gamma,
            "generated": {
                "seed": 42,
                "states": gen_states,
                "state_names": [model.state_name(s) for s in gen_states],
                "observations": gen_obs,
                "observation_names": [model.symbol_name(o) for o in gen_obs],
            },
            "training": {
                "sequences": len(train_seqs),
                "sequence_length": len(train_seqs[0]),
                "iterations": len(history) - 1,
                "initial_log_likelihood": history[0],
                "final_log_likelihood": history[-1],
                "trained_model": trained.to_dict(),
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("hmm-lab demo: fair coin vs. loaded coin")
    print("=" * 44)
    print("States:  Fair, Loaded      Symbols: Heads, Tails")
    _print_model(model)
    print()
    print("Observations: " + " ".join(model.symbol_name(o) for o in observations))
    print(f"Log-likelihood log P(obs): {_fmt(loglik)}")
    print(
        "Viterbi path: "
        + " -> ".join(model.state_name(s) for s in path)
        + f"   (log P(path, obs) = {_fmt(path_logprob)})"
    )
    print("Posterior P(state | obs):")
    print("  t  obs     " + "  ".join(f"{model.state_name(i):>7}" for i in range(model.n_states)))
    for t, (obs, row) in enumerate(zip(observations, gamma)):
        print(
            f"  {t}  {model.symbol_name(obs):<7} "
            + "  ".join(f"{p:7.4f}" for p in row)
        )
    print()
    print("Generated sequence (length 12, seed 42):")
    print("  states:       " + " ".join(model.state_name(s) for s in gen_states))
    print("  observations: " + " ".join(model.symbol_name(o) for o in gen_obs))
    print()
    print(
        f"Baum-Welch on 10 generated sequences of length 100 "
        f"(seeds 100-109), {len(history) - 1} iterations:"
    )
    print(f"  log-likelihood: {_fmt(history[0])} -> {_fmt(history[-1])}")
    print("  trained model:")
    _print_model(trained)
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    model = _load_model(args.model)
    observations = _parse_observations(model, args.obs)
    path, logprob = model.viterbi(observations)
    loglik = model.log_likelihood(observations)
    if args.json:
        print(
            json.dumps(
                {
                    "observations": observations,
                    "path": path,
                    "path_names": [model.state_name(s) for s in path],
                    "log_probability": _jsonable(logprob),
                    "log_likelihood": _jsonable(loglik),
                },
                indent=2,
            )
        )
    else:
        print("observations: " + " ".join(model.symbol_name(o) for o in observations))
        print("viterbi path: " + " -> ".join(model.state_name(s) for s in path))
        print(f"log P(path, obs): {_fmt(logprob)}")
        print(f"log P(obs):       {_fmt(loglik)}")
    return 0


def _cmd_likelihood(args: argparse.Namespace) -> int:
    model = _load_model(args.model)
    observations = _parse_observations(model, args.obs)
    loglik = model.log_likelihood(observations)
    if args.json:
        print(
            json.dumps(
                {
                    "observations": observations,
                    "log_likelihood": _jsonable(loglik),
                    "likelihood": 0.0 if loglik == float("-inf") else math.exp(loglik),
                },
                indent=2,
            )
        )
    else:
        print("observations: " + " ".join(model.symbol_name(o) for o in observations))
        print(f"log P(obs): {_fmt(loglik)}")
        if loglik != float("-inf"):
            print(f"P(obs):     {math.exp(loglik):.6g}")
    return 0


def _load_sequences(model: HMM, path: str) -> List[List[int]]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        if "sequences" not in data:
            raise ValueError('training data object must contain a "sequences" key')
        data = data["sequences"]
    if not isinstance(data, list) or not data:
        raise ValueError("training data must be a non-empty JSON list")
    # A flat list is a single sequence; a list of lists is many sequences.
    if not isinstance(data[0], list):
        data = [data]
    sequences = []
    for seq in data:
        if not isinstance(seq, list) or not seq:
            raise ValueError("each training sequence must be a non-empty list")
        sequences.append(model.encode(seq))
    return sequences


def _cmd_train(args: argparse.Namespace) -> int:
    model = _load_model(args.model)
    sequences = _load_sequences(model, args.data)
    trained, history = model.train(
        sequences,
        max_iter=args.iterations,
        tol=args.tol,
        smoothing=args.smoothing,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(trained.to_dict(), fh, indent=2)
            fh.write("\n")
    if args.json:
        print(
            json.dumps(
                {
                    "sequences": len(sequences),
                    "total_observations": sum(len(s) for s in sequences),
                    "iterations": len(history) - 1,
                    "initial_log_likelihood": history[0],
                    "final_log_likelihood": history[-1],
                    "log_likelihood_history": history,
                    "model": trained.to_dict(),
                },
                indent=2,
            )
        )
    else:
        print(
            f"trained on {len(sequences)} sequence(s), "
            f"{sum(len(s) for s in sequences)} observations, "
            f"{len(history) - 1} EM iteration(s)"
        )
        print(f"log-likelihood: {_fmt(history[0])} -> {_fmt(history[-1])}")
        _print_model(trained)
        if args.output:
            print(f"trained model written to {args.output}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    model = _load_model(args.model) if args.model else demo_model()
    states, observations = model.sample(args.length, seed=args.seed)
    if args.json:
        print(
            json.dumps(
                {
                    "seed": args.seed,
                    "length": args.length,
                    "states": states,
                    "state_names": [model.state_name(s) for s in states],
                    "observations": observations,
                    "observation_names": [model.symbol_name(o) for o in observations],
                },
                indent=2,
            )
        )
    else:
        print("states:       " + " ".join(model.state_name(s) for s in states))
        print("observations: " + " ".join(model.symbol_name(o) for o in observations))
    return 0


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hmm-lab",
        description=(
            "Hidden Markov Model toolkit: scaled forward-backward, "
            "Viterbi decoding, Baum-Welch training and sampling. "
            "Pure Python standard library, zero dependencies."
        ),
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_demo = sub.add_parser("demo", help="run the built-in fair/loaded coin demo")
    p_demo.add_argument("--json", action="store_true", help="emit JSON")
    p_demo.set_defaults(func=_cmd_demo)

    p_decode = sub.add_parser("decode", help="Viterbi-decode an observation sequence")
    p_decode.add_argument("--model", required=True, help="model JSON file")
    p_decode.add_argument(
        "--obs",
        required=True,
        help="comma/space-separated observations (symbol names or indices)",
    )
    p_decode.add_argument("--json", action="store_true", help="emit JSON")
    p_decode.set_defaults(func=_cmd_decode)

    p_like = sub.add_parser("likelihood", help="log-likelihood of an observation sequence")
    p_like.add_argument("--model", required=True, help="model JSON file")
    p_like.add_argument(
        "--obs",
        required=True,
        help="comma/space-separated observations (symbol names or indices)",
    )
    p_like.add_argument("--json", action="store_true", help="emit JSON")
    p_like.set_defaults(func=_cmd_likelihood)

    p_train = sub.add_parser("train", help="Baum-Welch EM training")
    p_train.add_argument("--model", required=True, help="initial model JSON file")
    p_train.add_argument(
        "--data",
        required=True,
        help='training data JSON: {"sequences": [[...], ...]} or a bare list',
    )
    p_train.add_argument("--iterations", type=int, default=100, help="max EM iterations (default 100)")
    p_train.add_argument("--tol", type=float, default=1e-6, help="convergence tolerance (default 1e-6)")
    p_train.add_argument(
        "--smoothing",
        type=float,
        default=0.0,
        help="pseudocount added to expected counts (default 0)",
    )
    p_train.add_argument("--output", help="write the trained model JSON to this file")
    p_train.add_argument("--json", action="store_true", help="emit JSON")
    p_train.set_defaults(func=_cmd_train)

    p_gen = sub.add_parser("generate", help="sample states and observations from a model")
    p_gen.add_argument(
        "--model",
        help="model JSON file (default: the built-in fair/loaded coin model)",
    )
    p_gen.add_argument("--length", type=int, default=20, help="sequence length (default 20)")
    p_gen.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    p_gen.add_argument("--json", action="store_true", help="emit JSON")
    p_gen.set_defaults(func=_cmd_generate)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as exc:
        print(f"error: invalid JSON: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
