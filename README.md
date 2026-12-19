# hmm-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](#installation)

A Hidden Markov Model (HMM) toolkit in **pure Python** — scaled
forward–backward inference, log-space Viterbi decoding, Baum–Welch (EM)
training and seeded sampling, with **zero third-party dependencies**.

Hidden Markov Models describe a system that moves between unobserved
("hidden") states while emitting observable symbols — a coin that is
secretly swapped between fair and loaded, a machine drifting between
operating regimes, a sequence of measurements from a patient whose
underlying condition changes over time. hmm-lab implements the three
classic HMM problems (evaluation, decoding, learning) in a small,
readable codebase you can drop into any project, notebook or teaching
material without installing a scientific stack.

## Features

- **Scaled forward algorithm** — log-likelihood `log P(observations)`
  without underflow, even for sequences thousands of steps long.
- **Forward–backward posteriors** — `gamma[t][i] = P(state_t = i | obs)`
  and pairwise `xi[t][i][j] = P(state_t = i, state_{t+1} = j | obs)`.
- **Viterbi decoding** in log space, with deterministic tie-breaking and
  graceful `-inf` handling for impossible sequences.
- **Baum–Welch (EM) training** from one or many observation sequences,
  with convergence tolerance, optional pseudocount smoothing, and a
  log-likelihood history that is non-decreasing (the EM guarantee).
- **Seeded sampling** of state/observation sequences, reproducible
  across runs.
- **Strict validation** — row-stochastic `pi` / transition / emission,
  consistent dimensions, nonnegative finite entries; invalid models
  raise `ValueError` with a message naming the offending row.
- **Named states and symbols** — encode `"Heads"` / `"Tails"` directly,
  or work with integer symbol indices.
- **CLI** with `demo`, `decode`, `likelihood`, `train` and `generate`
  subcommands, JSON model files, and `--json` output for scripting.
- **Verified against brute force** — the test suite enumerates every
  state path for small sequences and checks that the forward
  log-likelihood, Viterbi optimum and posteriors match exactly.

## Installation

Requires Python 3.9 or newer. There are no dependencies.

```bash
git clone https://github.com/zhengas2o3/hmm-lab.git
cd hmm-lab
pip install .
```

Or simply copy the `hmm_lab/` package into your project — it only uses
the standard library.

## Quickstart

### Command line

Run the built-in fair/loaded coin demo (deterministic):

```console
$ hmm-lab demo
hmm-lab demo: fair coin vs. loaded coin
============================================
States:  Fair, Loaded      Symbols: Heads, Tails
pi:         0.5000 0.5000
transition:
        Fair  0.9000 0.1000
      Loaded  0.1000 0.9000
emission:
        Fair  0.5000 0.5000
      Loaded  0.7500 0.2500

Observations: Heads Heads Tails Heads Heads Heads Tails Heads
Log-likelihood log P(obs): -4.903896
Viterbi path: Loaded -> Loaded -> Loaded -> Loaded -> Loaded -> Loaded -> Loaded -> Loaded   (log P(path, obs) = -5.929352)
Posterior P(state | obs):
  t  obs        Fair   Loaded
  0  Heads    0.3350   0.6650
  1  Heads    0.3375   0.6625
  2  Tails    0.3761   0.6239
  3  Heads    0.3314   0.6686
  4  Heads    0.3228   0.6772
  5  Heads    0.3485   0.6515
  6  Tails    0.4140   0.5860
  7  Heads    0.3952   0.6048

Generated sequence (length 12, seed 42):
  states:       Loaded Loaded Loaded Loaded Loaded Loaded Fair Fair Fair Fair Fair Fair
  observations: Heads Heads Heads Heads Heads Heads Heads Tails Tails Heads Tails Heads

Baum-Welch on 10 generated sequences of length 100 (seeds 100-109), 50 iterations:
  log-likelihood: -661.112543 -> -658.388847
  trained model:
pi:         0.9761 0.0239
transition:
        Fair  0.7261 0.2739
      Loaded  0.2511 0.7489
emission:
        Fair  0.5088 0.4912
      Loaded  0.7435 0.2565
```

Note how Baum–Welch recovers emission rows close to the truth
(Fair ≈ 0.51/0.49, Loaded ≈ 0.74/0.26) from unlabelled data alone.

Decode or score your own sequences against a model file
(see [`examples/coin.json`](examples/coin.json)):

```console
$ hmm-lab decode --model examples/coin.json --obs Heads,Heads,Tails,Heads,Heads
observations: Heads Heads Tails Heads Heads
viterbi path: Loaded -> Loaded -> Loaded -> Loaded -> Loaded
log P(path, obs): -3.651612
log P(obs):       -2.912322

$ hmm-lab generate --length 12 --seed 42
states:       Loaded Loaded Loaded Loaded Loaded Loaded Fair Fair Fair Fair Fair Fair
observations: Heads Heads Heads Heads Heads Heads Heads Tails Tails Heads Tails Heads

$ hmm-lab train --model examples/coin.json --data examples/sequences.json --iterations 20
trained on 3 sequence(s), 26 observations, 20 EM iteration(s)
log-likelihood: -16.922103 -> -16.769917
pi:         0.3976 0.6024
transition:
        Fair  0.9356 0.0644
      Loaded  0.0763 0.9237
emission:
        Fair  0.6146 0.3854
      Loaded  0.6863 0.3137
```

Every subcommand also accepts `--json` for machine-readable output, and
`python -m hmm_lab ...` works as an alias for `hmm-lab ...`.

### Python API

```python
from hmm_lab import HMM

model = HMM(
    pi=[0.5, 0.5],
    transition=[[0.9, 0.1], [0.1, 0.9]],      # A[i][j] = P(j | i)
    emission=[[0.5, 0.5], [0.75, 0.25]],      # B[i][k] = P(symbol k | i)
    states=["Fair", "Loaded"],
    symbols=["Heads", "Tails"],
)

obs = model.encode(["Heads", "Heads", "Tails", "Heads"])   # [0, 0, 1, 0]
print(model.log_likelihood(obs))                            # -2.466598705150084

path, logprob = model.viterbi(obs)
print(path, [model.state_name(s) for s in path])            # [1, 1, 1, 1] ['Loaded', ...]

gamma, xi, loglik = model.forward_backward(obs)
print(gamma[-1])        # P(state | obs) at the last step: [0.423..., 0.577...]

states, generated = model.sample(12, seed=42)               # deterministic

start = HMM.random(2, 2, seed=0)                            # random EM start
_, train_obs = model.sample(500, seed=7)
trained, history = start.train(train_obs, max_iter=50)      # Baum-Welch
print(history[0], history[-1])                              # likelihood climbs
print(trained.emission)   # ~[[0.747, 0.253], [0.454, 0.546]] -- labels swapped!
```

That last line is a genuine HMM lesson: state labels are unidentifiable
from unlabelled data, so EM may recover the same model with the states
permuted. Compare trained models by likelihood, not by label.

## Model file format

Models are JSON objects. `states` and `symbols` are optional; when
present, observations may be given as symbol names anywhere integers
are accepted.

```json
{
  "pi": [0.5, 0.5],
  "transition": [[0.9, 0.1], [0.1, 0.9]],
  "emission": [[0.5, 0.5], [0.75, 0.25]],
  "states": ["Fair", "Loaded"],
  "symbols": ["Heads", "Tails"]
}
```

- `pi[i]` — probability of starting in state `i`.
- `transition[i][j]` — probability of moving from state `i` to state `j`.
- `emission[i][k]` — probability of emitting symbol `k` in state `i`.

Every row must be nonnegative and sum to 1. Training data for
`hmm-lab train` is `{"sequences": [[...], [...]]}` (symbol names or
integer indices), a bare list of sequences, or one flat sequence.

## How it works

- **Scaling.** The forward recursion normalises the forward vector at
  every step and records the normalising constants ("scales"). Their
  product is the likelihood, so the log-likelihood is the sum of the
  log scales. The backward recursion divides out the same scales, which
  makes `alpha[t][i] * beta[t][i]` exactly the posterior `gamma[t][i]`.
  Nothing underflows, however long the sequence.
- **Viterbi** runs entirely in log space; zero probabilities become
  `-inf` and simply rule paths out.
- **Baum–Welch** alternates the E-step (expected state/transition
  counts from `gamma`/`xi`, summed over all training sequences) with
  the M-step (row-wise renormalisation). Optional `smoothing` adds a
  pseudocount to every expected count, keeping re-estimated
  probabilities away from zero. One practical warning: start EM from an
  *asymmetric* model — if two states begin identical, they stay
  identical forever (a symmetric saddle point). `HMM.random(...)` is a
  convenient asymmetric start.
- **Impossible sequences** (probability zero under the model) return a
  `-inf` log-likelihood and a deterministic Viterbi path; posteriors and
  EM raise `ValueError`, since conditioning on a zero-probability event
  is undefined.

## Project structure

```
hmm-lab/
├── hmm_lab/
│   ├── __init__.py      # public API: HMM
│   ├── __main__.py      # python -m hmm_lab
│   ├── core.py          # HMM: forward/backward, Viterbi, Baum-Welch, sampling
│   └── cli.py           # demo / decode / likelihood / train / generate
├── examples/
│   ├── coin.json        # fair/loaded coin model
│   └── sequences.json   # example training data
├── tests/
│   ├── test_core.py     # incl. brute-force path-enumeration checks
│   └── test_cli.py
├── pyproject.toml
├── LICENSE
└── README.md
```

## Running the tests

```bash
python3 -m unittest discover -s tests
```

85 tests, standard library only. Inference is cross-checked against
brute-force enumeration over all state paths; Baum–Welch is checked for
a non-decreasing log-likelihood history on seeded synthetic data.

## Roadmap

- [ ] Continuous (Gaussian) emissions
- [ ] Posterior (max-marginal) decoding as an alternative to Viterbi
- [ ] Multiple random restarts for Baum–Welch, keeping the best likelihood
- [ ] Model selection helpers (BIC/AIC over the number of states)
- [ ] Streaming / online EM for very long sequences

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Ruizhao Zheng.
