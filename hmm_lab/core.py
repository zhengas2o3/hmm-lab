"""Core Hidden Markov Model implementation.

Pure Python standard library, zero third-party dependencies.

Conventions
-----------
* ``pi``         -- initial state distribution, length ``N``.
* ``transition`` -- ``A[i][j] = P(state_{t+1}=j | state_t=i)``, ``N x N``.
* ``emission``   -- ``B[i][k] = P(observation=k | state=i)``, ``N x M``.
* Observations are discrete symbols encoded as integers in ``range(M)``.

Numerical approach
------------------
The forward/backward recursions use per-step scaling (Rabiner-style):
at each time step the forward vector is normalised to sum to one and the
normalising constant ("scale") is recorded.  The product of the scales is
the observation likelihood, so the log-likelihood is the sum of the log
scales.  This keeps every intermediate quantity in a comfortable range
even for sequences thousands of steps long, where the unscaled recursions
would underflow to zero.  Viterbi decoding is done entirely in log space.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["HMM"]

# Tolerance for checking that a probability vector / matrix row sums to 1.
_SUM_TOL = 1e-6

_NEG_INF = float("-inf")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_probability_vector(values, name: str) -> List[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of numbers")
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty")
    out: List[float] = []
    for v in values:
        if not _is_number(v):
            raise ValueError(f"{name} entries must be numbers, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name} entries must be finite, got {v!r}")
        if fv < 0.0:
            raise ValueError(f"{name} entries must be nonnegative, got {v!r}")
        out.append(fv)
    total = math.fsum(out)
    if abs(total - 1.0) > _SUM_TOL:
        raise ValueError(f"{name} must sum to 1, got {total!r}")
    return out


def _validate_probability_matrix(rows, name: str, n_rows: int) -> List[List[float]]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValueError(f"{name} must be a sequence of rows")
    if len(rows) != n_rows:
        raise ValueError(
            f"{name} must have {n_rows} rows (one per state), got {len(rows)}"
        )
    out = [
        _validate_probability_vector(row, f"{name}[{i}]")
        for i, row in enumerate(rows)
    ]
    width = len(out[0])
    for i, row in enumerate(out):
        if len(row) != width:
            raise ValueError(
                f"{name} rows must all have the same length; "
                f"{name}[0] has {width} entries but {name}[{i}] has {len(row)}"
            )
    return out


def _validate_names(names, expected: int, name: str) -> Optional[List[str]]:
    if names is None:
        return None
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise ValueError(f"{name} must be a sequence of strings")
    if len(names) != expected:
        raise ValueError(f"{name} must have {expected} entries, got {len(names)}")
    out = []
    for entry in names:
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"{name} entries must be non-empty strings")
        out.append(entry)
    if len(set(out)) != len(out):
        raise ValueError(f"{name} entries must be unique")
    return out


def _log(p: float) -> float:
    return math.log(p) if p > 0.0 else _NEG_INF


def _draw(rng: random.Random, probs: Sequence[float]) -> int:
    """Draw an index from a categorical distribution."""
    r = rng.random()
    cumulative = 0.0
    for i, p in enumerate(probs):
        cumulative += p
        if r < cumulative:
            return i
    # Guard against floating-point round-off at the tail.
    for i in range(len(probs) - 1, -1, -1):
        if probs[i] > 0.0:
            return i
    raise ValueError("cannot sample from an all-zero distribution")


class HMM:
    """A discrete-observation Hidden Markov Model.

    Parameters
    ----------
    pi:
        Initial state distribution, length ``N``; must be nonnegative and
        sum to 1.
    transition:
        ``N x N`` row-stochastic transition matrix ``A``.
    emission:
        ``N x M`` row-stochastic emission matrix ``B``.
    states:
        Optional list of ``N`` unique state names (for display / CLI input).
    symbols:
        Optional list of ``M`` unique observation symbol names.

    Raises
    ------
    ValueError
        If dimensions are inconsistent, any entry is negative or
        non-finite, or any row does not sum to 1 (within ``1e-6``).
    """

    def __init__(
        self,
        pi: Sequence[float],
        transition: Sequence[Sequence[float]],
        emission: Sequence[Sequence[float]],
        states: Optional[Sequence[str]] = None,
        symbols: Optional[Sequence[str]] = None,
    ) -> None:
        self.pi = _validate_probability_vector(pi, "pi")
        self.n_states = len(self.pi)
        self.transition = _validate_probability_matrix(
            transition, "transition", self.n_states
        )
        if len(self.transition[0]) != self.n_states:
            raise ValueError(
                f"transition must be square ({self.n_states}x{self.n_states}), "
                f"got {self.n_states}x{len(self.transition[0])}"
            )
        self.emission = _validate_probability_matrix(
            emission, "emission", self.n_states
        )
        self.n_symbols = len(self.emission[0])
        self.states = _validate_names(states, self.n_states, "states")
        self.symbols = _validate_names(symbols, self.n_symbols, "symbols")

    # -- aliases familiar from the literature -----------------------------
    @property
    def A(self) -> List[List[float]]:
        return self.transition

    @property
    def B(self) -> List[List[float]]:
        return self.emission

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"HMM(n_states={self.n_states}, n_symbols={self.n_symbols}, "
            f"states={self.states!r}, symbols={self.symbols!r})"
        )

    # -- construction helpers ---------------------------------------------
    @classmethod
    def random(
        cls,
        n_states: int,
        n_symbols: int,
        seed: Optional[int] = None,
        states: Optional[Sequence[str]] = None,
        symbols: Optional[Sequence[str]] = None,
    ) -> "HMM":
        """Create a random row-stochastic model (useful as an EM start)."""
        if not isinstance(n_states, int) or isinstance(n_states, bool) or n_states < 1:
            raise ValueError("n_states must be a positive integer")
        if not isinstance(n_symbols, int) or isinstance(n_symbols, bool) or n_symbols < 1:
            raise ValueError("n_symbols must be a positive integer")
        rng = random.Random(seed)

        def random_row(width: int) -> List[float]:
            # +0.05 keeps every entry comfortably away from zero.
            raw = [rng.random() + 0.05 for _ in range(width)]
            total = math.fsum(raw)
            return [v / total for v in raw]

        return cls(
            pi=random_row(n_states),
            transition=[random_row(n_states) for _ in range(n_states)],
            emission=[random_row(n_symbols) for _ in range(n_states)],
            states=states,
            symbols=symbols,
        )

    def to_dict(self) -> Dict:
        """Serialise to the documented JSON-friendly dict format."""
        data: Dict = {
            "pi": list(self.pi),
            "transition": [list(row) for row in self.transition],
            "emission": [list(row) for row in self.emission],
        }
        if self.states is not None:
            data["states"] = list(self.states)
        if self.symbols is not None:
            data["symbols"] = list(self.symbols)
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "HMM":
        """Build a model from :meth:`to_dict` format.

        ``A``/``B``/``initial`` are accepted as aliases for
        ``transition``/``emission``/``pi``.
        """
        if not isinstance(data, dict):
            raise ValueError("model data must be a JSON object (dict)")
        pi = data.get("pi", data.get("initial"))
        transition = data.get("transition", data.get("A"))
        emission = data.get("emission", data.get("B"))
        missing = [
            name
            for name, value in (
                ("pi", pi),
                ("transition", transition),
                ("emission", emission),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                "model data is missing required key(s): " + ", ".join(missing)
            )
        return cls(
            pi=pi,
            transition=transition,
            emission=emission,
            states=data.get("states"),
            symbols=data.get("symbols"),
        )

    # -- observation handling ---------------------------------------------
    def _validate_observations(self, observations) -> List[int]:
        if isinstance(observations, (str, bytes)) or not isinstance(
            observations, Iterable
        ):
            raise ValueError("observations must be a sequence of integer symbols")
        obs = list(observations)
        if not obs:
            raise ValueError("observations must not be empty")
        for o in obs:
            if not isinstance(o, int) or isinstance(o, bool):
                raise ValueError(
                    f"observations must be integers, got {o!r}; "
                    "use encode() to map symbol names to integers"
                )
            if o < 0 or o >= self.n_symbols:
                raise ValueError(
                    f"observation {o} is out of range for "
                    f"{self.n_symbols} symbols (0..{self.n_symbols - 1})"
                )
        return obs

    def encode(self, tokens: Sequence) -> List[int]:
        """Map symbol names (or integer strings / ints) to symbol indices."""
        out: List[int] = []
        for token in tokens:
            if isinstance(token, int) and not isinstance(token, bool):
                out.append(token)
            elif isinstance(token, str):
                text = token.strip()
                if self.symbols is not None and text in self.symbols:
                    out.append(self.symbols.index(text))
                else:
                    try:
                        out.append(int(text))
                    except ValueError:
                        known = (
                            f"; known symbols: {', '.join(self.symbols)}"
                            if self.symbols
                            else ""
                        )
                        raise ValueError(
                            f"unknown observation symbol {token!r}{known}"
                        ) from None
            else:
                raise ValueError(f"cannot encode observation token {token!r}")
        return self._validate_observations(out)

    def state_name(self, index: int) -> str:
        return self.states[index] if self.states else str(index)

    def symbol_name(self, index: int) -> str:
        return self.symbols[index] if self.symbols else str(index)

    # -- forward / backward ------------------------------------------------
    def forward(
        self, observations: Sequence[int]
    ) -> Tuple[List[List[float]], List[float], float]:
        """Scaled forward pass.

        Returns ``(alpha, scales, log_likelihood)`` where ``alpha[t]`` is
        the forward vector at time ``t`` normalised to sum to 1,
        ``scales[t]`` is the normalising constant at time ``t`` (the
        product of all scales is the likelihood), and ``log_likelihood``
        is ``log P(observations)`` -- ``-inf`` if the sequence has zero
        probability under the model.
        """
        obs = self._validate_observations(observations)
        n = self.n_states
        alpha: List[List[float]] = []
        scales: List[float] = []

        first = [self.pi[i] * self.emission[i][obs[0]] for i in range(n)]
        scale = math.fsum(first)
        scales.append(scale)
        if scale == 0.0:
            alpha.append([0.0] * n)
            for _ in obs[1:]:
                alpha.append([0.0] * n)
                scales.append(0.0)
            return alpha, scales, _NEG_INF
        alpha.append([v / scale for v in first])

        log_likelihood = math.log(scale)
        for t in range(1, len(obs)):
            prev = alpha[t - 1]
            row = []
            for j in range(n):
                incoming = math.fsum(
                    prev[i] * self.transition[i][j] for i in range(n)
                )
                row.append(incoming * self.emission[j][obs[t]])
            scale = math.fsum(row)
            scales.append(scale)
            if scale == 0.0:
                alpha.append([0.0] * n)
                for _ in range(t + 1, len(obs)):
                    alpha.append([0.0] * n)
                    scales.append(0.0)
                return alpha, scales, _NEG_INF
            alpha.append([v / scale for v in row])
            log_likelihood += math.log(scale)
        return alpha, scales, log_likelihood

    def log_likelihood(self, observations: Sequence[int]) -> float:
        """``log P(observations | model)``; ``-inf`` if impossible."""
        return self.forward(observations)[2]

    def likelihood(self, observations: Sequence[int]) -> float:
        """``P(observations | model)`` (may underflow for long sequences;
        prefer :meth:`log_likelihood`)."""
        loglik = self.log_likelihood(observations)
        return 0.0 if loglik == _NEG_INF else math.exp(loglik)

    def backward(
        self, observations: Sequence[int], scales: Optional[Sequence[float]] = None
    ) -> List[List[float]]:
        """Scaled backward pass, consistent with :meth:`forward` scaling.

        ``beta[t][i]`` is proportional to ``P(obs[t+1:] | state_t=i)`` with
        the same scale factors divided out, so that
        ``alpha[t][i] * beta[t][i]`` is exactly the posterior
        ``P(state_t=i | observations)``.

        Raises ``ValueError`` if the sequence has zero probability (the
        scaled recursion is then undefined).
        """
        obs = self._validate_observations(observations)
        if scales is None:
            _, scales, loglik = self.forward(obs)
        else:
            loglik = _NEG_INF if any(s == 0.0 for s in scales) else 0.0
        if loglik == _NEG_INF or any(s == 0.0 for s in scales):
            raise ValueError(
                "observation sequence has zero probability under this model; "
                "backward probabilities are undefined"
            )
        n = self.n_states
        t_len = len(obs)
        beta: List[List[float]] = [[0.0] * n for _ in range(t_len)]
        beta[t_len - 1] = [1.0] * n
        for t in range(t_len - 2, -1, -1):
            nxt = beta[t + 1]
            emit_next = [self.emission[j][obs[t + 1]] * nxt[j] for j in range(n)]
            for i in range(n):
                beta[t][i] = (
                    math.fsum(self.transition[i][j] * emit_next[j] for j in range(n))
                    / scales[t + 1]
                )
        return beta

    def forward_backward(
        self, observations: Sequence[int]
    ) -> Tuple[List[List[float]], List[List[List[float]]], float]:
        """Posterior state probabilities.

        Returns ``(gamma, xi, log_likelihood)`` where ``gamma[t][i]`` is
        ``P(state_t=i | observations)`` and ``xi[t][i][j]`` is
        ``P(state_t=i, state_{t+1}=j | observations)`` for
        ``t = 0 .. T-2``.

        Raises ``ValueError`` if the sequence has zero probability.
        """
        obs = self._validate_observations(observations)
        alpha, scales, loglik = self.forward(obs)
        if loglik == _NEG_INF:
            raise ValueError(
                "observation sequence has zero probability under this model; "
                "posteriors are undefined"
            )
        beta = self.backward(obs, scales)
        n = self.n_states
        t_len = len(obs)

        gamma: List[List[float]] = []
        for t in range(t_len):
            row = [alpha[t][i] * beta[t][i] for i in range(n)]
            total = math.fsum(row)
            gamma.append([v / total for v in row])

        xi: List[List[List[float]]] = []
        for t in range(t_len - 1):
            mat = [
                [
                    alpha[t][i]
                    * self.transition[i][j]
                    * self.emission[j][obs[t + 1]]
                    * beta[t + 1][j]
                    / scales[t + 1]
                    for j in range(n)
                ]
                for i in range(n)
            ]
            total = math.fsum(math.fsum(row) for row in mat)
            xi.append([[v / total for v in row] for row in mat])
        return gamma, xi, loglik

    def posteriors(self, observations: Sequence[int]) -> List[List[float]]:
        """``gamma[t][i] = P(state_t=i | observations)``."""
        return self.forward_backward(observations)[0]

    # -- Viterbi ------------------------------------------------------------
    def viterbi(
        self, observations: Sequence[int]
    ) -> Tuple[List[int], float]:
        """Most likely state path (log-space Viterbi decoding).

        Returns ``(path, log_probability)`` where ``log_probability`` is
        ``log P(path, observations)``.  If every path has probability
        zero, a deterministic path is still returned with log probability
        ``-inf``.  Ties are broken in favour of the lowest state index.
        """
        obs = self._validate_observations(observations)
        n = self.n_states
        log_pi = [_log(p) for p in self.pi]
        log_a = [[_log(p) for p in row] for row in self.transition]
        log_b = [[_log(p) for p in row] for row in self.emission]

        delta = [log_pi[i] + log_b[i][obs[0]] for i in range(n)]
        backpointers: List[List[int]] = []
        for t in range(1, len(obs)):
            new_delta = [_NEG_INF] * n
            psi = [0] * n
            for j in range(n):
                best_i = 0
                best_val = _NEG_INF
                for i in range(n):
                    val = delta[i] + log_a[i][j]
                    if val > best_val:
                        best_val = val
                        best_i = i
                psi[j] = best_i
                new_delta[j] = best_val + log_b[j][obs[t]]
            backpointers.append(psi)
            delta = new_delta

        last = 0
        best = _NEG_INF
        for i in range(n):
            if delta[i] > best:
                best = delta[i]
                last = i
        path = [last]
        for psi in reversed(backpointers):
            path.append(psi[path[-1]])
        path.reverse()
        return path, best

    # -- sampling -------------------------------------------------------------
    def sample(
        self, length: int, seed: Optional[int] = None
    ) -> Tuple[List[int], List[int]]:
        """Generate ``(states, observations)`` of the given length.

        Deterministic for a fixed ``seed``.
        """
        if not isinstance(length, int) or isinstance(length, bool) or length < 1:
            raise ValueError("length must be a positive integer")
        rng = random.Random(seed)
        states: List[int] = []
        observations: List[int] = []
        state = _draw(rng, self.pi)
        for t in range(length):
            if t > 0:
                state = _draw(rng, self.transition[state])
            states.append(state)
            observations.append(_draw(rng, self.emission[state]))
        return states, observations

    # ``generate`` reads better at some call sites.
    generate = sample

    # -- Baum-Welch (EM) -------------------------------------------------------
    def train(
        self,
        sequences: Sequence[Sequence[int]],
        max_iter: int = 100,
        tol: float = 1e-6,
        smoothing: float = 0.0,
    ) -> Tuple["HMM", List[float]]:
        """Baum-Welch EM training; returns ``(trained_model, history)``.

        ``sequences`` is one observation sequence or a list of them; a
        flat list of ints is treated as a single sequence.  ``history``
        holds the total log-likelihood of the training data before
        training and after each EM iteration, so ``len(history)`` is
        ``iterations_run + 1``.  With ``smoothing=0`` the history is
        non-decreasing (the EM guarantee, up to floating-point noise);
        training stops early when the improvement drops below ``tol``.

        ``smoothing`` adds that pseudocount to every expected count before
        renormalising (a symmetric Dirichlet prior), which keeps
        re-estimated probabilities away from zero.  A state that is never
        visited keeps its previous transition/emission rows when
        ``smoothing=0``.

        The original model is not modified.  Raises ``ValueError`` if any
        training sequence has zero probability under the current model
        (posteriors, and hence EM, are then undefined).
        """
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 0:
            raise ValueError("max_iter must be a nonnegative integer")
        if not _is_number(tol) or tol < 0:
            raise ValueError("tol must be a nonnegative number")
        if not _is_number(smoothing) or smoothing < 0:
            raise ValueError("smoothing must be a nonnegative number")

        seqs = self._normalise_sequences(sequences)
        current = HMM(
            list(self.pi),
            [list(row) for row in self.transition],
            [list(row) for row in self.emission],
            states=self.states,
            symbols=self.symbols,
        )
        history = [current._total_log_likelihood(seqs)]
        if history[0] == _NEG_INF:
            raise ValueError(
                "a training sequence has zero probability under the initial "
                "model; Baum-Welch cannot start (check for zero entries in "
                "pi/transition/emission)"
            )

        for _ in range(max_iter):
            current = current._em_step(seqs, float(smoothing))
            new_loglik = current._total_log_likelihood(seqs)
            history.append(new_loglik)
            if new_loglik - history[-2] < tol:
                break
        return current, history

    # Familiar name from the literature.
    baum_welch = train

    def _normalise_sequences(self, sequences) -> List[List[int]]:
        if isinstance(sequences, (str, bytes)) or not isinstance(
            sequences, Iterable
        ):
            raise ValueError("sequences must be a sequence or list of sequences")
        items = list(sequences)
        if not items:
            raise ValueError("at least one training sequence is required")
        if all(isinstance(o, int) and not isinstance(o, bool) for o in items):
            return [self._validate_observations(items)]
        return [self._validate_observations(seq) for seq in items]

    def _total_log_likelihood(self, seqs: List[List[int]]) -> float:
        total = 0.0
        for seq in seqs:
            loglik = self.log_likelihood(seq)
            if loglik == _NEG_INF:
                return _NEG_INF
            total += loglik
        return total

    def _em_step(self, seqs: List[List[int]], smoothing: float) -> "HMM":
        n, m = self.n_states, self.n_symbols
        pi_counts = [smoothing] * n
        a_counts = [[smoothing] * n for _ in range(n)]
        b_counts = [[smoothing] * m for _ in range(n)]

        for seq in seqs:
            gamma, xi, _ = self.forward_backward(seq)
            for i in range(n):
                pi_counts[i] += gamma[0][i]
            for t, mat in enumerate(xi):
                for i in range(n):
                    row = mat[i]
                    counts_row = a_counts[i]
                    for j in range(n):
                        counts_row[j] += row[j]
            for t, symbol in enumerate(seq):
                for i in range(n):
                    b_counts[i][symbol] += gamma[t][i]

        def normalise(counts: List[float], fallback: List[float]) -> List[float]:
            total = math.fsum(counts)
            if total == 0.0:
                return list(fallback)
            return [c / total for c in counts]

        return HMM(
            pi=normalise(pi_counts, self.pi),
            transition=[
                normalise(a_counts[i], self.transition[i]) for i in range(n)
            ],
            emission=[normalise(b_counts[i], self.emission[i]) for i in range(n)],
            states=self.states,
            symbols=self.symbols,
        )
