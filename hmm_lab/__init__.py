"""hmm-lab: a Hidden Markov Model toolkit in pure Python.

Scaled forward-backward inference, log-space Viterbi decoding,
Baum-Welch (EM) training and seeded sampling -- standard library only,
zero third-party dependencies.
"""

from .core import HMM

__all__ = ["HMM"]
__version__ = "0.1.0"
