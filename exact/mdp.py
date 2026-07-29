"""Finite MDP with exact rational parameters.

Every numeric field is a Fraction. Construction validates this; there is no path
by which a float enters an instance.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import product
from typing import Dict, Iterator, List, Tuple

State = int
Action = int
Policy = List[Action]


@dataclass(frozen=True)
class MDP:
    """States 0..nS-1, actions 0..nA-1.

    P[s][a] : Dict[State, Fraction], sparse, must sum to 1
    R[s][a] : Fraction
    gamma   : Fraction in [0, 1)
    """
    nS: int
    nA: int
    P: Tuple[Tuple[Dict[State, F], ...], ...]
    R: Tuple[Tuple[F, ...], ...]
    gamma: F

    def validate(self) -> None:
        if not isinstance(self.gamma, F):
            raise TypeError("gamma must be Fraction")
        if not (0 <= self.gamma < 1):
            raise ValueError(f"gamma must be in [0,1), got {self.gamma}")
        for s in range(self.nS):
            for a in range(self.nA):
                d = self.P[s][a]
                for s2, p in d.items():
                    if not isinstance(p, F):
                        raise TypeError(f"P[{s}][{a}][{s2}] is {type(p).__name__}, not Fraction")
                    if p < 0:
                        raise ValueError(f"negative probability at P[{s}][{a}][{s2}]")
                    if not (0 <= s2 < self.nS):
                        raise ValueError(f"P[{s}][{a}] targets out-of-range state {s2}")
                tot = sum(d.values(), F(0))
                if tot != 1:
                    raise ValueError(f"P[{s}][{a}] sums to {tot}, not 1")
                if not isinstance(self.R[s][a], F):
                    raise TypeError(f"R[{s}][{a}] is {type(self.R[s][a]).__name__}, not Fraction")

    @staticmethod
    def build(nS: int, nA: int, P, R, gamma) -> "MDP":
        """Coerce ints / strings / Fractions into a validated MDP.

        Floats are rejected: pass '1/3' or Fraction(1,3), never 0.333.
        """
        for row in P:
            for d in row:
                for v in d.values():
                    if isinstance(v, float):
                        raise TypeError("float probability rejected; use a string or Fraction")
        for row in R:
            for v in row:
                if isinstance(v, float):
                    raise TypeError("float reward rejected; use a string or Fraction")
        if isinstance(gamma, float):
            raise TypeError("float gamma rejected; use a string or Fraction")

        Pf = tuple(tuple({int(k): F(v) for k, v in P[s][a].items()} for a in range(nA))
                   for s in range(nS))
        Rf = tuple(tuple(F(R[s][a]) for a in range(nA)) for s in range(nS))
        m = MDP(nS, nA, Pf, Rf, F(gamma))
        m.validate()
        return m


def all_policies(nS: int, nA: int) -> Iterator[Policy]:
    """Every deterministic policy. |A|^|S| of them -- brute force only."""
    for p in product(range(nA), repeat=nS):
        yield list(p)
