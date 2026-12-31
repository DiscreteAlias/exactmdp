"""Finite discounted MDPs with exact rational parameters."""
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import product
from typing import Dict, Iterator, List, Tuple

State = int
Action = int
Policy = List[Action]


def rational(value) -> F:
    """Preserve exact inputs. Fraction(float) would hide prior rounding."""
    if type(value) not in (int, str) and not isinstance(value, F):
        raise TypeError("expected an integer, rational string or Fraction")
    return F(value)


def _transitions(row):
    result = {}
    for target, probability in row.items():
        # JSON object keys are strings. Never truncate a numeric state index.
        if isinstance(target, str):
            target = int(target)
        if type(target) is not int or target in result:
            raise ValueError("expected distinct integer successor states")
        result[target] = rational(probability)
    return result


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
        if any(type(n) is not int or n <= 0 for n in (self.nS, self.nA)):
            raise ValueError("state and action counts must be positive integers")
        for table in (self.P, self.R):
            if len(table) != self.nS or any(len(row) != self.nA for row in table):
                raise ValueError("transition and reward tables must have shape nS by nA")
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
                    if type(s2) is not int or not (0 <= s2 < self.nS):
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
        Pf = tuple(tuple(_transitions(d) for d in row) for row in P)
        Rf = tuple(tuple(rational(r) for r in row) for row in R)
        m = MDP(nS, nA, Pf, Rf, rational(gamma))
        m.validate()
        return m


def all_policies(nS: int, nA: int) -> Iterator[Policy]:
    """Every deterministic policy. |A|^|S| of them -- brute force only."""
    for p in product(range(nA), repeat=nS):
        yield list(p)
