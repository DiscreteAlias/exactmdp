"""Build a certificate from an instance and a policy class.

This module DOES use the solver -- it is the producing side. Verification lives
in certify.py and imports nothing from here or from solve.py.
"""
from typing import Callable, List

from .certify import Certificate
from .mdp import MDP, all_policies
from .solve import policy_iteration, evaluate


def build(m: MDP, in_class: Callable[[List[int]], bool], claim: str,
          s0: int = 0, notes: str = "") -> Certificate:
    if type(s0) is not int or not 0 <= s0 < m.nS:
        raise ValueError("s0 must be a valid state index")
    v_star, _, _ = policy_iteration(m)
    cvs = [(tuple(pi), evaluate(m, pi))
           for pi in all_policies(m.nS, m.nA) if in_class(pi)]
    return Certificate(claim=claim, v_star=v_star, class_values=cvs, s0=s0, notes=notes)
