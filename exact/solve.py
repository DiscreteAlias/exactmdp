"""Exact MDP solvers.

Policy iteration and enumeration share a linear-system evaluator.
Finite-horizon induction uses a separate recurrence.

  policy_iteration  -- exact, terminates finitely
  brute_force       -- enumerate every deterministic policy
  finite_horizon    -- backward induction, no discount fixed point involved

Nothing here is imported by certify.py. That separation is deliberate and tested.
"""
from fractions import Fraction as F
from typing import Dict, List, Optional, Tuple

from .linalg import solve as lin_solve
from .mdp import MDP, Policy, all_policies


def _backup(m: MDP, s: int, a: int, v: List[F]) -> F:
    return m.R[s][a] + m.gamma * sum((p * v[s2] for s2, p in m.P[s][a].items()), F(0))


def evaluate(m: MDP, pi: Policy) -> List[F]:
    """Exact value of a fixed policy: solve (I - gamma P_pi) v = r_pi."""
    n = m.nS
    A = [[F(0)] * n for _ in range(n)]
    b = [F(0)] * n
    for s in range(n):
        a = pi[s]
        A[s][s] += F(1)
        for s2, p in m.P[s][a].items():
            A[s][s2] -= m.gamma * p
        b[s] = m.R[s][a]
    return lin_solve(A, b)


def greedy(m: MDP, v: List[F]) -> Policy:
    """Lowest-index argmax, so the policy is a deterministic function of v."""
    pi = []
    for s in range(m.nS):
        best_a, best_q = 0, None
        for a in range(m.nA):
            q = _backup(m, s, a, v)
            if best_q is None or q > best_q:
                best_a, best_q = a, q
        pi.append(best_a)
    return pi


def policy_iteration(m: MDP, pi0: Optional[Policy] = None) -> Tuple[List[F], Policy, int]:
    """Exact optimal value and a greedy-optimal policy. Returns (v*, pi*, iters)."""
    pi = list(pi0) if pi0 is not None else [0] * m.nS
    for it in range(1, m.nA ** m.nS + 2):
        v = evaluate(m, pi)
        pi_new = greedy(m, v)
        if pi_new == pi:
            return v, pi, it
        pi = pi_new
    raise RuntimeError("policy iteration failed to converge -- impossible, check invariants")


def brute_force(m: MDP) -> Tuple[List[F], Policy]:
    """Optimal value by enumerating every deterministic policy. Small instances only."""
    best_v, best_pi = None, None
    for pi in all_policies(m.nS, m.nA):
        v = evaluate(m, pi)
        if best_v is None or all(v[s] >= best_v[s] for s in range(m.nS)):
            if best_v is None or any(v[s] > best_v[s] for s in range(m.nS)) or best_pi is None:
                best_v, best_pi = v, pi
    return best_v, best_pi


def brute_force_pointwise(m: MDP) -> List[F]:
    """max over policies of v_pi(s), computed independently per state.

    For discounted MDPs a single policy attains the max at every state, so this
    must equal policy_iteration's answer. Checking that is a real test.
    """
    best = [None] * m.nS
    for pi in all_policies(m.nS, m.nA):
        v = evaluate(m, pi)
        for s in range(m.nS):
            if best[s] is None or v[s] > best[s]:
                best[s] = v[s]
    return best


def finite_horizon(m: MDP, H: int) -> Tuple[List[List[F]], List[Policy]]:
    """Backward induction over H stages. Returns (values[0..H], policies[0..H-1]).

    values[H] is all-zero. At stage h there are H-h decisions remaining.
    """
    V = [[F(0)] * m.nS for _ in range(H + 1)]
    PI: List[Policy] = []
    for h in range(H - 1, -1, -1):
        pi = []
        for s in range(m.nS):
            best_a, best_q = 0, None
            for a in range(m.nA):
                q = _backup(m, s, a, V[h + 1])
                if best_q is None or q > best_q:
                    best_a, best_q = a, q
            V[h][s] = best_q
            pi.append(best_a)
        PI.insert(0, pi)
    return V, PI


def best_in_class(m: MDP, cls) -> Tuple[List[F], Policy]:
    """Best policy within a restricted class.

    `cls` is a predicate Policy -> bool. Returns the policy maximising v(0).
    """
    best_v, best_pi = None, None
    for pi in all_policies(m.nS, m.nA):
        if not cls(pi):
            continue
        v = evaluate(m, pi)
        if best_v is None or v[0] > best_v[0]:
            best_v, best_pi = v, pi
    if best_pi is None:
        raise ValueError("policy class is empty")
    return best_v, best_pi
