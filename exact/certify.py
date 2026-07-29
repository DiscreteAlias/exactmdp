"""Certificates for "policy class Pi contains no optimal policy for M".

CRITICAL INVARIANT: this module must never import exact.solve.
Enforced by tests/test_independence.py.

Design note -- why the certificate lists every in-class policy
--------------------------------------------------------------
To refute "some policy in Pi is optimal" it is not enough to exhibit one
in-class policy that v* beats: every in-class policy must be beaten. The obvious
fix is to certify that pi_hat is best in class, but checking that means
evaluating the others, which means solving linear systems -- and a verifier that
solves is not independent of the solver.

So the certificate carries v_pi for EVERY policy in the class. Verification is
then pure substitution plus an enumeration of the class:

  * v* satisfies the Bellman optimality equations   -> v* IS optimal
    (uniqueness of the contraction's fixed point; no iteration required)
  * each listed v_pi satisfies its own linear system -> it IS that policy's value
  * the listed policies are exactly the class        -> nothing omitted
  * v*(s0) exceeds all of them                       -> no in-class policy is optimal

Nothing above solves anything. Every step is arithmetic on Fractions.
The cost is certificate size, which is the right resource to spend: threshold and
index classes are O(nS) policies.
"""
from fractions import Fraction as F
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from .mdp import MDP, all_policies


@dataclass
class Certificate:
    claim: str                                            # the claim, stated in full
    v_star: List[F]                                       # claimed optimal value function
    class_values: List[Tuple[Tuple[int, ...], List[F]]]   # (policy, its exact value)
    s0: int = 0                                           # state exhibiting the gap
    notes: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "claim": self.claim,
            "v_star": [str(x) for x in self.v_star],
            "class_values": [[list(pi), [str(x) for x in v]] for pi, v in self.class_values],
            "s0": self.s0,
            "notes": self.notes,
        }

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Certificate":
        return Certificate(
            claim=d["claim"],
            v_star=[F(x) for x in d["v_star"]],
            class_values=[(tuple(pi), [F(x) for x in v]) for pi, v in d["class_values"]],
            s0=int(d.get("s0", 0)),
            notes=d.get("notes", ""),
        )


@dataclass
class Report:
    ok: bool = False
    checks: Dict[str, bool] = field(default_factory=dict)
    detail: Dict[str, str] = field(default_factory=dict)

    def __str__(self) -> str:
        out = [f"CERTIFICATE {'VERIFIED' if self.ok else 'REJECTED'}"]
        for k, v in self.checks.items():
            out.append(f"  [{'ok' if v else 'XX'}] {k}")
            if k in self.detail:
                out.append(f"         {self.detail[k]}")
        return "\n".join(out)


def _q(m: MDP, s: int, a: int, v: List[F]) -> F:
    """One Bellman backup. Defined locally so this module imports no solver."""
    return m.R[s][a] + m.gamma * sum((p * v[s2] for s2, p in m.P[s][a].items()), F(0))


def verify(m: MDP, cert: Certificate, in_class) -> Report:
    """Check a certificate. No solving and no iteration -- substitution only.

    in_class : Policy -> bool, defining the restricted class.
    """
    r = Report()

    try:
        m.validate()
        r.checks["instance is valid and fully rational"] = True
    except Exception as e:
        r.checks["instance is valid and fully rational"] = False
        r.detail["instance is valid and fully rational"] = str(e)

    r.checks["certificate carries no floats"] = (
        all(isinstance(x, F) for x in cert.v_star)
        and all(isinstance(x, F) for _, v in cert.class_values for x in v))

    # v* satisfies Bellman optimality  =>  v* is THE optimal value function
    bad = []
    for s in range(m.nS):
        rhs = max(_q(m, s, a, cert.v_star) for a in range(m.nA))
        if cert.v_star[s] != rhs:
            bad.append(f"s={s}: {cert.v_star[s]} != {rhs}")
    r.checks["v* satisfies Bellman optimality (=> v* is optimal)"] = not bad
    if bad:
        r.detail["v* satisfies Bellman optimality (=> v* is optimal)"] = "; ".join(bad[:3])

    # each listed value function really is that policy's value
    bad = []
    for pi, v in cert.class_values:
        for s in range(m.nS):
            rhs = _q(m, s, pi[s], v)
            if v[s] != rhs:
                bad.append(f"pi={pi} s={s}: {v[s]} != {rhs}")
    r.checks["each listed v_pi solves its own linear system"] = not bad
    if bad:
        r.detail["each listed v_pi solves its own linear system"] = "; ".join(bad[:3])

    # the listed policies are EXACTLY the class -- nothing omitted, nothing foreign
    listed = {tuple(pi) for pi, _ in cert.class_values}
    actual = {tuple(pi) for pi in all_policies(m.nS, m.nA) if in_class(pi)}
    r.checks["listed policies are exactly the class"] = (listed == actual)
    if listed != actual:
        r.detail["listed policies are exactly the class"] = (
            f"missing={sorted(actual - listed)[:3]}  foreign={sorted(listed - actual)[:3]}")

    # the gap
    key = f"v*(s{cert.s0}) exceeds every in-class policy"
    if cert.class_values:
        best = max(v[cert.s0] for _, v in cert.class_values)
        r.checks[key] = cert.v_star[cert.s0] > best
        r.detail[key] = (f"v* = {cert.v_star[cert.s0]}   best in class = {best}   "
                         f"gap = {cert.v_star[cert.s0] - best}")
    else:
        r.checks[key] = False
        r.detail[key] = "certificate lists no in-class policies"

    r.ok = all(r.checks.values())
    return r
