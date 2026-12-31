"""Certificates for "policy class Pi contains no optimal policy for M".

The example runs without the solver files. See tests/test_independence.py.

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

For two actions there are nS + 1 nondecreasing policies. The general
predicate interface still visits all nA ** nS policies to check membership.
"""
from fractions import Fraction as F
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from .mdp import MDP, all_policies, rational


@dataclass
class Certificate:
    claim: str                                            # descriptive label of the claim being refuted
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
        def array(xs):
            if not isinstance(xs, (list, tuple)):
                raise TypeError("expected a JSON array")
            return xs

        def values(xs):
            return [rational(x) for x in array(xs)]

        state = d.get("s0", 0)
        if type(state) is not int:
            raise TypeError("s0 must be an integer")
        return Certificate(
            claim=d["claim"],
            v_star=values(d["v_star"]),
            class_values=[(tuple(array(pi)), values(v))
                          for pi, v in array(d["class_values"])],
            s0=state,
            notes=d.get("notes", ""),
        )

    def validate(self, m: MDP) -> None:
        """Check all indices and lengths before using any value in a comparison."""
        if type(self.s0) is not int or not 0 <= self.s0 < m.nS:
            raise ValueError("s0 must be a valid state index")

        def check_values(v):
            if not isinstance(v, (list, tuple)) or len(v) != m.nS:
                raise ValueError("expected exactly one value per state")
            if not all(isinstance(x, F) for x in v):
                raise TypeError("certificate values must be Fractions")

        check_values(self.v_star)
        if not isinstance(self.class_values, (list, tuple)):
            raise TypeError("expected a list of policy/value pairs")
        for pi, v in self.class_values:
            if not isinstance(pi, (list, tuple)) or len(pi) != m.nS:
                raise ValueError("expected exactly one action per state")
            if any(type(a) is not int or not 0 <= a < m.nA for a in pi):
                raise ValueError("policy contains an invalid action")
            check_values(v)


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
    """Check the values by substitution, without solving for them.

    The caller supplies the model and the policy predicate. The claim and
    notes fields are descriptive text and have no effect on the verdict.
    """
    r = Report()

    try:
        m.validate()
        r.checks["instance is valid and fully rational"] = True
    except (ValueError, TypeError) as e:
        r.checks["instance is valid and fully rational"] = False
        r.detail["instance is valid and fully rational"] = str(e)
        return r

    structure = "certificate has valid indices, dimensions and rational values"
    try:
        cert.validate(m)
    except (ValueError, TypeError) as e:
        r.checks[structure] = False
        r.detail[structure] = str(e)
        return r
    r.checks[structure] = True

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
    duplicates = len(cert.class_values) - len(listed)
    coverage = "every in-class policy is listed exactly once"
    r.checks[coverage] = listed == actual and not duplicates
    if not r.checks[coverage]:
        r.detail[coverage] = (
            f"missing={sorted(actual - listed)[:3]}  foreign={sorted(listed - actual)[:3]}  "
            f"duplicates={duplicates}")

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
