"""End to end: find a counterexample, emit a certificate, verify it solver-free."""
import random, sys, json, pathlib
from fractions import Fraction as F
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from exact.mdp import MDP
from exact.solve import policy_iteration
from exact.props import threshold
from exact.emit import build
from exact.certify import verify, Certificate

def rand_mdp(rng, nS, nA, denom=6):
    P, R = [], []
    for s in range(nS):
        rp, rr = [], []
        for a in range(nA):
            ws = [rng.randint(0, denom) for _ in range(nS)]
            if sum(ws) == 0: ws[rng.randrange(nS)] = 1
            tot = sum(ws)
            rp.append({s2: F(w, tot) for s2, w in enumerate(ws) if w})
            rr.append(F(rng.randint(-6, 6), rng.randint(1, 4)))
        P.append(rp); R.append(rr)
    return MDP.build(nS, nA, P, R, F(rng.randint(1, 9), 10))

rng = random.Random(20260728)
cls = threshold()
found = None
for i in range(5000):
    m = rand_mdp(rng, 4, 2)
    v, pi, _ = policy_iteration(m)
    if not cls(pi):
        # optimal policy is non-monotone -- but is EVERY threshold policy strictly worse?
        cert = build(m, cls, claim="the optimal policy is a threshold policy", notes=f"seed trial {i}")
        best = max(vv[0] for _, vv in cert.class_values)
        if cert.v_star[0] > best:
            found = (i, m, cert, pi); break

i, m, cert, pi_star = found
print(f"counterexample found at trial {i}")
print(f"  optimal policy      : {pi_star}   (not monotone)")
print(f"  v*(s0)              : {cert.v_star[0]}")
print(f"  best threshold v(s0): {max(v[0] for _, v in cert.class_values)}")
print(f"  in-class policies   : {len(cert.class_values)}")
print()

# round-trip through JSON, then verify with no access to the solver
blob = json.dumps(cert.to_json(), indent=1)
cert2 = Certificate.from_json(json.loads(blob))
print(verify(m, cert2, cls))
print(f"\ncertificate size: {len(blob)} bytes")

# negative control: corrupt one entry, confirm rejection
bad = Certificate.from_json(json.loads(blob))
bad.v_star[0] += F(1, 1000)
rep = verify(m, bad, cls)
assert not rep.ok
print(f"\nnegative control (v* perturbed by 1/1000): {'REJECTED' if not rep.ok else 'ACCEPTED -- BUG'}")
