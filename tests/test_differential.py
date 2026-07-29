"""Three independent solvers must agree exactly on random instances."""
import random, sys
from fractions import Fraction as F
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from exact.mdp import MDP
from exact.solve import policy_iteration, brute_force_pointwise, evaluate, finite_horizon

def rand_mdp(rng, nS, nA, denom=6):
    P, R = [], []
    for s in range(nS):
        rowP, rowR = [], []
        for a in range(nA):
            ws = [rng.randint(0, denom) for _ in range(nS)]
            if sum(ws) == 0: ws[rng.randrange(nS)] = 1
            tot = sum(ws)
            rowP.append({s2: F(w, tot) for s2, w in enumerate(ws) if w})
            rowR.append(F(rng.randint(-6, 6), rng.randint(1, 4)))
        P.append(rowP); R.append(rowR)
    return MDP.build(nS, nA, P, R, F(rng.randint(1, 9), 10))

def test_agreement(n=200):
    rng = random.Random(20260728)
    for i in range(n):
        nS, nA = rng.randint(2, 4), rng.randint(2, 3)
        m = rand_mdp(rng, nS, nA)
        v_pi, pi, iters = policy_iteration(m)
        v_bf = brute_force_pointwise(m)
        assert v_pi == v_bf, f"instance {i}: policy iteration {v_pi} != brute force {v_bf}"
        # Bellman residual must be exactly zero
        for s in range(m.nS):
            rhs = max(m.R[s][a] + m.gamma * sum(p * v_pi[s2] for s2, p in m.P[s][a].items())
                      for a in range(m.nA))
            assert v_pi[s] == rhs, f"instance {i}: Bellman residual nonzero at s={s}"
        # the returned policy attains the value
        assert evaluate(m, pi) == v_pi, f"instance {i}: greedy policy value mismatch"
    print(f"  {n} random instances: policy iteration == brute force == Bellman fixed point")

def test_finite_horizon_converges():
    """Long-horizon backward induction approaches the discounted optimum."""
    rng = random.Random(7)
    m = rand_mdp(rng, 3, 2)
    v_inf, _, _ = policy_iteration(m)
    V, _ = finite_horizon(m, 400)
    gap = max(abs(V[0][s] - v_inf[s]) for s in range(m.nS))
    assert gap < F(1, 10**6), f"finite-horizon gap {float(gap)} too large"
    print(f"  finite horizon H=400 within {float(gap):.2e} of infinite-horizon optimum")

def test_float_rejected():
    try:
        MDP.build(1, 1, [[{0: 0.5}]], [[1]], "1/2")
        raise AssertionError("float probability was accepted")
    except TypeError as e:
        print(f"  floats rejected at construction: {e}")

if __name__ == "__main__":
    test_agreement(); test_finite_horizon_converges(); test_float_rejected()
    print("ALL DIFFERENTIAL TESTS PASS")
