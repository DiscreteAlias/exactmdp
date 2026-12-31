"""Compare exact policy iteration with enumeration and Bellman substitution."""

import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact.solve import brute_force_pointwise, evaluate, finite_horizon, policy_iteration
from tests.instances import rand_mdp


class SolverTests(unittest.TestCase):
    def test_agreement(self):
        rng = random.Random(20260728)
        for i in range(200):
            with self.subTest(instance=i):
                m = rand_mdp(rng, rng.randint(2, 4), rng.randint(2, 3))
                v, pi, _ = policy_iteration(m)
                self.assertEqual(v, brute_force_pointwise(m))
                self.assertEqual(evaluate(m, pi), v)
                for s in range(m.nS):
                    rhs = max(
                        m.R[s][a] + m.gamma * sum(
                            p * v[target] for target, p in m.P[s][a].items()
                        )
                        for a in range(m.nA)
                    )
                    self.assertEqual(v[s], rhs)

    def test_finite_horizon_converges(self):
        m = rand_mdp(random.Random(7), 3, 2)
        optimum, _, _ = policy_iteration(m)
        values, _ = finite_horizon(m, 400)
        gap = max(abs(values[0][s] - optimum[s]) for s in range(m.nS))
        self.assertLess(gap, Fraction(1, 10**6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
