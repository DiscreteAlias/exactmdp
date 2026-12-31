"""Reproduce the original four-state example and check both verdicts."""

import json
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact.certify import Certificate, verify
from exact.emit import build
from exact.props import threshold
from exact.solve import policy_iteration
from tests.instances import rand_mdp
from verify_example import CERTIFICATE, example_mdp


class ExampleTests(unittest.TestCase):
    def test_reproduce_original_search(self):
        # The first draw of the July 2026 search already gave a strict gap.
        model = rand_mdp(random.Random(20260728), 4, 2)
        self.assertEqual(model, example_mdp())
        cert = build(model, threshold(), claim="the optimal policy is a threshold policy",
                     notes="seed trial 0")
        self.assertEqual(json.dumps(cert.to_json(), indent=1).encode(), CERTIFICATE.read_bytes())
        optimal, policy, _ = policy_iteration(model)
        self.assertEqual(policy, [0, 1, 0, 0])
        self.assertEqual(cert.v_star, optimal)
        self.assertEqual(len(cert.class_values), 5)
        self.assertEqual(optimal[0], Fraction(5821985, 5316199))
        best = max(v[0] for _, v in cert.class_values)
        self.assertEqual(best, Fraction(9879020, 9330391))
        self.assertGreater(optimal[0], best)

    def test_json_round_trip_and_negative_control(self):
        model = example_mdp()
        data = json.loads(CERTIFICATE.read_bytes())
        cert = Certificate.from_json(data)
        self.assertEqual(cert.to_json(), data)
        good = verify(model, cert, threshold())
        self.assertTrue(good.ok, str(good))

        # The change enlarges the gap. Only a value check can catch it.
        cert.v_star[0] += Fraction(1, 1000)
        bad = verify(model, cert, threshold())
        self.assertFalse(bad.ok, str(bad))
        self.assertTrue(any("Bellman" in name and not ok for name, ok in bad.checks.items()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
