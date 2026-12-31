"""Make invalid witnesses fail even when their apparent gap is positive."""

import json
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact.certify import Certificate, verify
from exact.emit import build
from exact.mdp import MDP
from exact.props import threshold
from verify_example import CERTIFICATE, example_mdp


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.model = example_mdp()
        self.cert = Certificate.from_json(json.loads(CERTIFICATE.read_bytes()))

    def rejected(self, cert):
        report = verify(self.model, cert, threshold())
        self.assertFalse(report.ok, str(report))
        self.assertIn(False, report.checks.values())

    def test_no_gap_even_with_an_extra_state(self):
        # Both actions have value zero. Appending values for an invented
        # state used to let the comparison succeed outside the model.
        m = MDP.build(1, 2, [[{0: 1}, {0: 1}]], [[0, 0]], "1/2")
        cert = build(m, threshold(), claim="a threshold policy is optimal")
        report = verify(m, cert, threshold())
        self.assertFalse(report.ok)
        self.assertEqual(sum(not ok for ok in report.checks.values()), 1)
        cert.s0 = 1
        cert.v_star.append(Fraction(1))
        for _, values in cert.class_values:
            values.append(Fraction(0))
        self.assertFalse(verify(m, cert, threshold()).ok)

    def test_state_indices(self):
        for state in (-1, self.model.nS, False, 0.5):
            with self.subTest(state=state):
                self.rejected(replace(self.cert, s0=state))
                with self.assertRaises(ValueError):
                    build(self.model, threshold(), claim="example", s0=state)

    def test_values_and_actions(self):
        (policy, values), *rest = self.cert.class_values
        for row in (values[:-1], values + [Fraction(1)], [0.0] + values[1:]):
            self.rejected(replace(self.cert, v_star=row))
            self.rejected(replace(self.cert, class_values=[(policy, row)] + rest))
        for pi in (policy[:-1], policy + (0,), (-1, 0, 0, 0), (2, 0, 0, 0),
                   (False, 0, 0, 0), (0.0, 0, 0, 0)):
            with self.subTest(policy=pi):
                self.rejected(replace(self.cert, class_values=[(pi, values)] + rest))

    def test_value_for_one_policy_is_wrong(self):
        self.cert.class_values[0][1][1] += Fraction(1, 1000)
        self.rejected(self.cert)

    def test_coverage(self):
        rows = self.cert.class_values
        self.rejected(replace(self.cert, class_values=rows[1:]))
        self.rejected(replace(self.cert, class_values=rows + [rows[0]]))
        self.rejected(replace(self.cert, class_values=[]))
        # All listed values still solve their equations for a smaller class,
        # but the extra policies must make the certificate invalid.
        self.assertFalse(verify(self.model, self.cert, lambda pi: not any(pi)).ok)

    def test_no_lossy_json_coercion(self):
        for x in (True, 0.0, 0.5):
            data = self.cert.to_json()
            with self.assertRaises(TypeError):
                Certificate.from_json(dict(data, s0=x))
            data["v_star"][0] = x
            with self.assertRaises(TypeError):
                Certificate.from_json(data)
            data = self.cert.to_json()
            data["class_values"][0][1][0] = x
            with self.assertRaises(TypeError):
                Certificate.from_json(data)

    def test_invalid_model_stops_verification(self):
        missing = replace(self.model, P=self.model.P[:-1])
        self.assertFalse(verify(missing, self.cert, threshold()).ok)


class ModelTests(unittest.TestCase):
    def test_dimensions(self):
        for n, k in ((0, 1), (1, 0), (True, 1), (2, 1), (1, 2)):
            with self.subTest(n=n, k=k), self.assertRaises(ValueError):
                MDP.build(n, k, [[{0: 1}]], [[1]], 0)
        with self.assertRaises(ValueError):
            MDP.build(1, 1, [[{0: 1}, {0: 1}]], [[1]], 0)
        with self.assertRaises(ValueError):
            MDP.build(1, 1, [[{0: 1}]], [[1, 2]], 0)

    def test_invalid_successors(self):
        for row in ({0.9: 1}, {False: 1}, {0: 1, "0": 1}, {-1: 1}, {1: 1}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                MDP.build(1, 1, [[row]], [[1]], 0)

    def test_float_inputs(self):
        for p, r, gamma in ((1.0, 1, 0), (1, 1.0, 0), (1, 1, 0.5)):
            with self.subTest(p=p, r=r, gamma=gamma), self.assertRaises(TypeError):
                MDP.build(1, 1, [[{0: p}]], [[r]], gamma)


if __name__ == "__main__":
    unittest.main(verbosity=2)
