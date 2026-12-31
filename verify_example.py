"""Check the four-state example from a saved certificate, without the solver."""

import json
from fractions import Fraction
from pathlib import Path

from exact.certify import Certificate, verify
from exact.mdp import MDP
from exact.props import threshold


CERTIFICATE = Path(__file__).resolve().parent / "examples" / "threshold.json"


def example_mdp():
    """Each row gives the next-state probabilities for actions 0 and 1."""
    transitions = [
        [{0: "1/7", 1: "3/7", 2: "3/7"}, {0: "4/17", 1: "5/17", 2: "3/17", 3: "5/17"}],
        [{0: "2/9", 1: "1/3", 2: "1/9", 3: "1/3"}, {0: "5/12", 1: "1/2", 3: "1/12"}],
        [{0: "1/2", 2: "1/4", 3: "1/4"}, {0: "2/7", 1: "2/7", 2: "2/7", 3: "1/7"}],
        [{1: "2/7", 2: "4/7", 3: "1/7"}, {0: "1/7", 1: "1/7", 2: "4/7", 3: "1/7"}],
    ]
    rewards = [[2, "3/4"], ["-5/4", -1], [-6, -6], ["1/2", 0]]
    return MDP.build(4, 2, transitions, rewards, gamma="3/10")


def main():
    model = example_mdp()
    cert = Certificate.from_json(json.loads(CERTIFICATE.read_bytes()))
    if cert.s0 != 0:
        raise SystemExit("The example requires a comparison at state 0.")

    report = verify(model, cert, threshold())
    if not report.ok:
        raise SystemExit(str(report))
    print(report)
    print(f"All {len(cert.class_values)} threshold policies fall short at state 0.")

    # A checker that always accepts would pass the first half of this demo.
    cert.v_star[0] += Fraction(1, 1000)
    if verify(model, cert, threshold()).ok:
        raise SystemExit("Unexpected acceptance of the altered certificate.")
    print("Altered certificate (+1/1000 at state 0) rejected.")


if __name__ == "__main__":
    main()
