"""The original seeded generator, shared by the search and solver checks."""

from fractions import Fraction

from exact.mdp import MDP


def rand_mdp(rng, nS, nA, denom=6):
    transitions, rewards = [], []
    for _ in range(nS):
        probabilities, payoffs = [], []
        for _ in range(nA):
            weights = [rng.randint(0, denom) for _ in range(nS)]
            if not any(weights):
                weights[rng.randrange(nS)] = 1
            total = sum(weights)
            probabilities.append({
                state: Fraction(w, total) for state, w in enumerate(weights) if w
            })
            payoffs.append(Fraction(rng.randint(-6, 6), rng.randint(1, 4)))
        transitions.append(probabilities)
        rewards.append(payoffs)
    return MDP.build(nS, nA, transitions, rewards, Fraction(rng.randint(1, 9), 10))
