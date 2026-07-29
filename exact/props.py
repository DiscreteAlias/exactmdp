"""Policy-class predicates. A 'class' is just a predicate on policies."""
from typing import Callable, List

Policy = List[int]


def threshold(nA: int = 2) -> Callable[[Policy], bool]:
    """Monotone in state: once the policy switches up, it never switches back.

    For nA=2 this is the usual 'take action 1 above some threshold state'.
    """
    def p(pi: Policy) -> bool:
        return all(pi[i] <= pi[i + 1] for i in range(len(pi) - 1))
    return p


def constant() -> Callable[[Policy], bool]:
    """Same action everywhere."""
    return lambda pi: len(set(pi)) <= 1


def monotone_decreasing() -> Callable[[Policy], bool]:
    return lambda pi: all(pi[i] >= pi[i + 1] for i in range(len(pi) - 1))


def index_of(order: List[int]) -> Callable[[Policy], bool]:
    """Policies consistent with a fixed priority order over actions."""
    rank = {a: i for i, a in enumerate(order)}
    return lambda pi: all(rank[pi[i]] <= rank[pi[i + 1]] for i in range(len(pi) - 1))
