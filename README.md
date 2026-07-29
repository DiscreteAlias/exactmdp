# exact — Phase 0 instrument for Cupel Program 02

Exact finite-MDP evaluation with solver-free certificates.

Everything is `fractions.Fraction`. Floats are rejected at construction; there is
no path by which one enters an instance or a certificate.

## The point

A certificate refuting *"policy class Π contains an optimal policy for M"* can be
checked **without solving anything**:

- `v*` satisfying the Bellman optimality equations **is** the optimal value
  function, by uniqueness of the contraction's fixed point — confirmed by
  substitution, never by iteration.
- each listed `v_π` satisfying its own linear system **is** that policy's value —
  again substitution.
- the listed policies are enumerated and matched against the class, so nothing is
  omitted.
- the gap is a rational comparison.

`exact/certify.py` therefore imports no solver, and `tests/test_independence.py`
enforces that structurally by parsing its import graph. A verifier that can call
the solver is not an independent check.

## Layout

    exact/linalg.py    exact Gauss-Jordan over Fraction
    exact/mdp.py       MDP, validation, policy enumeration
    exact/solve.py     policy iteration, brute force, backward induction
    exact/props.py     policy-class predicates (threshold, constant, index-order)
    exact/emit.py      certificate construction        [uses the solver]
    exact/certify.py   certificate verification        [MUST NOT use the solver]

## Tests

    python3 tests/test_independence.py   # certify.py cannot import a solver
    python3 tests/test_differential.py   # 3 solvers agree exactly, 200 instances
    python3 tests/test_endtoend.py       # find, certify, verify, negative control

## Status

Working. Verified end to end: a 4-state instance whose optimal policy is
non-monotone, with all 5 threshold policies strictly worse, certificate 969 bytes,
verified solver-free, and rejected under a 1/1000 perturbation.

Not yet built: exact LP with dual certificates, Gittins index via restart-in-state,
Bayesian bandit belief-state construction.
