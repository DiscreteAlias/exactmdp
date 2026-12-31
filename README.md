# ExactMDP

**Can you check an optimal decision without running the solver that found it?**

In this four-state decision problem, you can. A [969-byte certificate](examples/threshold.json)
gives enough information to check the optimum and show that every policy based on
a single cutoff falls short. The [checker](exact/certify.py) uses exact fractions.

## Try it

From the repository root, run this with Python 3.12 or 3.13. The example uses
only the standard library and works offline.

```sh
python3 verify_example.py
```

The program checks the saved answer, then adds 1/1,000 to one value in memory
and checks again. It exits successfully only if it accepts the original and
rejects the change. Look for these two lines at the end.

```text
All 5 threshold policies fall short at state 0.
Altered certificate (+1/1000 at state 0) rejected.
```

## The decision

Imagine four states numbered 0 through 3. In each state, choose action 0 or 1,
collect a reward and move to a new state. The [model](verify_example.py) gives
the rewards and transition probabilities. Each future step discounts rewards
by a factor of 3/10.

A policy like `0011` chooses action 0 in the first two states and action 1
in the last two. A **threshold policy** can switch from 0 to 1 at most once
as the state number increases. There are five such policies among the 16
deterministic stationary policies. Starting at state 0, how well can each do?

| Policy | Expected discounted reward | Rounded |
| --- | ---: | ---: |
| `0000` | 190159 / 187866 | 1.0122 |
| `0001` | 47207 / 47159 | 1.0010 |
| `0011` | 4758025 / 4944422 | 0.9623 |
| **`0111` (best threshold)** | **9879020 / 9330391** | **1.0588** |
| `1111` | 4295700 / 22178471 | 0.1937 |
| **`0100` (optimal)** | **5821985 / 5316199** | **1.0951** |

The optimal policy switches back to 0. That alone would leave open the
possibility of a tie. The strict gap above the best threshold policy rules
out every tie for this instance.

## What the checker proves

For a proposed value vector $v$, the return from taking action $a$ in state
$s$ and then using those values is

$$
Q_v(s,a) = R(s,a) + \gamma \sum_t P(t \mid s,a) v(t).
$$

1. Substitute the proposed optimum into the Bellman equation. In every state,
   its value must equal the largest action return.
2. For each listed policy, check that its values equal the returns from its
   prescribed actions. Since the discount factor is below one, each of these
   fixed-point equations has a unique solution.
3. Enumerate the policies independently of the submitted list. Require every
   threshold policy exactly once, with no extras.
4. Compare at state 0 using exact arithmetic. A tie fails the strict comparison.

The model and [class predicate](exact/props.py) come from the caller. The JSON
`claim` labels the proposition under test. Here the certificate **refutes** it.
The checker does not interpret prose. The 969 bytes cover the certificate alone.

The general checker visits every deterministic stationary policy to establish
class membership. This costs `nA ** nS` policy visits and limits it to small
problems. The example makes no claim about models with additional structure
that guarantees a threshold policy.

## Reproduce the checks

```sh
python3 -m unittest discover -s tests -v
```

- [Reproduction](tests/test_endtoend.py) regenerates the four-state model and
  the exact certificate bytes from the original seed.
- [Separation](tests/test_independence.py) runs the example in a temporary
  directory without the solver, certificate generator or linear algebra files.
- [Solver comparisons](tests/test_differential.py) compare policy iteration and
  exhaustive enumeration on 200 seeded models. They share a policy evaluator.
  The test also checks the Bellman equations directly. A separate 400-step
  calculation checks convergence on one model.
- [Validation](tests/test_validation.py) covers ties, nonexistent states,
  malformed vectors, invalid actions, incomplete policy lists and inexact inputs.

## Origin

ExactMDP began in [July 2026](https://github.com/DiscreteAlias/exactmdp/commit/1fd19cda3ab14b55626bf9ae4c0036bf8166b9f5)
as part of Cupel, a project on checking machine-generated mathematical claims.
The example applies standard discounted Markov decision process theory.
The verification example, validation changes, tests and documentation were
prepared with AI assistance.

[Apache License 2.0](LICENSE)
