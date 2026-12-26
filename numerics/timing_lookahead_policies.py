"""Enumerate all 256 binary look-ahead policies, including periodic and reducible chains."""

from itertools import product
from math import log, log1p

import numpy as np

from timing_market import COSTS, DOWN, UP, policy_rates, validate


def average_rewards(P, r):
    """Long-run expected reward from each start, including multiple recurrent classes.

    Solve Pg=g and g+(I-P)h=r. Summing the latter over time cancels the
    bounded bias h. Its additive constants are immaterial and g is unique.
    A large fixed power of P may instead pick one phase of a cycle.
    """
    diff = np.eye(len(P)) - P
    system = np.block([[diff, np.zeros_like(P)], [np.eye(len(P)), diff]])
    rhs = np.r_[np.zeros_like(r), r]
    sol = np.linalg.lstsq(system, rhs, rcond=None)[0]
    if not np.isfinite(sol).all() or np.max(abs(system @ sol - rhs)) > 1e-11:
        raise ArithmeticError("Average-reward equations failed")
    return sol[:len(P)]


def gains(bits, up, down, c):
    """Index states by (inherited position, current return), actions also see next return."""
    validate(up, down, c)
    policy = np.asarray(bits).reshape(2, 2, 2)
    if not np.isin(policy, [0, 1]).all():
        raise ValueError("Policy actions must be zero or one")
    P = np.zeros((4, 4))
    r = np.zeros(4)
    for prev, i, j in product(range(2), repeat=3):
        a = int(policy[prev, i, j])
        s = 2*prev + i
        trade = -log1p(c) if a > prev else log1p(-c) if a < prev else 0.0
        r[s] += (trade + a * log((up, down)[i])) / 2
        P[s, 2*a+j] += 0.5
    return average_rewards(P, r)


def best(up, down, c):
    # Rank by guaranteed growth over the four initial states, as in the original check.
    scored = [(float(gains(bits, up, down, c).min()), bits)
              for bits in product(range(2), repeat=8)]
    return sorted(scored, reverse=True)[:3]


if __name__ == "__main__":
    for c in COSTS:
        leaders = best(UP, DOWN, c)
        print(f"c={c}: best guaranteed rate among 256 policies and runners-up: {leaders}")
        np.testing.assert_allclose(leaders[0][0], max(policy_rates(UP, DOWN, c)),
                                   atol=1e-12, rtol=0)
