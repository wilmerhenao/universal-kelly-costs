"""Check both block deviations for two-horse races, including the all-in vertices."""

import argparse

import numpy as np

from cost_budget import gamma_root


def best_first(h, c, grid=20_001):
    """Best log fraction placed on the known winner, starting with weight h on it."""
    if grid < 2:
        raise ValueError("Grid must include both endpoints")
    bets = np.linspace(0, 1, grid)
    targets = np.column_stack((bets, 1 - bets))
    retained = gamma_root([h, 1-h], targets, c, c)
    return np.log(np.max(retained * bets))


def check(c, lengths, grid):
    kappa = np.log1p(c) - np.log1p(-c)
    uniform, switch = best_first(0.5, c, grid), best_first(0, c, grid)
    # Equal odds cancel from E[V_m] - m W. A constant race switches only once.
    gap = uniform + (np.asarray(lengths) - 1)*switch + np.asarray(lengths)*kappa
    np.testing.assert_allclose(gap, -np.log1p(-c), rtol=0, atol=1e-12)
    np.testing.assert_allclose(switch, -kappa, rtol=0, atol=1e-13)
    print(f"c={c}: alternating gaps={gap}, constant gap={switch:.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=20_001)
    args = parser.parse_args()
    if args.grid < 2:
        parser.error("Use at least two grid points")
    for cost in (0.0, 0.05, 0.2, 0.5, 0.9):
        check(cost, [1, 2, 5, 10], args.grid)
