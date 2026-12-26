"""Test the one-period certificate for the current signal, including a negative control."""

import argparse

import numpy as np

from timing_market import COSTS, DOWN, UP, in_range, policy_rates, validate


def objective(h, b, x, c):
    """Log return plus the continuation correction at the post-return holding."""
    gamma = np.where(b >= h, (1 + c*h)/(1 + c*b), (1 - c*h)/(1 - c*b))
    gross = (1 - b) + b*x
    next_h = b*x / gross
    return np.log(gamma * gross) + 0.5 * np.log1p(-(c*next_h)**2)


def check(up, down, c, n=2001):
    validate(up, down, c)
    if n < 2:
        raise ValueError("Use at least two grid points")
    targets = np.linspace(0, 1, n)
    violations = []
    for x, optimum in ((up, 1.0), (down, 0.0)):
        # Keep the temporary arrays small even on the 2001 x 2001 grid.
        worst = 0.0
        for start in range(0, n, 64):
            h = targets[start:start+64, None]
            excess = objective(h, targets, x, c) - objective(h, optimum, x, c)
            if not np.isfinite(excess).all():
                raise ArithmeticError("Invalid certificate evaluation")
            worst = max(worst, float(excess.max()))
        violations.append(worst)
    return violations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=2001)
    args = parser.parse_args()
    if args.grid < 2:
        parser.error("Use at least two grid points")
    for c in sorted((*COSTS, 0.15, 0.21)):
        viol = check(UP, DOWN, c, args.grid)
        valid = in_range(UP, DOWN, c)
        print(f"c={c}: max violation (up,down) = {viol[0]:.2e},{viol[1]:.2e}, "
              f"within certificate range: {valid}")
        if valid:
            np.testing.assert_allclose(viol, 0, atol=1e-12, rtol=0)
            one, policy = policy_rates(UP, DOWN, c)
            print(f"  exact current-signal rate={one:.8f}, look-ahead policy={policy:.8f}")
