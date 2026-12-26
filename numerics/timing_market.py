"""Synthetic market in the timing proposition. Relatives are independent fair draws."""

from math import isfinite, log, log1p

UP, DOWN = 1.3, 0.8
COSTS = (0.0, 0.1, 0.2)
GRIDS = (401, 801)


def validate(up, down, cost):
    if not (isfinite(up) and up > 1 > down > 0 and 0 <= cost < 1):
        raise ValueError("Require finite U > 1 > D > 0 and 0 <= cost < 1")


def in_range(up, down, cost):
    validate(up, down, cost)
    # Compare the bid directly with D to include the decimal endpoint c=.2, D=.8.
    return 1 - cost >= max(down, 1 / up)


def policy_rates(up, down, cost):
    """Growth of the two explicit policies. The second is a lower bound on the optimum."""
    validate(up, down, cost)
    kappa = log1p(cost) - log1p(-cost)
    return log(up) / 2 - kappa / 4, (5 * log(up) + log(down) - kappa) / 12
