"""Compare timing policies and diagnostic grid solutions with the analytic bounds."""

from math import log, log1p

import numpy as np

from side_info_dp import rates
from timing_market import COSTS, DOWN, GRIDS, UP, in_range, policy_rates


def table(size, up=UP, down=DOWN, costs=COSTS):
    rows = []
    for cost in costs:
        if not in_range(up, down, cost):
            raise ValueError("The exact current-signal column requires the proposition's cost range")
        w, info, look = rates(up, down, cost, size)
        one, policy = policy_rates(up, down, cost)
        np.testing.assert_allclose(info, one, atol=2e-12, rtol=0)
        if info < w - 2e-12 or look < max(info, policy) - 2e-12:
            raise ArithmeticError("Information or feasible-policy bound failed")
        if cost == 0:
            np.testing.assert_allclose(look, one, atol=2e-12, rtol=0)
        # Report the exact first-signal rate after checking the grid solution.
        rows.append((cost, w, one, look, one - w, look - one))
    return np.array(rows)


def main():
    print("grid   cost      W           W1          W2          W1-W        W2-W1")
    tables = []
    for size in GRIDS:
        rows = table(size)
        tables.append(rows)
        for c, *values in rows:
            print(f"{size:4d}   {c:.2f} " + " ".join(f"{v:z11.8f}" for v in values))
    delta = np.max(np.abs(tables[0] - tables[1]))
    print(f"Maximum absolute change on refinement: {delta:.10g}")
    c = COSTS[-1]
    one, policy = policy_rates(UP, DOWN, c)
    kappa = log1p(c) - log1p(-c)
    print(f"c={c}: timing gain >= {policy-one:.10f}, current signal gain <= "
          f"{-log(DOWN)/2-kappa/4:.10f}")


if __name__ == "__main__":
    main()
