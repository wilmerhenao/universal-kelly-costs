"""Average log growth for cash and one stock under three information sets."""

import argparse
from math import isfinite
import os

import numpy as np

from timing_market import GRIDS, validate


def trade_max(values, log_ask, log_bid):
    """Maximise over targets b for every inherited h on the same ordered grid.

    On b <= h the log wealth retained is log(1-ch) - log(1-cb).
    On b >= h use +c instead. Both include the no-trade point. Prefix
    and suffix maxima avoid constructing a holdings-by-actions matrix.
    """
    sell = np.maximum.accumulate(values - log_bid) + log_bid
    buy = np.maximum.accumulate((values - log_ask)[::-1])[::-1] + log_ask
    return np.maximum(sell, buy)


def rates(up, down, cost, size, tol=1e-12, max_steps=4000):
    """Solve three grid problems, checking the span of Bellman increments.

    The increment bounds concern this discretisation only. Refining the grid
    is a separate experiment. The holdings and action grids include 0 and 1.
    """
    validate(up, down, cost)
    if not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError("Grid size must be an integer of at least two")
    if (not isfinite(tol) or tol <= 0 or
            not isinstance(max_steps, (int, np.integer)) or max_steps < 1):
        raise ValueError("Require a positive finite tolerance and a positive integer iteration limit")
    grid = np.linspace(0, 1, size)
    log_ask, log_bid = np.log1p(cost * grid), np.log1p(-cost * grid)
    stock = np.array([up, down])[:, None] * grid
    gross = (1 - grid) + stock
    reward, next_h = np.log(gross), stock / gross

    def best(values):
        return trade_max(values, log_ask, log_bid)

    def step(value, mode):
        if mode == "look":
            # V[i,j] knows today's return i and tomorrow's j. Average only
            # over the new return arriving after j, before choosing b.
            future = value.mean(axis=1)
            new = np.empty_like(value)
            for i in range(2):
                for j in range(2):
                    new[i, j] = best(reward[i] + np.interp(next_h[i], grid, future[j]))
            return new
        returns = reward + np.interp(next_h, grid, value)
        if mode == "info":
            return (best(returns[0]) + best(returns[1])) / 2
        return best(returns.mean(axis=0))

    def solve(mode):
        value = np.zeros((2, 2, size) if mode == "look" else size)
        for _ in range(max_steps):
            new = step(value, mode)
            gain = new - value
            lo, hi = gain.min(), gain.max()
            if not np.isfinite([lo, hi]).all():
                raise ArithmeticError(f"Non-finite Bellman increment in {mode}")
            if hi - lo <= tol:
                return (lo + hi) / 2
            value = new - new.flat[0]
        raise RuntimeError(f"{mode}, c={cost}, G={size} did not converge in "
                           f"{max_steps} steps (span {hi-lo:.3g}, tolerance {tol})")

    return np.array([solve(mode) for mode in ("none", "info", "look")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("up", type=float)
    parser.add_argument("down", type=float)
    parser.add_argument("costs", type=float, nargs="+")
    parser.add_argument("--grid", type=int, default=os.getenv("G", str(GRIDS[0])))
    args = parser.parse_args()
    for c in args.costs:
        try:
            w, one, two = rates(args.up, args.down, c, args.grid)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            parser.error(str(error))
        print(f"c={c:.4f} none={w:.10f} info={one:.10f} look={two:.10f} "
              f"dInfo={one-w:.10f} dLook-Info={two-one:z.10f}")
