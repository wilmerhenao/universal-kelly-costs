"""Paired simulation of the two explicit timing policies, both starting in cash."""

import argparse

import numpy as np

from timing_market import COSTS, DOWN, UP, policy_rates, validate


def positions(draws, inherited=False):
    """Each Boolean is an up move. The final draw supplies tomorrow's signal only."""
    today = draws[:-1]
    # On unequal signals keep the most recent position. Index zero denotes the
    # holding inherited from before the first simulated period of this batch.
    resets = np.where(today == draws[1:], np.arange(1, len(draws)), 0)
    look = np.r_[inherited, today][np.maximum.accumulate(resets)]
    return today, look


def log_growth(held, up_move, previous, up, down, c):
    before = np.r_[previous, held[:-1]]
    buys = np.count_nonzero(held & ~before)
    sales = np.count_nonzero(before & ~held)
    wins = np.count_nonzero(held & up_move)
    losses = np.count_nonzero(held) - wins
    return (wins*np.log(up) + losses*np.log(down)
            - buys*np.log1p(c) + sales*np.log1p(-c))


def simulate(up, down, c, periods, seed, batch=100_000):
    validate(up, down, c)
    if periods < 1 or batch < 1:
        raise ValueError("Periods and batch size must be positive")
    rng = np.random.Generator(np.random.PCG64(seed))
    today = rng.random() < 0.5
    previous = [False, False]
    total = np.zeros(2)
    for start in range(0, periods, batch):
        # Reuse the last draw across batches. Never redraw tomorrow's return.
        count = min(batch, periods - start)
        draws = np.r_[today, rng.random(count) < 0.5]
        for i, held in enumerate(positions(draws, previous[1])):
            total[i] += log_growth(held, draws[:-1], previous[i], up, down, c)
            previous[i] = held[-1]
        today = draws[-1]
    return total / periods


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--periods", type=int, default=4_000_000)
    parser.add_argument("--up", type=float, default=UP)
    parser.add_argument("--down", type=float, default=DOWN)
    parser.add_argument("--cost", type=float, default=COSTS[-1])
    args = parser.parse_args()
    market = (args.up, args.down, args.cost)
    try:
        estimate = simulate(*market, args.periods, args.seed)
    except ValueError as error:
        parser.error(str(error))
    print(f"PCG64 seed={args.seed}, periods={args.periods}, U,D,c={market}")
    for name, actual, exact in zip(("Current signal", "Look-ahead policy"),
                                    estimate, policy_rates(*market)):
        print(f"{name}: MC {actual:.10f}, closed form {exact:.10f}, error {actual-exact:+.3g}")
