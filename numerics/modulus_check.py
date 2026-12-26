"""Randomised cost-modulus checks with and without a cash account."""

import argparse

import numpy as np

from cost_budget import gamma_root


def check(trials, seed):
    if trials < 1:
        raise ValueError("Specify a positive number of trials")
    rng = np.random.Generator(np.random.PCG64(seed))
    worst = np.inf
    # Zero padding lets portfolios of different dimensions share a batch.
    for start in range(0, trials, 4096):
        n = min(4096, trials - start)
        dim = rng.integers(2, 6, size=(n, 1))
        active = np.arange(5) < dim
        risky = active.copy()
        risky[:, 0] = rng.random(n) < 0.5

        def weights():
            x = rng.random(active.shape)**rng.choice([1, 5], size=(n, 1))
            x[np.arange(n), rng.integers(dim[:, 0])] += 10 * (rng.random(n) < 0.3)
            x *= active
            return x / x.sum(axis=1, keepdims=True)

        h, b = weights(), weights()
        c1, c2 = np.sort(rng.uniform(0, 0.99, size=(2, n)), axis=0)

        def retention(c):
            rate = c[:, None] * risky
            return np.log(gamma_root(h, b, rate, rate))

        loss = retention(c1) - retention(c2)
        bound = (np.log1p(c2) - np.log1p(-c2)) - (np.log1p(c1) - np.log1p(-c1))
        slack = bound - loss
        if not np.isfinite(slack).all() or loss.min() < -1e-12 or slack.min() < -1e-12:
            raise ArithmeticError(f"Cost monotonicity or modulus failed, seed={seed}, batch={start}")
        worst = min(worst, float(slack.min()))
    return worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1:
        parser.error("Use a nonnegative seed and a positive number of trials")
    print(f"PCG64 seed={args.seed}, trades={args.trials}, "
          f"minimum modulus slack={check(args.trials, args.seed):.10g}")
