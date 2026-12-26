"""Finite-horizon log wealth for the learning example. Requires Python 3 and NumPy.

Run with --check for direct Bellman comparisons. No Monte Carlo sampling.
Positive grid sizes must be even because the initial stock weight is 1/2.
"""
import argparse
from math import comb, log
from pathlib import Path
import numpy as np

UP, DOWN, P = 1.20, 0.80, 0.55


def budget(h, b, c):
    """Log fraction retained. A purchase pays the ask and a sale receives the bid."""
    sign = np.where(b >= h, c, -c)
    return np.log1p(sign*h) - np.log1p(sign*b)


def buy_sell_indices(values, coords, c):
    """Best index on either side of each incoming holding in linear time per row."""
    # Smallest index on a flat segment for sales, largest for purchases.
    b, h, lower, upper = coords
    j = np.arange(b.size)
    sale = values - np.log1p(-c*b)
    buy = values - np.log1p(c*b)
    left = np.maximum.accumulate(sale, axis=1)
    right = np.maximum.accumulate(buy[:, ::-1], axis=1)[:, ::-1]
    lo = np.maximum.accumulate(np.where(sale > np.pad(left[:, :-1], ((0, 0), (1, 0)),
                                                      constant_values=-np.inf), j, 0), axis=1)
    hi = np.minimum.accumulate(np.where(buy > np.pad(right[:, 1:], ((0, 0), (0, 1)),
                                                    constant_values=-np.inf), j, b.size-1)[:, ::-1],
                               axis=1)[:, ::-1]
    sell_value = left[:, lower] + np.log1p(-c*h)
    buy_value = right[:, upper] + np.log1p(c*h)
    return np.where(sell_value >= buy_value, lo[:, lower], hi[:, upper])


def solve(n, m, c, learn=True, brute=False):
    """Optimize under the Laplace law or P, evaluate that policy under P.

    Each row corresponds to a count of past up moves. Within a row the
    columns are holdings after an up move, after a down move, and at entry.
    The known-law problem needs just one row. The final value has no exit fee.
    """
    if not (n >= 1 and m >= 2 and m % 2 == 0 and 0 <= c < 1):
        raise ValueError('Check horizon, even grid size and fee')
    b = np.linspace(0., 1., m+1)
    up, down = 1 + (UP-1)*b, 1 + (DOWN-1)*b
    h = np.clip(np.r_[b*UP/up, b*DOWN/down, .5], 0., 1.)
    coords = b, h, b.searchsorted(h, side='right')-1, b.searchsorted(h)
    size = b.size
    opt = val = np.zeros((n+1 if learn else 1, h.size))
    for t in reversed(range(n)):
        prob = (np.arange(t+1)[:, None]+1)/(t+2) if learn else P

        def continuation(v, q):
            u = v[1:, :size] if learn else v[:, :size]
            d = v[:-1, size:2*size] if learn else v[:, size:2*size]
            return q*(np.log(up)+u) + (1-q)*(np.log(down)+d)

        gains = continuation(opt, prob)
        true_gains = continuation(val, P)
        if brute:
            all_values = gains[:, None, :] + budget(h[:, None], b, c)
            choice = all_values.argmax(axis=2)
        else:
            choice = buy_sell_indices(gains, coords, c)
        fee = budget(h, b[choice], c)
        opt = np.take_along_axis(gains, choice, axis=1) + fee
        val = np.take_along_axis(true_gains, choice, axis=1) + fee
    return float(val[0, -1]), float(opt[0, -1])


def benchmarks(n, m, c):
    b = np.linspace(0., 1., m+1)
    up, down = 1+(UP-1)*b, 1+(DOWN-1)*b
    reset = P*budget(b*UP/up, b, c) + (1-P)*budget(b*DOWN/down, b, c)
    constant = budget(.5, b, c) + n*(P*np.log(up)+(1-P)*np.log(down)) + (n-1)*reset
    passive = sum(comb(n, k)*P**k*(1-P)**(n-k)*log(.5+.5*UP**k*DOWN**(n-k))
                  for k in range(n+1))
    return float(constant[m//2]), float(constant.max()), passive


def check():
    for n in (1, 2, 5, 9):
        for c in (0., .003, .01, .20):
            for learn in (False, True):
                a = solve(n, 24, c, learn)
                b = solve(n, 24, c, learn, brute=True)
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
            oracle, _ = solve(n, 24, c, False)
            kelly, fixed, _ = benchmarks(n, 24, c)
            if fixed > oracle+1e-12 or (c == 0 and abs(oracle-kelly) > 1e-12):
                raise AssertionError((n, c, fixed, oracle, kelly))
    print('Direct maximization and constant-weight checks passed.')


def compare_table(rows):
    """Read manuscript entries only after the calculation has finished."""
    source = Path(__file__).resolve().parents[1] / 'reference' / 'table-I.csv'
    published = np.loadtxt(source, delimiter=',', skiprows=1)
    np.testing.assert_array_equal(np.round(rows, 2), published)
    print('All learning table entries agree at the displayed precision.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--grid', type=int, default=4000, help='number of equal intervals')
    parser.add_argument('--horizons', nargs='+', type=int, default=[10, 50, 100, 200])
    parser.add_argument('--cost', type=float, default=.01)
    args = parser.parse_args()
    if args.check:
        check()
    print('Units: 10000 times expected log wealth per period.')
    print('n   known    learned    Kelly   best-fixed   passive    average-gap')
    computed = []
    for n in args.horizons:
        known, _ = solve(n, args.grid, args.cost, learn=False)
        learned, _ = solve(n, args.grid, args.cost)
        kelly, fixed, passive = benchmarks(n, args.grid, args.cost)
        rows = known, learned, kelly, fixed, passive, known-learned
        computed.append([n, *(1e4*x/n for x in (known, learned, known-learned, kelly, passive))])
        print(n, *(f'{1e4*x/n:.5f}' for x in rows), flush=True)
        if args.check and args.cost == .01 and n in (10, 50, 100, 200):
            np.testing.assert_allclose(kelly, fixed, rtol=0, atol=1e-12)
    if (args.check and args.grid == 4000 and args.cost == .01
            and args.horizons == [10, 50, 100, 200]):
        compare_table(computed)
