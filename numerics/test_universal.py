"""Independent checks for the Universal Kelly numerical examples. Run with unittest."""

from itertools import product
from math import log, log1p
import unittest

import numpy as np

from block_constant_check import best_first
from cost_budget import gamma_root
from horse_identity import markov_check, tax_check
from modulus_check import check as check_modulus
from side_info_dp import rates, trade_max
from timing_certificate_check import check as certificate
from timing_check import table
from timing_lookahead_policies import gains
from timing_market import COSTS, DOWN, GRIDS, UP, in_range, policy_rates
from timing_monte_carlo import log_growth, positions, simulate


class TimingTests(unittest.TestCase):
    def test_fast_trade_matches_separate_budget_solver(self):
        grid = np.linspace(0, 1, 21)
        shares = np.column_stack((1-grid, grid))
        rng = np.random.default_rng(406)
        for c in (0, 0.01, 0.2, 0.98):
            gamma = gamma_root(shares[:, None], shares[None, :], [0, c], [0, c])
            for _ in range(4):
                values = rng.normal(size=grid.size)
                direct = (np.log(gamma) + values).max(axis=1)
                fast = trade_max(values, np.log1p(c*grid), np.log1p(-c*grid))
                np.testing.assert_allclose(fast, direct, atol=1e-13, rtol=0)

    def test_discrete_information_order_against_dense_oracle(self):
        # Independent state convention: current information is known in the
        # current-signal value function. Average before interpolating for t+1.
        u, d, c = 1.47, 0.72, 0.26
        grid = np.linspace(0, 1, 17)
        shares = np.column_stack((1-grid, grid))
        charge = np.log(gamma_root(shares[:, None], shares[None, :], [0, c], [0, c]))
        answers = []
        for depth in range(3):
            states = list(product((u, d), repeat=depth))
            v = {s: np.zeros_like(grid) for s in states}
            for _ in range(3000):
                new = {}
                for s in states:
                    action = np.zeros_like(grid)
                    for fresh in (u, d):
                        x, *rest = (*s, fresh)
                        wealth = shares[:, 0] + x * shares[:, 1]
                        continuation = np.interp(x * grid / wealth, grid, v[tuple(rest)])
                        action += (np.log(wealth) + continuation)/2
                    new[s] = (charge + action).max(axis=1)
                delta = np.stack([new[s]-v[s] for s in states])
                if np.ptp(delta) <= 1e-12:
                    break
                v = new
            else:
                self.fail("Dense iteration failed to converge")
            answers.append(delta.mean())
        np.testing.assert_allclose(rates(u, d, c, len(grid)), answers, atol=2e-12, rtol=0)

    def test_frictionless_solution_on_other_markets(self):
        for u, d in ((1.62, 0.6), (1.9, 0.99), (1.01, 0.5)):
            actions = np.linspace(0, 1, 31)
            growth = np.log((1 + actions*(u-1))*(1 + actions*(d-1))) / 2
            np.testing.assert_allclose(rates(u, d, 0, 31),
                                       [growth.max(), log(u)/2, log(u)/2], atol=1e-13, rtol=0)

    def test_grid_sensitivity_and_policy_bounds(self):
        coarse, fine = (table(size) for size in GRIDS)
        self.assertLessEqual(abs(coarse-fine).max(), 1.1e-6)
        self.assertGreater(abs(coarse[:, 1]-fine[:, 1]).max(), 0)
        third = table(1601)
        self.assertLess(abs(third-fine).max(), abs(fine-coarse).max())
        other = table(61, 1.6, 0.7, [0, 0.12, 0.26])
        self.assertGreater(other[-1, 5], 0)
        self.assertFalse(np.allclose(fine, other))

    def test_invalid_inputs_and_no_convergence(self):
        for bad in (-0.1, 1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                rates(UP, DOWN, bad, 11)
        for bad in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                rates(UP, bad, 0, 11)
        with self.assertRaises(ValueError):
            rates(UP, DOWN, 0, 1)
        with self.assertRaises(RuntimeError):
            rates(UP, DOWN, 0.2, 51, max_steps=1)

    def test_certificate_at_and_outside_each_boundary(self):
        for u, d, c, index in ((UP, DOWN, 0.2, 1), (1.25, 0.6, 0.2, 0)):
            self.assertTrue(in_range(u, d, c))
            self.assertLess(max(certificate(u, d, c, 201)), 1e-12)
            self.assertFalse(in_range(u, d, c+0.01))
            self.assertGreater(certificate(u, d, c+0.01, 201)[index], 1e-6)

    def test_periodic_alternation_and_multiple_closed_classes(self):
        c = 0.17
        log_stock = log(UP*DOWN)/2
        alternate = (1,)*4 + (0,)*4
        avg = (log_stock - log1p(c) + log1p(-c)) / 2
        np.testing.assert_allclose(gains(alternate, UP, DOWN, c), avg, atol=1e-13, rtol=0)
        never_trade = (0,)*4 + (1,)*4
        np.testing.assert_allclose(gains(never_trade, UP, DOWN, c),
                                   [0, 0, log_stock, log_stock], atol=1e-13, rtol=0)

    def test_closed_forms_against_markov_rewards(self):
        signals = list(product(range(2), repeat=3))
        switch = tuple(int(i == 0) for _, i, j in signals)
        wait = tuple(int(i == 0) if i == j else held for held, i, j in signals)
        for c in COSTS:
            for bits, target in zip((switch, wait), policy_rates(UP, DOWN, c)):
                np.testing.assert_allclose(gains(bits, UP, DOWN, c), target, atol=1e-13, rtol=0)

    def test_first_purchase_and_short_paths(self):
        c = .2
        for bits in product((False, True), repeat=6):
            path = np.array(bits)
            for previous in (False, True):
                for mode, held in enumerate(positions(path, previous)):
                    # A scalar cash ledger, independent of the vectorised event counts.
                    stock, wealth = previous, 1.0
                    for i, up in enumerate(bits[:-1]):
                        action = up if mode == 0 or up == bits[i+1] else stock
                        if action != stock:
                            wealth *= 1/(1+c) if action else 1-c
                        if action:
                            wealth *= UP if up else DOWN
                        stock = action
                    actual = log_growth(held, path[:-1], previous, UP, DOWN, c)
                    self.assertAlmostEqual(actual, log(wealth), places=13)

    def test_random_stream_and_batch_boundaries(self):
        market = (UP, DOWN, 0.2)
        first = simulate(*market, 401, seed=3)
        for batch in (1, 19, 200):
            np.testing.assert_allclose(simulate(*market, 401, seed=3, batch=batch),
                                       first, atol=1e-14, rtol=0)
        self.assertFalse(np.array_equal(first, simulate(*market, 401, seed=4)))
        for seed in (1, 3, 42):
            np.testing.assert_allclose(simulate(*market, 250_000, seed),
                                       policy_rates(*market), atol=0.003, rtol=0)


class CostTests(unittest.TestCase):
    def test_vertices_and_cash(self):
        for c in (0, .05, .2, .9):
            for grid in (2, 17, 1001):
                self.assertAlmostEqual(best_first(0, c, grid), log1p(-c)-log1p(c), places=13)
                self.assertAlmostEqual(best_first(.5, c, grid), -log1p(c), places=13)
            a, b, fees = [1, 0], [0, 1], [0, c]
            self.assertAlmostEqual(gamma_root(a, b, fees, fees), 1/(1+c))
            self.assertAlmostEqual(gamma_root(b, a, fees, fees), 1-c)
            self.assertAlmostEqual(gamma_root(b, b, c, c), 1)

    def test_signed_budgets_give_same_retention_as_bisection(self):
        # The modulus proof treats each choice of buy/sell signs as one
        # linear budget. Include zero weights, ties, and full switches.
        portfolios = np.array([w for w in product(range(5), repeat=3) if sum(w) == 4]) / 4
        h, b = portfolios[:, None], portfolios[None, :]
        for cash in (False, True):
            risky = np.array([not cash, True, True])
            signs = np.array(list(product((-1, 1), repeat=3))) * risky
            for c in (0., .2, .75, .99):
                budgets = 1 + c * (portfolios @ signs.T)
                signed = (budgets[:, None, :] / budgets[None, :, :]).min(axis=-1)
                root = gamma_root(h, b, c*risky, c*risky)
                np.testing.assert_allclose(signed, root, rtol=2e-13, atol=0)

    def test_near_total_sale_cost(self):
        c = np.nextafter(1., 0.)
        actual = gamma_root([1, 0], [0, 1], c, c)
        np.testing.assert_allclose(actual, (1-c)/(1+c), rtol=1e-14, atol=0)

    def test_asymmetric_costs_and_invalid_bets(self):
        h = [1, 0]
        self.assertAlmostEqual(gamma_root(h, [0, 1], [0, 1.3], [.7, .5]), .3/2.3)
        for b in ([1, 1], [-1, 2], [0, np.nan]):
            with self.assertRaises(ValueError):
                gamma_root(h, b, 0, 0)
        with self.assertRaises(ValueError):
            gamma_root(h, h, 0, 1)

    def test_independent_race_and_bet_streams(self):
        def run(trials):
            a, b = np.random.SeedSequence(7).spawn(2)
            self.assertLess(tax_check(np.random.default_rng(a), trials), 1e-12)
            return markov_check(np.random.default_rng(b), 10000)
        self.assertEqual(run(10), run(900))
        for seed in (9, 17):
            self.assertGreaterEqual(check_modulus(500, seed), -1e-12)


if __name__ == "__main__":
    unittest.main()
