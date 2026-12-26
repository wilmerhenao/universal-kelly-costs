"""Independent small-case checks for the finite-tree proof and its illustrations."""
from fractions import Fraction as F
from itertools import product
from math import log
import unittest

import numpy as np

from cost_budget import gamma_root
from learning_horizon import DOWN, P, UP, benchmarks, solve
from universal_figures import COST, GRID, binary_loss, cutoffs, race_growth


class PredictionBounds(unittest.TestCase):
    def test_raw_history_and_zero_probabilities(self):
        """Exact two-asset tree with a raw signal hidden by the labels.

        The two branch returns sum coordinatewise to one. Buy-and-hold
        wealth at a node therefore defines a consistent forecast mass Q.
        Under Q the expected next wealth ratio to buy-and-hold equals the
        current ratio less trading costs, so buy-and-hold is log optimal.
        """
        returns = ((F(3, 4), F(1, 4)), (F(1, 4), F(3, 4)))
        half = F(1, 2)
        c = F(1, 10)

        def visit(t, signal, holding, reference, mass, density, trade):
            if t == 4:
                ratio = sum(holding)/sum(reference)
                return mass*density*ratio, float(mass)*log(density*ratio)
            # The full past includes an initial bit unavailable to the forecaster.
            # In the second regime the next label is sometimes deterministic.
            p = (F(2, 3), F(1, 3)) if signal == 0 else (F(t % 2), F(1-t % 2))
            target = list(holding)
            if trade:
                j = int(p[1] > p[0])
                target[j] += holding[1-j]*(1-c)/(1+c)
                target[1-j] = F(0)
            value, logged = F(0), 0.
            for prob, z in zip(p, returns):
                if not prob:
                    continue
                child = tuple(b*x for b, x in zip(target, z))
                ref = tuple(b*x for b, x in zip(reference, z))
                q = sum(ref)/sum(reference)
                v, l = visit(t+1, signal, child, ref, mass*prob, density*q/prob, trade)
                value += v
                logged += l
            self.assertLessEqual(value, mass*density*sum(holding)/sum(reference))
            return value, logged

        start = (half, half)
        for signal, trade in product((0, 1), (False, True)):
            value, logged = visit(0, signal, start, start, F(1), F(1), trade)
            self.assertLessEqual(logged, 1e-14)
            if signal or trade:
                self.assertLess(value, 1)
            else:
                self.assertEqual(value, 1)

    def test_last_trade_via_budget_bisection(self):
        """Test the clipped derivative roots against a direct search on both sides."""
        prob = np.r_[0., np.linspace(.44, .66, 23), 1.]
        lower, upper = cutoffs(prob)
        self.assertTrue(np.all(lower <= upper))
        for h in (0., .1, 4/9, .5, 6/11, .8, 1.):
            chosen = np.clip(h, lower, upper)
            b = np.r_[chosen, h, np.linspace(0, 1, 2001)]
            targets = np.stack((1-b, b), axis=1)
            retention = gamma_root([1-h, h], targets, (0, COST), (0, COST))
            gains = (prob[:, None]*np.log(1-b+b*UP)
                     + (1-prob[:, None])*np.log(1-b+b*DOWN) + np.log(retention))
            np.testing.assert_allclose(gains.diagonal(), gains.max(axis=1), atol=2e-14, rtol=0)

    def test_cyclic_race_via_traded_dollars(self):
        """Invert the forecast, then pay the fee using the budget solver."""
        a = np.array([.6, .2, .2])
        b = np.array([.2, .6, .2])
        self.assertAlmostEqual(race_growth(a, 0.), race_growth(b, 0.))
        self.assertLess(race_growth(b, .15), 0.)
        self.assertGreater(race_growth(a, .15), 0.)
        for fee, q in product((0., .01, .15), (a, b, np.ones(3)/3)):
            holding = np.eye(3)
            forecasts = np.stack([np.roll(q, j) for j in range(3)])
            bets = forecasts / np.where(holding, 1-fee, 1+fee)
            bets /= bets.sum(axis=1, keepdims=True)
            retained = gamma_root(holding, bets, fee, fee)
            values = (forecasts*np.log(3*retained[:, None]*bets)).sum(axis=1)
            np.testing.assert_allclose(values, race_growth(q, fee), rtol=0, atol=2e-14)

    def test_log_loss_from_individual_paths(self):
        for n in range(1, 10):
            total = 0.
            for path in product((0, 1), repeat=n):
                prob, forecast, rises = 1., F(1), 0
                for t, up in enumerate(path):
                    prob *= P if up else 1-P
                    forecast *= F(1+(rises if up else t-rises), t+2)
                    rises += up
                total += prob*log(prob/forecast)
            self.assertAlmostEqual(total, binary_loss(n, P), places=12)

    def test_grid_loss_under_optimizing_law(self):
        for n, learn in product((1, 2, 5, 10), (False, True)):
            for m in (8, 32, 128):
                _, coarse = solve(n, m, COST, learn=learn)
                _, fine = solve(n, 8*m, COST, learn=learn)
                self.assertGreaterEqual(fine-coarse, -1e-13)
                bound = n*(.25+2.25*COST/(1-COST))/(2*m)
                self.assertLessEqual(fine-coarse, bound)

    def test_forced_trade_at_two_periods(self):
        informed, _ = solve(2, GRID, COST, learn=False)
        _, _, passive = benchmarks(2, GRID, COST)
        self.assertTrue(all((GRID*h).denominator != 1 for h in (F(4, 9), F(6, 11))))
        self.assertGreater(passive, informed)
        self.assertLess((passive-informed)*1e4/2, .003)


if __name__ == '__main__':
    unittest.main()
