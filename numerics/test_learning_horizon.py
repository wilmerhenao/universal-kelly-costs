"""Checks for the finite-horizon example, the coding bound and the rounding reserve."""
from fractions import Fraction as F
from itertools import product
from math import comb, log
import unittest

import numpy as np

from cost_budget import gamma_root
from learning_horizon import DOWN, P, UP, benchmarks, solve


class FiniteHorizon(unittest.TestCase):
    def test_direct_tree(self):
        """Solve small nonrecombining trees with the full self-financing equation."""
        grid = np.linspace(0, 1, 5)
        for c, learn in product((.01, .2), (False, True)):
            def node(history, h):
                t = len(history)
                if t == 3:
                    return 0., 0.
                q = (1 + history.count(UP))/(t+2) if learn else P
                targets = np.stack((1-grid, grid), axis=1)
                fees = (0., c)
                retention = gamma_root([1-h, h], targets, fees, fees)
                choices = []
                for b, gamma in zip(grid, retention):
                    def branch(x):
                        gross = 1-b+b*x
                        future = node(history+(x,), b*x/gross)
                        return np.log(gamma*gross)+np.asarray(future)
                    u, d = branch(UP), branch(DOWN)
                    choices.append((P*u[0]+(1-P)*d[0], q*u[1]+(1-q)*d[1]))
                return max(choices, key=lambda row: row[1])

            np.testing.assert_allclose(solve(3, 4, c, learn), node((), .5),
                                       rtol=0, atol=1e-12)

    def test_laplace(self):
        """Normalize the forecast and check its excess over every fitted context."""
        for n in range(1, 7):
            for r in range(min(n, 3)):
                mass = F(0)
                for seq in product((0, 1), repeat=n):
                    q = F(1, 2**r)
                    counts = {}
                    for i in range(r, n):
                        pair = counts.setdefault(seq[i-r:i], [0, 0])
                        q *= F(pair[seq[i]]+1, sum(pair)+2)
                        pair[seq[i]] += 1
                    mass += q
                    likelihood = F(1)
                    for left, right in counts.values():
                        size = left+right
                        likelihood *= F(left**left * right**right, size**size)
                    self.assertLessEqual(likelihood, q * 2**r * (n+1)**(2**r))
                self.assertEqual(mass, 1)

    def test_reserve(self):
        """Check one induction step in exact dollars, including returns with zeros."""
        simplex = [tuple(F(v, 4) for v in w) for w in product(range(5), repeat=3)
                   if sum(w) == 4]
        for c in (F(0), F(1, 100), F(9, 10)):
            g = (1-c)/(1+c)
            for x, y, portfolio in product(simplex, repeat=3):
                error = max(abs(i-j) for i, j in zip(x, y))
                scale = 1/(1+3*error/g**2)
                reserve = (1-scale)*g/3
                # A unit simulated account holding the target can make this trade
                # for free. This is the largest possible post-trade simulated budget.
                funded = [(scale*b+reserve)*i for b, i in zip(portfolio, x)]
                needed = [scale*b*j for b, j in zip(portfolio, y)]
                fee = c*sum(abs(v-w) for v, w in zip(funded, needed))
                self.assertGreaterEqual(sum(funded), sum(needed)+fee)

    def test_no_cost_learning(self):
        # With zero fees the Laplace forecast gives the clipped one-step Kelly rule.
        for n in (2, 5, 10):
            expected = 0.
            for t in range(n):
                for k in range(t+1):
                    q = (k+1)/(t+2)
                    b = min(1., max(0., (q*(UP-1)+(1-q)*(DOWN-1))/((UP-1)*(1-DOWN))))
                    mean = P*log(1-b+b*UP)+(1-P)*log(1-b+b*DOWN)
                    expected += comb(t, k)*P**k*(1-P)**(t-k)*mean
            # All denominators through 11 divide 27720.
            self.assertAlmostEqual(solve(n, 27720, 0.)[0], expected, places=11)
            self.assertAlmostEqual(solve(n, 100, 0., False)[0], benchmarks(n, 100, 0.)[0])


if __name__ == '__main__':
    unittest.main()
