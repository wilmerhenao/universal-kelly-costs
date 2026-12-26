"""Check the horse-race tax identity and stationary growth for a Markov race."""

import argparse

import numpy as np

from cost_budget import gamma_root


def tax_check(rng, trials):
    if trials < 1:
        raise ValueError("Specify a positive number of trials")
    worst = 0.0
    for d, count in zip(range(2, 7), rng.multinomial(trials, np.full(5, 0.2))):
        if not count:
            continue
        bets = rng.dirichlet(np.ones(d), size=count)
        h = np.eye(d)[rng.integers(d, size=count)]
        beta = rng.uniform(0, 0.5, bets.shape)
        sigma = rng.uniform(0, 0.9, bets.shape)
        retained = gamma_root(h, bets, beta, sigma)
        lam = np.where(h == 1, 1 - sigma, 1 + beta)
        q = lam * bets
        q /= q.sum(axis=1, keepdims=True)
        # A repeat winner incurs zero tax. Check all possible next winners.
        tax = np.log(lam) - np.log1p(-(sigma*h).sum(axis=1, keepdims=True))
        err = np.log(bets) + np.log(retained[:, None]) - (np.log(q) - tax)
        np.testing.assert_allclose(err, 0, atol=1e-12, rtol=0)
        worst = max(worst, float(abs(err).max()))
    return worst


def inverse_bets(P, c):
    """Each row is the conditional law given the previous winner."""
    lam = np.full(P.shape, 1.0 + c)
    np.fill_diagonal(lam, 1.0 - c)
    bets = P / lam
    return bets / bets.sum(axis=1, keepdims=True)


def markov_check(rng, periods):
    if periods < 1:
        raise ValueError("Specify a positive simulation length")
    P = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]])
    odds = np.array([2.5, 3.0, 4.0])
    cost = 0.05
    d = len(P)
    pi = np.linalg.solve(np.eye(d) - P.T + np.ones_like(P), np.ones(d))
    np.testing.assert_allclose(pi @ P, pi, atol=1e-14, rtol=0)
    W0 = pi @ (P * np.log(P * odds)).sum(axis=1)
    switch = 1 - pi @ P.diagonal()
    exact = W0 - (np.log1p(cost) - np.log1p(-cost))*switch

    # Only the previous winner affects the bet. Solve each budget once.
    bets = inverse_bets(P, cost)
    retained = gamma_root(np.eye(d), bets, cost, cost)
    reward = np.log(retained[:, None]*bets*odds)
    np.testing.assert_allclose(pi @ (P*reward).sum(axis=1), exact, atol=1e-14, rtol=0)
    cumulative = P.cumsum(axis=1)
    cumulative[:, -1] = 1.0
    winner = rng.choice(d, p=pi)
    total = 0.0
    for u in rng.random(periods):
        new = cumulative[winner].searchsorted(u, side="right")
        total += reward[winner, new]
        winner = new
    return total / periods, exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--periods", type=int, default=400_000)
    args = parser.parse_args()
    if args.seed < 0 or min(args.periods, args.trials) < 1:
        parser.error("Use a nonnegative seed and positive counts")
    # Changing the number of identity checks must not change the simulated race.
    children = np.random.SeedSequence(args.seed).spawn(2)
    bets_rng, race_rng = [np.random.Generator(np.random.PCG64(s)) for s in children]
    err = tax_check(bets_rng, args.trials)
    print(f"PCG64 seed={args.seed}, bets={args.trials}, maximum tax error={err:.3g}")
    example = inverse_bets(np.full((3, 3), 1/3), 0.2)[0]
    np.testing.assert_allclose(example, [3/7, 2/7, 2/7], atol=1e-14, rtol=0)
    estimate, exact = markov_check(race_rng, args.periods)
    print(f"Markov race: periods={args.periods}, MC {estimate:.10f}, stationary {exact:.10f}")


if __name__ == "__main__":
    main()
