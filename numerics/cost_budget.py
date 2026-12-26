"""Independent numerical solution of the self-financing equation, batched over trades."""

import numpy as np


def gamma_root(h, b, beta, sigma):
    """Return wealth retained under separable buy/sell rates. The last axis indexes assets."""
    h, b, beta, sigma = np.broadcast_arrays(*[np.asarray(x, dtype=float)
                                               for x in (h, b, beta, sigma)])
    if not all(np.isfinite(x).all() and (x >= 0).all() for x in (h, b, beta, sigma)):
        raise ValueError("Weights and rates must be finite and nonnegative")
    if (sigma >= 1).any():
        raise ValueError("Selling rates must be less than one")
    for weights in (h, b):
        if not np.allclose(weights.sum(axis=-1), 1, atol=1e-13, rtol=0):
            raise ValueError("Portfolio weights must sum to one")

    # Write d^- = d^+ - d. Move the proceeds of selling h to the right.
    # Subtracting the entire budget from 1 loses significant digits when
    # a selling rate is close to one and the new portfolio is very small.
    bid = 1 - sigma
    cash = (bid*h).sum(axis=-1)
    unit = (bid*b).sum(axis=-1)

    def spent(g):
        purchases = np.maximum(g[..., None]*b - h, 0)
        return g*unit + ((beta + sigma)*purchases).sum(axis=-1)

    lo, hi = np.zeros_like(cash), np.ones_like(cash)
    for _ in range(256):
        mid = (lo + hi) / 2
        affordable = spent(mid) <= cash
        lo, hi = np.where(affordable, mid, lo), np.where(affordable, hi, mid)
        if np.all(hi - lo <= 2*np.finfo(float).eps*hi):
            break
    else:
        raise ArithmeticError("Budget bisection failed to reach relative precision")
    # No trade, or zero fees on all traded assets, retains exactly one.
    free = np.all(((b <= h) | (beta == 0)) & ((b >= h) | (sigma == 0)), axis=-1)
    gamma = np.where(free, 1.0, (lo + hi) / 2)
    if not np.allclose(spent(gamma), cash, atol=2e-14, rtol=0):
        raise ArithmeticError("Trade failed the self-financing check")
    return gamma
