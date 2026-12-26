"""Four ways to reshape a next-token distribution before drawing from it.

Every function takes distributions in the last axis and returns distributions of the same shape.
"""

import numpy as np


def renormalise(p):
    return p / p.sum(axis=-1, keepdims=True)


def temperature(p, t):
    """Below 1 the likely tokens gain and the unlikely ones lose, but nothing is ruled out."""
    if t == 0:
        return top_k(p, 1)
    logp = np.log(np.maximum(p, 1e-300)) / t
    return renormalise(np.exp(logp - logp.max(axis=-1, keepdims=True)))


def top_k(p, k):
    """Keep the k most likely tokens, however sure or unsure the model is."""
    rank = np.argsort(np.argsort(-p, axis=-1, kind="stable"), axis=-1)
    return renormalise(np.where(rank < k, p, 0))


def top_p(p, mass):
    """Keep the most likely tokens until together they hold at least `mass` (nucleus sampling)."""
    order = np.argsort(-p, axis=-1, kind="stable")
    ranked = np.take_along_axis(p, order, axis=-1)
    # A token stays if the ones before it have not reached the mass yet, so the first always stays.
    before = ranked.cumsum(axis=-1) - ranked
    keep = np.empty(p.shape, dtype=bool)
    np.put_along_axis(keep, order, before < mass, axis=-1)
    return renormalise(np.where(keep, p, 0))


def min_p(p, share):
    """Keep the tokens that are at least `share` times as likely as the most likely one."""
    return renormalise(np.where(p >= share * p.max(axis=-1, keepdims=True), p, 0))


def draw(p, rng):
    """One token per row."""
    edges = p.cumsum(axis=-1)
    return (edges <= rng.random((len(p), 1)) * edges[:, -1:]).sum(axis=-1)
