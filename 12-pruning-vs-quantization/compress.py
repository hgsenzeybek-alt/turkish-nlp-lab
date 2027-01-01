"""Two ways to make a model smaller: round its weights, or remove some of them. Both can be combined."""

import numpy as np

from model import forward

BLOCK = 32  # so many neighbouring weights share one scale, as in common file formats for local LLMs
SCALE = 16 / BLOCK  # a scale is a 16-bit number, which makes half a bit per weight


def fit_scales(values, bits, importance, tries=24):
    """The scale for each block that gives the smallest squared rounding error.

    A small scale cuts off the largest weights of a block, but rounds all others more finely.
    """
    values, importance = blocks(values), blocks(importance)
    largest = np.abs(values).max(axis=1, keepdims=True) + 1e-12
    best, least = largest, np.full_like(largest, np.inf)
    for share in np.linspace(0.15, 1, tries, dtype=np.float32):
        scale = share * largest / (2 ** (bits - 1) - 0.5)
        error = (importance * (to_grid(values, scale, bits) - values) ** 2).sum(axis=1, keepdims=True)
        best, least = np.where(error < least, scale, best), np.minimum(error, least)
    return best


def blocks(values):
    """A flat list of weights in rows of 32, filled up with zeros."""
    return np.pad(values, (0, -len(values) % BLOCK)).reshape(-1, BLOCK)


def to_grid(values, scale, bits):
    """Round to 2**bits evenly spaced numbers. They lie around zero, zero itself is not one of them."""
    top = 2 ** (bits - 1) - 0.5
    return np.clip(np.floor(values / scale) + 0.5, -top, top) * scale


def round_to(values, scale, bits):
    return to_grid(blocks(values), scale, bits).ravel()[: len(values)].astype(np.float32)


def position_bits(share):
    """Bits per weight to note which ones are left, if they are spread at random. No code needs less."""
    if not 0 < share < 1:
        return 0.0
    return float(-share * np.log2(share) - (1 - share) * np.log2(1 - share))


def pruned_size(share, bits):
    """Bits per original weight when only a share of them is kept."""
    return share * (bits + SCALE) + position_bits(share)


def share_for(size, bits):
    """How many weights can stay if the model may have `size` bits per original weight."""
    if size >= bits + SCALE:
        return 1.0
    low, high = 0.0, 1 / (1 + 2 ** -(bits + SCALE))  # the size only grows up to this share
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if pruned_size(middle, bits) <= size else (low, middle)
    return low


def input_strength(w, x):
    """Mean squared input of every row of every matrix. Weights with strong inputs matter more."""
    _, (tape, y, _) = forward(w, x)
    mean = lambda a: (a.reshape(-1, a.shape[-1]) ** 2).mean(axis=0)
    strength = {name: np.ones(len(p), dtype=np.float32) for name, p in w.items()}
    strength["out"] = mean(y)
    for i, (h, _, _, _, _, _, a, g, _, u, _) in enumerate(tape):
        strength |= {f"qkv{i}": mean(h), f"proj{i}": mean(a), f"up{i}": mean(g), f"down{i}": mean(u)}
    return strength


def strongest(score, share):
    """Mask of the given share of entries with the highest scores."""
    keep = np.zeros(score.size, dtype=bool)
    keep[np.argsort(-score, axis=None, kind="stable")[: int(share * score.size + 1e-6)]] = True
    return keep.reshape(score.shape)


def choose(w, strength, method, size, bits):
    """Masks of the weights that stay, so that the model has at most `size` bits per original weight."""
    keep = {name: np.ones(p.shape, dtype=bool) for name, p in w.items()}
    if method == "weights":
        share = share_for(size, bits)
        for name, p in w.items():
            keep[name] = strongest(p * p * strength[name][:, None], share)
    if method == "neurons":  # whole rows, so their positions cost nothing
        inner = [name for name in w if name.startswith("down")]
        total = sum(p.size for p in w.values())
        removable = sum(w[name].size + w["up" + name[4:]].size for name in inner)
        share = min(1, max(0, 1 - (total - size * total / (bits + SCALE)) / removable))
        for name in inner:
            stay = strongest(strength[name] * (w[name] ** 2).sum(axis=1), share)
            keep[name] = np.repeat(stay[:, None], w[name].shape[1], axis=1)
            keep["up" + name[4:]] = np.repeat(stay[None], w["up" + name[4:]].shape[0], axis=0)
    return keep


def shrink(w, strength, keep, bits, scales=None):
    """Round the weights that stay and set the others to zero. Returns the scales as well."""
    small, used = {}, {}
    for name, p in w.items():
        # Neighbours in a block belong to the same output. The two lookup tables are stored by row.
        turn = (lambda a: a) if name in ("tok", "pos") else np.transpose
        mask, importance = turn(keep[name]), turn(np.broadcast_to(strength[name][:, None], p.shape))
        values, new = turn(p)[mask], np.zeros(mask.shape, dtype=np.float32)
        used[name] = scales[name] if scales else fit_scales(values, bits, importance[mask])
        new[mask] = round_to(values, used[name], bits)
        small[name] = turn(new)
    return small, used


def file_size(keep, bits, positions=True):
    """Bits per original weight, counted from the masks themselves."""
    total = sum(k.size for k in keep.values())
    return sum(k.sum() * (bits + SCALE) + positions * k.size * position_bits(k.mean()) for k in keep.values()) / total
