"""The character-level transformer of project 05, with a KV cache that has a fixed number of slots."""

import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def norm(x):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)


class Cache:
    """Keys and values of `slots` characters per layer, and what a policy may look at."""

    def __init__(self, layers, batch, heads, slots, size):
        self.slots, self.filled = slots, 0
        self.keys = np.zeros((layers, batch, heads, slots, size), dtype=np.float32)
        self.values = np.zeros_like(self.keys)
        self.position = np.zeros((layers, batch, slots), dtype=int)
        self.char = np.zeros((layers, batch, slots), dtype=int)
        self.attention = np.zeros((layers, batch, slots))  # received so far, summed over the heads


class Transformer:
    def __init__(self, weights, heads=4):
        self.w = {name: w.astype(np.float32) for name, w in weights.items()}
        self.context, self.dim = self.w["pos"].shape
        self.heads = heads
        self.layers = sum(name.startswith("qkv") for name in self.w)

    def new_cache(self, batch, slots):
        return Cache(self.layers, batch, self.heads, slots, self.dim // self.heads)

    def step(self, chars, now, cache, policy=None):
        """Read one character per text at position `now`, return the distribution of the next one.

        If the cache is full, the entry with the lowest policy score is overwritten for good.
        """
        w, batch, rows = self.w, len(chars), np.arange(len(chars))
        full = cache.filled == cache.slots
        cache.filled = used = min(cache.filled + 1, cache.slots)
        x = w["tok"][chars] + w["pos"][now]
        for i in range(self.layers):
            q, k, v = (norm(x) @ w[f"qkv{i}"]).reshape(batch, 3, self.heads, -1).swapaxes(0, 1)
            if full:
                slot = policy(cache.position[i], cache.char[i], cache.attention[i], now).argmin(axis=1)
            else:
                slot = np.full(batch, used - 1)
            cache.keys[i, rows, :, slot], cache.values[i, rows, :, slot] = k, v
            cache.position[i, rows, slot], cache.char[i, rows, slot] = now, chars
            cache.attention[i, rows, slot] = 0
            keys, values = cache.keys[i, :, :, :used], cache.values[i, :, :, :used]
            att = softmax((keys @ q[..., None])[..., 0] / np.float32(np.sqrt(q.shape[-1])))
            cache.attention[i, :, :used] += att.sum(axis=1)
            x = x + (att[:, :, None] @ values).reshape(batch, -1) @ w[f"proj{i}"]
            x = x + np.maximum(norm(x) @ w[f"up{i}"], 0) @ w[f"down{i}"]
        return softmax((norm(x) @ w["out"]).astype(np.float64))
