"""The small character-level transformer of project 05, reduced to what generation needs."""

import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def norm(x):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)


class Transformer:
    def __init__(self, weights, heads=4):
        self.w = {name: w.astype(np.float32) for name, w in weights.items()}
        self.context, self.dim = self.w["pos"].shape
        self.heads = heads
        self.layers = sum(name.startswith("qkv") for name in self.w)
        self.mask = np.triu(np.full((self.context, self.context), -1e9, dtype=np.float32), 1)

    def new_cache(self, batch):
        """Room for the keys and values of every layer, so that old characters are not recomputed."""
        shape = (self.layers, 2, batch, self.heads, self.context, self.dim // self.heads)
        return np.zeros(shape, dtype=np.float32)

    def probs(self, ids, cache=None, start=0):
        """Next-character distributions for ids (batch, time), which continue `start` cached ones."""
        w, (batch, time) = self.w, ids.shape
        end = start + time
        x = w["tok"][ids] + w["pos"][start:end]
        for i in range(self.layers):
            qkv = (norm(x) @ w[f"qkv{i}"]).reshape(batch, time, 3, self.heads, -1)
            q, k, v = qkv.transpose(2, 0, 3, 1, 4)
            if cache is not None:
                cache[i, 0, :, :, start:end], cache[i, 1, :, :, start:end] = k, v
                k, v = cache[i, 0, :, :, :end], cache[i, 1, :, :, :end]
            scores = q @ k.swapaxes(-1, -2) / np.float32(np.sqrt(q.shape[-1]))
            a = softmax(scores + self.mask[start:end, :end]) @ v
            x = x + a.transpose(0, 2, 1, 3).reshape(batch, time, -1) @ w[f"proj{i}"]
            x = x + np.maximum(norm(x) @ w[f"up{i}"], 0) @ w[f"down{i}"]
        return softmax((norm(x) @ w["out"]).astype(np.float64))
