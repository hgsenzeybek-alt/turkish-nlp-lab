"""A small character-level transformer in NumPy, as in project 05, with a KV cache for whole batches."""

import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def norm(x):
    """RMS normalisation without weights. Returns the scale too, for the backward pass."""
    scale = np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)
    return x / scale, scale


def norm_back(grad, y, scale):
    return (grad - y * (y * grad).mean(axis=-1, keepdims=True)) / scale


class Transformer:
    def __init__(self, vocab, context, dim=64, layers=2, heads=4, seed=0):
        rng = np.random.default_rng(seed)
        self.context, self.dim, self.layers, self.heads = context, dim, layers, heads
        shapes = {"tok": (vocab, dim), "pos": (context, dim), "out": (dim, vocab)}
        for i in range(layers):
            shapes |= {f"qkv{i}": (dim, 3 * dim), f"proj{i}": (dim, dim),
                       f"up{i}": (dim, 4 * dim), f"down{i}": (4 * dim, dim)}
        self.w = {k: rng.normal(0, 0.02, s).astype(np.float32) for k, s in shapes.items()}
        self.mask = np.triu(np.full((context, context), -1e9, dtype=np.float32), 1)

    def n_params(self):
        return sum(w.size for w in self.w.values())

    def new_cache(self, batch):
        shape = (self.layers, 2, batch, self.heads, self.context, self.dim // self.heads)
        return np.zeros(shape, dtype=np.float32)

    def forward(self, ids, cache=None, start=0):
        """Logits for ids (batch, time). With a cache, ids continue texts of `start` characters."""
        w, tape = self.w, []
        batch, time = ids.shape
        end = start + time
        x = w["tok"][ids] + w["pos"][start:end]
        for i in range(self.layers):
            h, s1 = norm(x)
            qkv = (h @ w[f"qkv{i}"]).reshape(batch, time, 3, self.heads, -1).transpose(2, 0, 3, 1, 4)
            q, k, v = qkv
            if cache is not None:
                cache[i, 0, :, :, start:end], cache[i, 1, :, :, start:end] = k, v
                k, v = cache[i, 0, :, :, :end], cache[i, 1, :, :, :end]
            root = np.float32(np.sqrt(q.shape[-1]))
            att = softmax(q @ k.swapaxes(-1, -2) / root + self.mask[start:end, :end])
            a = (att @ v).transpose(0, 2, 1, 3).reshape(batch, time, -1)
            x = x + a @ w[f"proj{i}"]
            g, s2 = norm(x)
            u = np.maximum(g @ w[f"up{i}"], 0)
            x = x + u @ w[f"down{i}"]
            if cache is None:
                tape.append((h, s1, q, k, v, att, a, g, s2, u, root))
        y, s = norm(x)
        self.tape = (ids, tape, y, s)
        return y @ w["out"]

    def loss_and_grads(self, ids, targets, weight):
        """Cross-entropy in nats, averaged with `weight` (0 for characters that are not trained)."""
        p = softmax(self.forward(ids))
        batch, time = ids.shape
        rows = np.arange(batch)[:, None], np.arange(time), targets
        weight = (weight / weight.sum()).astype(np.float32)
        loss = -(np.log(p[rows] + 1e-12) * weight).sum()
        p[rows] -= 1
        _, tape, y, s = self.tape
        w, grads = self.w, {}

        def outer(left, right):
            return left.reshape(-1, left.shape[-1]).T @ right.reshape(-1, right.shape[-1])

        d = p * weight[..., None]
        grads["out"] = outer(y, d)
        dx = norm_back(d @ w["out"].T, y, s)
        for i in reversed(range(self.layers)):
            h, s1, q, k, v, att, a, g, s2, u, root = tape[i]
            grads[f"down{i}"] = outer(u, dx)
            du = (dx @ w[f"down{i}"].T) * (u > 0)
            grads[f"up{i}"] = outer(g, du)
            dx = dx + norm_back(du @ w[f"up{i}"].T, g, s2)
            grads[f"proj{i}"] = outer(a, dx)
            da = (dx @ w[f"proj{i}"].T).reshape(batch, time, self.heads, -1).transpose(0, 2, 1, 3)
            datt = da @ v.swapaxes(-1, -2)
            dscore = att * (datt - (att * datt).sum(axis=-1, keepdims=True)) / root
            dqkv = np.stack([dscore @ k, dscore.swapaxes(-1, -2) @ q, att.swapaxes(-1, -2) @ da])
            dqkv = dqkv.transpose(1, 3, 0, 2, 4).reshape(batch, time, -1)
            grads[f"qkv{i}"] = outer(h, dqkv)
            dx = dx + norm_back(dqkv @ w[f"qkv{i}"].T, h, s1)
        grads["pos"] = np.zeros_like(w["pos"])
        grads["pos"][:time] = dx.sum(axis=0)
        grads["tok"] = np.zeros_like(w["tok"])
        np.add.at(grads["tok"], ids, dx)
        return loss, grads
