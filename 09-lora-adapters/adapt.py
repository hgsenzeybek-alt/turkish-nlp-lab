"""Three ways to adapt a trained model: change all weights, only the letter tables, or add LoRA."""

import numpy as np

from model import loss_and_grads

TABLES = ["tok", "out"]  # one row (or column) per character: how it is read and how it is written


class Full:
    """Ordinary fine-tuning. The trained numbers are changes that are added to the base weights."""

    def __init__(self, base, names=None):
        self.base = base
        self.params = {name: np.zeros_like(base[name]) for name in names or base}

    def weights(self):
        return self.base | {name: self.base[name] + change for name, change in self.params.items()}

    def grads(self, grads):
        return {name: grads[name] for name in self.params}

    def size(self):
        return sum(p.size for p in self.params.values())


class Lora(Full):
    """The change of each matrix (n, m) is a product of a thin (n, rank) and a flat (rank, m) matrix.

    The flat one starts at zero, so that the adapted model starts out equal to the base model.
    """

    def __init__(self, base, rank, seed=0):
        self.base, self.params = base, {}
        self.names = [name for name in base if name not in TABLES + ["pos"]]
        rng = np.random.default_rng(seed)
        for name in self.names:
            n, m = base[name].shape
            self.params[name, "A"] = rng.normal(0, 1 / np.sqrt(n), (n, rank)).astype(np.float32)
            self.params[name, "B"] = np.zeros((rank, m), dtype=np.float32)

    def weights(self):
        return self.base | {name: self.base[name] + self.params[name, "A"] @ self.params[name, "B"]
                            for name in self.names}

    def grads(self, grads):
        """Chain rule: the gradient of the full matrix is all that is needed."""
        out = {}
        for name in self.names:
            out[name, "A"] = grads[name] @ self.params[name, "B"].T
            out[name, "B"] = self.params[name, "A"].T @ grads[name]
        return out


def train(method, ids, rate, steps, score, every=25, batch=16, length=128, seed=0):
    """Adam with warm-up and cosine decay. Returns the weights with the best score on the way."""
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(p) for k, p in method.params.items()}
    v = {k: np.zeros_like(p) for k, p in method.params.items()}
    best, best_weights, best_step = score(method.weights()), method.weights(), 0
    for step in range(1, steps + 1):
        at = rng.integers(0, len(ids) - length, batch)[:, None] + np.arange(length)
        grads = method.grads(loss_and_grads(method.weights(), ids[at], ids[at + 1])[1])
        now = rate * min(step / 20, 0.5 + 0.5 * np.cos(np.pi * step / steps))
        clip = min(1, 1 / np.sqrt(sum((g * g).sum() for g in grads.values())))
        for k, g in grads.items():
            m[k] += 0.1 * (g * clip - m[k])
            v[k] += 0.01 * ((g * clip) ** 2 - v[k])
            change = now * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.99**step)) + 1e-8)
            method.params[k] -= change.astype(np.float32)
        if step % every == 0 and (new := score(method.weights())) < best:
            best, best_weights, best_step = new, method.weights(), step
    return best_weights, best, best_step
