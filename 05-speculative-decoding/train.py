"""Train the target model and write weights.npz. Takes 20 to 25 minutes on two cores."""

import numpy as np

from experiment import ALPHABET, LENGTH, WEIGHTS, encode, load_texts
from model import Transformer

STEPS = 5000


def train(model, ids, steps, batch=32, peak=3e-3, seed=0):
    """Adam with a short warm-up and a cosine decay."""
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(w) for k, w in model.w.items()}
    v = {k: np.zeros_like(w) for k, w in model.w.items()}
    for step in range(1, steps + 1):
        at = rng.integers(0, len(ids) - model.context - 1, batch)[:, None] + np.arange(model.context)
        loss, grads = model.loss_and_grads(ids[at], ids[at + 1])
        rate = peak * min(step / 100, 0.5 + 0.5 * np.cos(np.pi * step / steps))
        clip = min(1, 1 / np.sqrt(sum((g * g).sum() for g in grads.values())))
        for k, g in grads.items():
            g = g * clip
            m[k] += 0.1 * (g - m[k])
            v[k] += 0.01 * (g * g - v[k])
            model.w[k] -= (rate * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.99**step)) + 1e-8)).astype(np.float32)
        if step % 250 == 0:
            print(f"  step {step}, training loss {loss / np.log(2):.2f} bits per character", flush=True)


if __name__ == "__main__":
    text = load_texts()[0]
    model = Transformer(len(ALPHABET), context=LENGTH)
    train(model, encode(text), STEPS)
    # Half precision keeps the file small. The experiment uses these rounded weights as well.
    np.savez_compressed(WEIGHTS, **{k: w.astype(np.float16) for k, w in model.w.items()})
