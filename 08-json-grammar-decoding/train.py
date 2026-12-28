"""Train the model and write its weights at several moments of the training to weights.npz."""

import sys
import time
from pathlib import Path

import numpy as np

from grammar import END
from model import Transformer
from words import ALPHABET, CONTEXT, WIDTH, encode, prompt, read

HERE = Path(__file__).parent
STEPS, SAVE_AT, BATCH, PEAK = 4000, [100, 150, 250, 500, 4000], 64, 3e-3


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
    # One line per word with its most frequent analysis. "_" fills the lines, END closes the answer.
    lines = [prompt(w) + a.most_common(1)[0][0] + END for w, a in read(data, "train").items()]
    size = max(map(len, lines))
    ids = np.array([encode(line.ljust(size, "_")) for line in lines])
    weight = np.array([[WIDTH <= t < len(line) - 1 for t in range(size - 1)] for line in lines])
    print(f"{len(lines):,} words, up to {size} characters", flush=True)
    model, rng, start = Transformer(len(ALPHABET), CONTEXT), np.random.default_rng(0), time.time()
    m = {k: np.zeros_like(w) for k, w in model.w.items()}
    v = {k: np.zeros_like(w) for k, w in model.w.items()}
    saved = {}
    for step in range(1, STEPS + 1):
        at = rng.integers(0, len(ids), BATCH)
        loss, grads = model.loss_and_grads(ids[at, :-1], ids[at, 1:], weight[at])
        rate = PEAK * min(step / 100, 0.5 + 0.5 * np.cos(np.pi * step / STEPS))
        clip = min(1, 1 / np.sqrt(sum((g * g).sum() for g in grads.values())))
        for k, g in grads.items():
            g = g * clip
            m[k] += 0.1 * (g - m[k])
            v[k] += 0.01 * (g * g - v[k])
            model.w[k] -= (rate * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.99**step)) + 1e-8)).astype(np.float32)
        if step in SAVE_AT:
            # Half precision keeps the file small. The experiment uses these rounded weights as well.
            saved |= {f"{step}/{k}": w.astype(np.float16) for k, w in model.w.items()}
        if step % 100 == 0:
            print(f"step {step}, loss {loss / np.log(2):.3f} bits per character, {time.time() - start:.0f} s", flush=True)
    np.savez_compressed(HERE / "weights.npz", **saved)


if __name__ == "__main__":
    main()
