"""Train all models. Writes the scores of all seeds to scores.npz and the weights of the first to models.npz."""

import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

from model import loss_and_grads, new_model
from texts import ALPHABET, HERE, LENGTH, bits, load, pieces

STEPS, BATCH = 4000, 32
RATES = [3e-3, 5e-3, 1e-2]  # each model gets the one that is best for it on development text
NEURONS, EXPERTS = 64, 8
DENSE = [64, 128, 256, 512]
NAMES = [f"dense {n}" for n in DENSE] + ["experts router", "experts table"]
SEEDS = [0, 1]


def letter_table(ids, experts=EXPERTS):
    """Give every character to one expert, so that all experts get about the same amount of text."""
    counts, load_of = np.bincount(ids, minlength=len(ALPHABET)), np.zeros(experts)
    table = np.zeros(len(ALPHABET), dtype=int)
    for letter in np.argsort(-counts, kind="stable"):
        table[letter] = load_of.argmin()
        load_of[table[letter]] += counts[letter]
    return table


def start(name, seed, train_ids):
    kind, detail = name.split()
    if kind == "dense":
        return new_model(len(ALPHABET), LENGTH, int(detail), seed=seed)
    table = letter_table(train_ids) if detail == "table" else None
    return new_model(len(ALPHABET), LENGTH, NEURONS, EXPERTS, table, seed=seed)


def train(w, ids, dev, steps=STEPS, rate=5e-3, seed=0, every=500):
    """Adam with warm-up and cosine decay. Returns the weights with the best score on dev."""
    rng = np.random.default_rng(seed)
    m, v = ({k: np.zeros_like(p) for k, p in w.items() if k != "table"} for _ in range(2))
    best, best_w, best_step = np.inf, None, 0
    for step in range(1, steps + 1):
        at = rng.integers(0, len(ids) - LENGTH - 1, BATCH)[:, None] + np.arange(LENGTH)
        _, grads = loss_and_grads(w, ids[at], ids[at + 1])
        now = rate * min(step / 100, 0.5 + 0.5 * np.cos(np.pi * step / steps))
        clip = min(1, 1 / np.sqrt(sum((g * g).sum() for g in grads.values())))
        for k, g in grads.items():
            m[k] += 0.1 * (g * clip - m[k])
            v[k] += 0.01 * ((g * clip) ** 2 - v[k])
            change = now * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.99**step)) + 1e-8)
            w[k] = w[k] - change.astype(np.float32)
        if step % every == 0 and (score := bits(w, *pieces(dev)).mean()) < best:
            best, best_w, best_step = score, dict(w), step  # a copy, w goes on changing
    return best_w, best, best_step


def full_precision(w):
    return {k: p.astype(int if k == "table" else np.float32) for k, p in w.items()}


def run(job):
    name, seed, rate = job
    ids, dev, _ = load()
    begin = time.time()
    w, best, step = train(start(name, seed, ids), ids, dev[:25_000], rate=rate, seed=seed)
    print(f"{name:<15} seed {seed}  rate {rate:<6}  best at step {step:>5}, {best:.3f} bits on development text, "
          f"{time.time() - begin:.0f} s", flush=True)
    return w, best


def main():
    big_first = sorted(NAMES, key=lambda name: name not in ("dense 512", "dense 256"))
    with ProcessPoolExecutor() as workers:
        jobs = [(name, SEEDS[0], rate) for name in big_first for rate in RATES]
        tried = dict(zip(jobs, workers.map(run, jobs)))
        rates = {name: min(RATES, key=lambda rate: tried[name, SEEDS[0], rate][1]) for name in NAMES}
        jobs = [(name, seed, rates[name]) for seed in SEEDS[1:] for name in big_first]
        tried |= dict(zip(jobs, workers.map(run, jobs)))

    test, scores, first = pieces(load()[2]), {}, {}
    for name in NAMES:
        for seed in SEEDS:
            # Half precision keeps the file small, so the scores are also those of the rounded weights.
            w = {k: p.astype(np.int8 if k == "table" else np.float16) for k, p in tried[name, seed, rates[name]][0].items()}
            scores[f"{name}/{seed}"] = bits(full_precision(w), *test).mean(axis=1).astype(np.float32)
            if seed == SEEDS[0]:
                first |= {f"{name}/{k}": p for k, p in w.items()}
        print(f"{name:<15} rate {rates[name]}")
    np.savez_compressed(HERE / "scores.npz", **scores)
    np.savez_compressed(HERE / "models.npz", **first)


if __name__ == "__main__":
    main()
