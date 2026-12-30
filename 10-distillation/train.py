"""Train all students and write them to students.npz."""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

from lessons import ALPHABET, HERE, LENGTH, lesson, load, load_weights, predict
from model import loss_and_grads

DIM, STEPS, BATCH, RATE = 48, 4000, 32, 1e-2
SIZES = [30_000, 150_000]
SEEDS = [0, 1]


def new_student(seed, dim=DIM):
    """One layer. The teacher has three, and is 128 numbers wide."""
    shapes = {"tok": (len(ALPHABET), dim), "pos": (LENGTH, dim), "out": (dim, len(ALPHABET)),
              "qkv0": (dim, 3 * dim), "proj0": (dim, dim), "up0": (dim, 4 * dim), "down0": (4 * dim, dim)}
    rng = np.random.default_rng(seed)
    return {name: rng.normal(0, 0.02, shape).astype(np.float32) for name, shape in shapes.items()}


def bits(w, ids):
    """Bits for each character, as an array (texts of 128 characters, characters)."""
    n = (len(ids) - 1) // LENGTH
    x, y = ids[: n * LENGTH].reshape(n, -1), ids[1 : n * LENGTH + 1].reshape(n, -1)
    return -np.log2(np.take_along_axis(predict(w, x), y[..., None], axis=-1)[..., 0])


def train(w, pieces, probs, dev, steps=STEPS, rate=RATE, seed=0, every=250):
    """Adam with warm-up and cosine decay. Returns the weights with the best score on dev."""
    rng, one_hot = np.random.default_rng(seed), np.eye(len(ALPHABET), dtype=np.float32)
    m, v = ({k: np.zeros_like(p) for k, p in w.items()} for _ in range(2))
    best, best_w, best_step = np.inf, None, 0
    for step in range(1, steps + 1):
        at = rng.integers(0, len(pieces), BATCH)
        targets = one_hot[pieces[at, 1:]] if probs is None else probs[at].astype(np.float32)
        _, grads = loss_and_grads(w, pieces[at, :-1], targets)
        now = rate * min(step / 100, 0.5 + 0.5 * np.cos(np.pi * step / steps))
        clip = min(1, 1 / np.sqrt(sum((g * g).sum() for g in grads.values())))
        for k, g in grads.items():
            m[k] += 0.1 * (g * clip - m[k])
            v[k] += 0.01 * ((g * clip) ** 2 - v[k])
            change = now * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.99**step)) + 1e-8)
            w[k] = w[k] - change.astype(np.float32)
        if step % every == 0 and (score := bits(w, dev).mean()) < best:
            best, best_w, best_step = score, dict(w), step  # a copy, w goes on changing
    return best_w, best, best_step


def run(job):
    name, seed, rate, steps = job
    teacher, (text, dev, _) = load_weights(HERE / "weights.npz"), load()
    start = time.time()
    w, best, step = train(new_student(seed), *lesson(name, teacher, text), dev[:25_000], steps, rate, seed)
    print(f"{name:<16} seed {seed}  rate {rate:<6}  best at step {step:>5}, {best:.3f} bits on development text, "
          f"{time.time() - start:.0f} s", flush=True)
    return w


def main():
    whole = len(load()[0])
    if "--tune" in sys.argv:
        names = [f"{whole} text", f"{whole} teacher"]
        jobs = [(name, 0, rate, STEPS) for name in names for rate in [3e-3, 1e-2, 3e-2]]
    else:
        names = [f"{size} {target}" for size in [*SIZES, whole] for target in ["text", "teacher"]]
        names += ["written text", "written teacher"]
        # Is the text only a slower lesson? Two kinds of students also get three times as long.
        jobs = [(f"{whole} {target} long", seed, RATE, 3 * STEPS) for seed in SEEDS for target in ["text", "teacher"]]
        jobs += [(name, seed, RATE, STEPS) for seed in SEEDS for name in names]
    with ProcessPoolExecutor() as workers:
        students = list(workers.map(run, jobs))
    if "--tune" not in sys.argv:
        # Half precision keeps the file small. The experiment uses these rounded weights as well.
        np.savez_compressed(HERE / "students.npz", **{
            f"{name}/{seed}/{k}": p.astype(np.float16) for (name, seed, *_), w in zip(jobs, students)
            for k, p in w.items()})


if __name__ == "__main__":
    main()
