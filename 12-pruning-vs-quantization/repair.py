"""Train the shrunken models a little further, so that the weights that are left can make up for the damage."""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

from compress import choose, file_size, input_strength, shrink
from model import loss_and_grads
from texts import HERE, LENGTH, bits, interval, load, load_weights, pieces

STEPS, BATCH = 300, 32


def repair(w, strength, keep, n_bits, text, rate, steps=STEPS, seed=0):
    """Adam on fine weights that are kept next to the rounded ones.

    Rounding has no useful gradient. So the gradient is computed with the rounded weights and applied to
    the fine ones, which are then rounded again. Removed weights stay removed.
    """
    rng = np.random.default_rng(seed)
    fine, scales = dict(w), None
    m, v = ({k: np.zeros_like(p) for k, p in w.items()} for _ in range(2))
    for step in range(1, steps + 1):
        # Searching the scales takes time and they change slowly, so this is done only now and then.
        small, scales = shrink(fine, strength, keep, n_bits, scales if step % 25 != 1 else None)
        at = rng.integers(0, len(text) - LENGTH - 1, BATCH)[:, None] + np.arange(LENGTH)
        _, grads = loss_and_grads(small, text[at], text[at + 1])
        now = rate * min(step / 20, 0.5 + 0.5 * np.cos(np.pi * step / steps))
        clip = min(1, 1 / np.sqrt(sum((g * g).sum() for g in grads.values())))
        for k, g in grads.items():
            m[k] += 0.1 * (g * clip - m[k])
            v[k] += 0.01 * ((g * clip) ** 2 - v[k])
            change = now * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.99**step)) + 1e-8)
            fine[k] = fine[k] - change.astype(np.float32)
    return shrink(fine, strength, keep, n_bits)[0]


RATES = {1.5: 3e-3, 2.5: 1e-3, 3.5: 1e-3}  # the best ones from --tune, 3.5 was not tuned
# Method, size in bits per original weight, and bits for each weight that stays
JOBS = [("none", 1.5, 1), ("neurons", 1.5, 2), ("weights", 1.5, 2), ("weights", 1.5, 3),
        ("none", 2.5, 2), ("neurons", 2.5, 3), ("weights", 2.5, 3), ("weights", 2.5, 4),
        ("none", 3.5, 3), ("neurons", 3.5, 4), ("weights", 3.5, 4), ("weights", 3.5, 5)]
# The learning rate is compared for four of them and for the original, rounded so finely that nothing changes.
TUNING = [("none", 16.5, 16), ("none", 1.5, 1), ("none", 2.5, 2), ("weights", 1.5, 2), ("weights", 2.5, 3)]


def run(job):
    """Repair one model. Returns bits per piece of development and test text, before and after."""
    (method, size, n_bits), rate = job
    w, (text, dev, test) = load_weights(HERE / "weights.npz"), load()
    strength = input_strength(w, pieces(text, 200)[0])
    keep = choose(w, strength, method, size, n_bits)
    before = shrink(w, strength, keep, n_bits)[0]
    after = repair(w, strength, keep, n_bits, text, rate)
    return [bits(m, *pieces(ids)).mean(axis=1) for m in (before, after) for ids in (dev[:32_001], test)]


def main():
    tune = "--tune" in sys.argv
    jobs = [(j, r) for r in (3e-4, 1e-3, 3e-3) for j in TUNING] if tune else [(j, RATES[j[1]]) for j in JOBS]
    done, start = {}, time.time()
    with ProcessPoolExecutor() as pool:
        for job, result in zip(jobs, pool.map(run, jobs)):
            done[job[0]] = result
            line = f"{job[0][0]:<8} size {job[0][1]}, {job[0][2]} bits, rate {job[1]}  dev {result[0].mean():.3f} -> {result[2].mean():.3f}"
            print(line if tune else f"{line}  test {result[1].mean():.3f} -> {result[3].mean():.3f}", flush=True)
    if not tune:
        print("\nAfter repair, best option on development text, scored on test text")
        for size in [1.5, 2.5, 3.5]:
            rounded = next(r for (m, s, _), r in done.items() if m == "none" and s == size)[3]
            print(f"size {size}  rounding {rounded.mean():.3f}", end="")
            for method in ["neurons", "weights"]:
                _, _, best = min(((r[2].mean(), j[2], r) for j, r in done.items() if j[:2] == (method, size)),
                                 key=lambda item: item[0])
                low, high = interval(best[3] - rounded)
                print(f"   {method} {best[3].mean():.3f} ({low:+.3f} to {high:+.3f})", end="")
            print()
    print(f"{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
