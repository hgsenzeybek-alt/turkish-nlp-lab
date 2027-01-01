"""At the same file size, is it better to round the weights of a language model or to remove some?"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

from compress import SCALE, choose, file_size, input_strength, position_bits, shrink
from texts import ALPHABET, HERE, bits, interval, load, load_weights, pieces

SIZES = [1.5, 2.5, 3.5, 4.5, 5.5]  # bits per original weight, everything included
FINER = [1, 2, 3, 4, 5, 6, 8]  # bits that a weight may get if others make room for it

WEIGHTS = load_weights(HERE / "weights.npz")
TRAIN, DEV, TEST = load()
STRENGTH = input_strength(WEIGHTS, pieces(TRAIN, 200)[0])


def run(job):
    """One shrunken model on development and test text. Returns bits per piece, and facts about it."""
    method, size, n_bits = job
    keep = choose(WEIGHTS, STRENGTH, method, size, n_bits)
    small, _ = shrink(WEIGHTS, STRENGTH, keep, n_bits)
    # Squared error and squared size of all weights, each weighted by the strength of its input
    lost = sum((STRENGTH[k][:, None] * (small[k] - p) ** 2).sum() for k, p in WEIGHTS.items())
    whole = sum((STRENGTH[k][:, None] * p**2).sum() for k, p in WEIGHTS.items())
    share = sum(k.sum() for k in keep.values()) / sum(k.size for k in keep.values())
    dev, test = (bits(small, *pieces(ids)).mean(axis=1) for ids in (DEV[:32_001], TEST))
    return dev, test, {"size": file_size(keep, n_bits, method == "weights"), "share": share, "error": lost / whole}


def options(method, size):
    """Every way to fill the size. Rounding alone has one, the others can trade bits for weights."""
    if method == "none":
        return [(method, size, int(size - SCALE))]
    # If the matrices that cannot lose neurons are already too big, the option is not possible.
    fixed = 1 - sum(p.size for k, p in WEIGHTS.items() if k[:2] in ("up", "do")) / sum(p.size for p in WEIGHTS.values())
    return [(method, size, b) for b in FINER
            if b + SCALE > size and (method == "weights" or fixed * (b + SCALE) < size)]


def show_block():
    """Eight neighbouring weights, before and after."""
    print("\nEight weights that feed the same output (x 100)")
    print("original       ", "".join(f"{100 * x:7.1f}" for x in WEIGHTS["up1"][:8, 0]))
    for label, method, n_bits in [("rounded, 4 bits", "none", 4), ("pruned, 6 bits ", "weights", 6)]:
        small, _ = shrink(WEIGHTS, STRENGTH, choose(WEIGHTS, STRENGTH, method, 4.5, n_bits), n_bits)
        print(label, "".join("      -" if x == 0 else f"{100 * x:7.1f}" for x in small["up1"][:8, 0]))


def main():
    x, y = pieces(TEST)
    n = sum(p.size for p in WEIGHTS.values())
    original = bits(WEIGHTS, x, y).mean(axis=1)
    counts = np.bincount(TRAIN, minlength=len(ALPHABET)) / len(TRAIN)
    print(f"{n:,} weights, {y.size:,} test characters")
    print(f"original, 16 bits per weight   {original.mean():.3f} bits per character")
    print(f"letter frequencies only        {-np.log2(counts[y]).mean():.3f}")
    tiny = load_weights(HERE / "small.npz")
    n_tiny = sum(p.size for p in tiny.values())
    print(f"small model, {n_tiny:,} weights   {bits(tiny, x, y).mean():.3f}  "
          f"(16 bits each are {16 * n_tiny / n:.2f} per weight of the large one)")

    jobs = [j for s in SIZES for m in ["none", "neurons", "weights"] for j in options(m, s)]
    with ProcessPoolExecutor() as pool:
        done = dict(zip(jobs, pool.map(run, jobs)))

    print("\nEvery option. Size in bits per original weight, scores in bits per character")
    for (method, size, n_bits), (dev, test, facts) in done.items():
        print(f"{method:<8} size {facts['size']:.2f}  {n_bits} bits for {facts['share']:6.1%} of the weights  "
              f"error {facts['error']:6.2%}  dev {dev.mean():.3f}  test {test.mean():.3f}")

    print("\nThe best option on development text, scored on test text")
    for size in SIZES:
        rounded = done[options("none", size)[0]][1]
        line = f"size {size}  rounding {rounded.mean():.3f}"
        for method in ["neurons", "weights"]:
            best = min(options(method, size), key=lambda j: done[j][0].mean())
            low, high = interval(done[best][1] - rounded)
            line += (f"   {method} {done[best][1].mean():.3f} ({best[2]} bits, {done[best][2]['share']:.0%} left, "
                     f"{low:+.3f} to {high:+.3f})")
        print(line)

    print("\nWhat a size of 4.5 is spent on when weights are removed")
    for job in options("weights", 4.5):
        share = done[job][2]["share"]
        print(f"{job[2]} bits: {share:.1%} left, positions {position_bits(share):.2f} bits ({position_bits(share) / 4.5:.0%})")
    show_block()


if __name__ == "__main__":
    main()
