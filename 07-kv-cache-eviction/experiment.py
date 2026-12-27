"""How much of its KV cache can a small Turkish language model throw away?"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

import policies
from model import Transformer

HERE = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
ALPHABET = "\n abcçdefgğhıijklmnoöpqrsştuüvwxyz0.,'?-"
IS_LETTER = np.array([c.isalpha() for c in ALPHABET])
LENGTH, WARMUP = 128, 64  # the first characters of a text only fill the cache and are not scored
SLOTS = [4, 8, 16, 32, 64]
SHARES = [0.25, 0.5, 0.75]
TUNED = {
    "attention, total": policies.make_attention_total,
    "attention, per step": policies.make_attention_per_step,
    "word ends": lambda share: policies.make_word_ends(share, IS_LETTER),
}
NAMES = ["random", "first + recent", "recent", *TUNED]
RESTARTS = ["restart, renumbered", "restart, original"]
MODEL = Transformer(np.load(HERE / "weights.npz"))


def clean(text):
    """Lower-case with Turkish rules and reduce to the alphabet of the model."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = re.sub(r"\d", "0", text.translate(str.maketrans("âîû’!", "aiu'.")))
    text = "".join(c for c in text if c in ALPHABET)
    return re.sub(r" +([.,?])", r"\1", re.sub(r" +", " ", text)).strip()


def read(split):
    sentences = []
    for name in ["boun", "kenet"]:
        path = next(DATA.glob(f"*/tr_{name}-ud-{split}.conllu"), None)
        if path is None:
            sys.exit(f"tr_{name}-ud-{split}.conllu not found under {DATA}, see 'Run it' in the README")
        lines = path.read_text(encoding="utf-8").splitlines()
        sentences += [clean(line[9:]) for line in lines if line.startswith("# text = ")]
    return sentences


def encode(text):
    return np.array([ALPHABET.index(c) for c in text])


def load(split, seen):
    """Unseen sentences of a split in random order, cut into texts of LENGTH characters."""
    sentences = [s for s in read(split) if s not in seen]
    np.random.default_rng(0).shuffle(sentences)
    ids = encode("\n".join(sentences))
    return ids[: len(ids) // LENGTH * LENGTH].reshape(-1, LENGTH)


def make_policy(name, share=None):
    if name in TUNED:
        return TUNED[name](share)
    return {"random": policies.make_random(), "recent": policies.recent,
            "first + recent": policies.first_and_recent}[name]


def bits(p, truth):
    return -np.log2(p[np.arange(len(truth)), truth])


def evaluate(job):
    """Bits per character on real text, as an array (texts, scored characters)."""
    texts, slots, name, share = job
    cache, policy = MODEL.new_cache(len(texts), slots), make_policy(name, share)
    out = []
    for now in range(LENGTH - 1):
        p = MODEL.step(texts[:, now], now, cache, policy)
        if now >= WARMUP - 1:
            out.append(bits(p, texts[:, now + 1]))
    return np.array(out).T


def evaluate_restart(job):
    """Baseline without a lasting cache: for each character, read only the last `slots` ones afresh.

    They are numbered from 0, as at the start of a text, or keep their original position numbers.
    """
    texts, slots, renumber = job
    out = []
    for target in range(WARMUP, LENGTH):
        cache, start = MODEL.new_cache(len(texts), slots), target - slots
        for i in range(slots):
            p = MODEL.step(texts[:, start + i], i if renumber else start + i, cache)
        out.append(bits(p, texts[:, target]))
    return np.array(out).T


def interval(per_text):
    """95% bootstrap interval of a mean. Whole texts are drawn, their characters are not independent."""
    drawn = np.random.default_rng(0).integers(0, len(per_text), (2000, len(per_text)))
    return np.percentile(per_text[drawn].mean(axis=1), [2.5, 97.5])


def place_in_word(texts):
    """For each scored character its place in the word (1 = first letter), 0 if it is not a letter."""
    place = np.zeros(texts.shape, dtype=int)
    for t in range(1, LENGTH):
        place[:, t] = IS_LETTER[texts[:, t]] * (place[:, t - 1] + 1)
    return place[:, WARMUP:]


def show_cache(text, slots, name, share):
    """The text so far, with a dot for everything that is no longer in the cache. One line per layer."""
    cache, policy = MODEL.new_cache(1, slots), make_policy(name, share)
    for now, char in enumerate(encode(text)):
        MODEL.step(np.array([char]), now, cache, policy)
    print(f"\n{name}, {slots} slots")
    for layer in range(MODEL.layers):
        kept = set(cache.position[layer, 0].tolist())
        print(f"  layer {layer + 1}  " + "".join(c.replace(" ", "_") if i in kept else "." for i, c in enumerate(text)))


def main():
    seen = set(read("train"))
    dev, test = load("dev", seen), load("test", seen | set(read("dev")))
    print(f"{len(dev):,} development texts, {len(test):,} test texts, {LENGTH - WARMUP} scored characters each")
    with ProcessPoolExecutor() as pool:
        # The share of slots reserved for recent characters is chosen on development text only.
        jobs = {(n, s): pool.submit(evaluate, (dev[:500], 16, n, s)) for n in TUNED for s in SHARES}
        tuning = {key: job.result().mean() for key, job in jobs.items()}
        share = {n: min(SHARES, key=lambda s: tuning[n, s]) for n in TUNED}
        for name in TUNED:
            print(f"{name:>20}: " + "  ".join(f"{s} -> {tuning[name, s]:.4f}" for s in SHARES))

        jobs = {(n, k): pool.submit(evaluate, (test, k, n, share.get(n))) for k in SLOTS for n in NAMES}
        jobs |= {(n, k): pool.submit(evaluate_restart, (test, k, n == RESTARTS[0]))
                 for k in SLOTS[:3] for n in RESTARTS}
        full = evaluate((test, LENGTH, "recent", None))
        extra = {key: job.result() - full for key, job in jobs.items()}

    print(f"\nFull cache: {full.mean():.3f} bits per character. Extra bits with fewer slots:")
    print(f"{'slots':>20}  " + "  ".join(f"{k:>6}" for k in SLOTS))
    for name in [*NAMES, *RESTARTS]:
        print(f"{name:>20}  " + "  ".join(f"{extra[name, k].mean():6.3f}" for k in SLOTS if (name, k) in extra))

    print("\nBits saved compared with the sliding window, 95% interval")
    for name in TUNED:
        for k in [8, 16, 32]:
            saved = (extra["recent", k] - extra[name, k]).mean(axis=1)
            low, high = interval(saved)
            print(f"{name:>20}, {k:>2} slots: {saved.mean():.3f} ({low:.3f} to {high:.3f})")

    place = place_in_word(test)
    print("\nExtra bits with 8 slots, by what has to be predicted")
    groups = {"no letter": (0, 0), "letter 1": (1, 1), "letter 2-4": (2, 4), "letter 5-7": (5, 7), "letter 8+": (8, 99)}
    for label, (low, high) in groups.items():
        here = (place >= low) & (place <= high)
        print(f"{label:>11} ({here.mean():4.0%})  full cache {full[here].mean():.2f}  "
              + "  ".join(f"{n} {extra[n, 8][here].mean():+.3f}" for n in ["recent", *TUNED]))

    text = "dün akşam arkadaşlarımla birlikte yeni açılan lokantaya git"
    print(f"\n{text}")
    for name in ["recent", *TUNED]:
        show_cache(text, 16, name, share.get(name))


if __name__ == "__main__":
    main()
