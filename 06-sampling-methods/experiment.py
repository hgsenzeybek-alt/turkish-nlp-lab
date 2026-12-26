"""What do temperature, top-k, top-p and min-p do to generated Turkish?"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import matplotlib
import numpy as np

import samplers
from model import Transformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
ALPHABET = "\n abcçdefgğhıijklmnoöpqrsştuüvwxyz0.,'?-"
LETTERS = "abcçdefgğhıijklmnoöpqrsştuüvwxyz"
PROMPT, LENGTH, TEXTS, SEEDS = 32, 128, 500, 3
EXAMPLE = 1  # which text is printed
SETTINGS = {
    "temperature": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
    "top_k": [20, 12, 8, 5, 4, 3, 2],
    "top_p": [0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5],
    "min_p": [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
}
SAMPLE = 5000  # words per run in which distinct ones are counted
MODEL = Transformer(np.load(HERE / "weights.npz"))


def clean(text):
    """Lower-case with Turkish rules and reduce to the alphabet of the MODEL."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = re.sub(r"\d", "0", text.translate(str.maketrans("âîû’!", "aiu'.")))
    text = "".join(c for c in text if c in ALPHABET)
    return re.sub(r" +([.,?])", r"\1", re.sub(r" +", " ", text)).strip()


def read(name, split):
    path = next(DATA.glob(f"*/tr_{name}-ud-{split}.conllu"), None)
    if path is None:
        sys.exit(f"tr_{name}-ud-{split}.conllu not found under {DATA}, see 'Run it' in the README")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [clean(line[9:]) for line in lines if line.startswith("# text = ")]


def load():
    """Held-out text, the words of the training text, and a larger list of real words."""
    train = [s for name in ["boun", "kenet"] for s in read(name, "train")]
    more = [s for name in ["boun", "kenet"] for s in read(name, "dev")]
    more += [s for split in ["train", "dev", "test"] for s in read("penn", split)]
    seen = set(train) | set(more)
    test = [s for name in ["boun", "kenet"] for s in read(name, "test") if s not in seen]
    np.random.default_rng(0).shuffle(test)
    known = set(re.findall(f"[{LETTERS}]+", "\n".join(train)))
    return "\n".join(test), known, known | set(re.findall(f"[{LETTERS}]+", "\n".join(more)))


def encode(text):
    return np.array([ALPHABET.index(c) for c in text])


def decode(ids):
    return "".join(ALPHABET[i] for i in ids)


def generate(prompts, method, value, rng):
    """Continue all prompts at once, up to LENGTH characters. Returns only the new text."""
    ids, cache = prompts, MODEL.new_cache(len(prompts))
    p = MODEL.probs(ids, cache)[:, -1]
    while ids.shape[1] < LENGTH:
        new = samplers.draw(getattr(samplers, method)(p, value), rng)
        ids = np.column_stack([ids, new])
        if ids.shape[1] < LENGTH:
            p = MODEL.probs(ids[:, -1:], cache, ids.shape[1] - 1)[:, -1]
    return [decode(row) for row in ids[:, PROMPT:]]


def whole_words(text):
    """Words of a text piece, without the first and last, which may be cut off."""
    return re.findall(f"(?<![{LETTERS}])[{LETTERS}]+(?![{LETTERS}])", re.sub(f"^[{LETTERS}]+|[{LETTERS}]+$", "", text))


def measure(texts, real, sample):
    """Share of real words, and distinct words in a random sample of fixed size.

    The size has to be fixed, because more words always contain more distinct ones.
    """
    words = [w for text in texts for w in whole_words(text)]
    chosen = np.random.default_rng(0).permutation(len(words))[:sample]
    assert len(chosen) == sample, "too few words for a fair count"
    return np.mean([w in real for w in words]), len({words[i] for i in chosen})


def run(job):
    prompts, method, value, seed, real = job
    texts = generate(prompts, method, value, np.random.default_rng(seed))
    return *measure(texts, real, SAMPLE), texts[EXAMPLE]


def distinct_at(curve, share):
    """Distinct words at a given share of real words, on a straight line between two settings."""
    shares, distinct = np.array(curve).T
    assert (np.diff(shares) > 0).all() and shares[0] <= share <= shares[-1]
    return np.interp(share, shares, distinct)


def cutting(blocks):
    """What the three cut-offs keep and lose on held-out text, at the start of and inside words."""
    p = np.concatenate([MODEL.probs(rows) for rows in np.array_split(blocks, 20)])
    p = p[:, PROMPT - 1:-1].reshape(-1, len(ALPHABET))
    before, truth = blocks[:, PROMPT - 1:-1].ravel(), blocks[:, PROMPT:].ravel()
    letter = np.array([c in LETTERS for c in ALPHABET])
    places = {"start": letter[truth] & ~letter[before], "inside": letter[before]}
    for place, here in places.items():
        print(f"{place}: {here.sum():,} places, top guess has {p[here].max(axis=1).mean():.0%} on average")
    for method, value in [("top_k", 3), ("top_p", 0.75), ("min_p", 0.2)]:
        kept = getattr(samplers, method)(p, value) > 0
        found = kept[np.arange(len(p)), truth]
        for place, here in places.items():
            print(f"{method} {value}, {place:>6}: keeps {kept[here].sum(axis=1).mean():4.1f} characters, "
                  f"rules out the true one in {1 - found[here].mean():.1%}")


def show_kept(text):
    """The characters that each cut-off allows after a text, the most likely one first."""
    p = MODEL.probs(encode(text)[None])[0, -1]
    print(f"\nafter {text!r} the top guess has {p.max():.0%}")
    for method, value in [("top_k", 3), ("top_p", 0.75), ("min_p", 0.2)]:
        q = getattr(samplers, method)(p, value)
        print(f"{method:>6} {value:<4}  {' '.join(repr(ALPHABET[i])[1:-1] for i in np.argsort(-q) if q[i] > 0)}")


def plot(curves, text_point):
    """Mean over seeds. Up and to the right is better."""
    colors = {"temperature": "#257de0", "top_k": "#f47230", "top_p": "#00b894", "min_p": "#6a4ce2"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (method, runs), marker in zip(curves.items(), "osD^"):
        shares, distinct = np.mean(runs, axis=0).T
        ax.plot(distinct, 100 * shares, marker=marker, color=colors[method], lw=2, ms=7,
                mec="white", label=method.replace("_", "-"))
    ax.plot(text_point[1], 100 * text_point[0], "*", color="#191919", ms=14, label="real held-out text")
    ax.set_xlabel(f"Distinct words among {SAMPLE:,}")
    ax.set_ylabel("Words found in the word list (%)")
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "results.png", dpi=160)


def main():
    test, known, real = load()
    ids = encode(test)
    blocks = ids[: len(ids) // LENGTH * LENGTH].reshape(-1, LENGTH)
    prompts = blocks[:TEXTS, :PROMPT]
    print(f"{len(real):,} words in the list, {len(known):,} of them from the training text")
    text_point = measure([decode(row) for row in blocks[:TEXTS, PROMPT:]], real, SAMPLE)
    print(f"Real text: {text_point[0]:.1%} in the list, {text_point[1]:,} distinct\n")

    keys = [(m, v, s) for m, values in SETTINGS.items() for v in values for s in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        done = dict(zip(keys, pool.map(run, [(prompts, *key, real) for key in keys])))

    # curves[method][seed] is a list of (share of real words, distinct words), one per setting
    curves = {m: [[done[m, v, s][:2] for v in values] for s in range(SEEDS)] for m, values in SETTINGS.items()}
    print(f"prompt: {decode(prompts[EXAMPLE])!r}")
    for method, values in SETTINGS.items():
        for value, (share, distinct) in zip(values, np.mean(curves[method], axis=0)):
            text = done[method, value, 0][2][:60]
            print(f"{method:>11} {value:<4}  {share:.1%} real  {distinct:5,.0f} distinct  {text!r}")

    print("\nDistinct words at an equal share of real words: mean (lowest to highest seed)")
    for share in [0.80, 0.85, 0.90, 0.94]:
        cells = []
        for method, runs in curves.items():
            d = [distinct_at(run, share) for run in runs]
            cells.append(f"{method} {np.mean(d):,.0f} ({min(d):,.0f}-{max(d):,.0f})")
        print(f"{share:.0%}  " + "  ".join(cells))

    print("\nCut-offs on held-out text")
    cutting(blocks)
    for text in ["bu akşam bizim evde ", "bu akşam bizim evimizd"]:
        show_kept(text)
    plot(curves, text_point)


if __name__ == "__main__":
    main()
