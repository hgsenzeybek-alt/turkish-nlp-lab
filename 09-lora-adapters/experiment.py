"""How small can an adapter be that teaches a Turkish model to do without ç, ğ, ı, ö, ş and ü?"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

from adapt import TABLES, Full, Lora, train
from model import forward, softmax

HERE = Path(__file__).parent
DATA = HERE / "data"
ALPHABET = "\n abcçdefgğhıijklmnoöpqrsştuüvwxyz0.,'?-"
PAIRS = list(zip("çğıöşü", "cgiosu"))
LENGTH, TUNING = 128, 25_000
STEPS = {4_000: 100, 16_000: 200, 150_000: 300}  # characters of adaptation text: training steps
SMALL, MIDDLE, LARGE = STEPS
# The best of the learning rates tried on the tuning text. `--tune` compares them with their neighbours.
RATES = {
    "full": {SMALL: 3e-4, MIDDLE: 3e-4, LARGE: 1e-3},
    "tables": {SMALL: 3e-3, MIDDLE: 3e-3, LARGE: 3e-2},
    "lora 1": {SMALL: 1e-2, MIDDLE: 1e-2, LARGE: 1e-1},
    "lora 2": {LARGE: 3e-2},
    "lora 4": {LARGE: 1e-2},
    "lora 8": {SMALL: 3e-3, MIDDLE: 3e-3, LARGE: 1e-2},
}
BASE = {name: w.astype(np.float32) for name, w in np.load(HERE / "weights.npz").items()}


def clean(text):
    """Lower-case with Turkish rules and reduce to the alphabet of the model."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = re.sub(r"\d", "0", text.translate(str.maketrans("âîû’!", "aiu'.")))
    text = "".join(c for c in text if c in ALPHABET)
    return re.sub(r" +([.,?])", r"\1", re.sub(r" +", " ", text)).strip()


def to_ascii(text):
    return text.translate(str.maketrans(dict(PAIRS)))


def encode(text):
    return np.array([ALPHABET.index(c) for c in text])


def read(split):
    sentences = []
    for name in ["boun", "kenet"]:
        path = next(DATA.glob(f"*/tr_{name}-ud-{split}.conllu"), None)
        if path is None:
            sys.exit(f"tr_{name}-ud-{split}.conllu not found under {DATA}, see 'Run it' in the README")
        lines = path.read_text(encoding="utf-8").splitlines()
        sentences += [clean(line[9:]) for line in lines if line.startswith("# text = ")]
    return sentences


def load():
    """Development and test text in normal spelling, without sentences the base model was trained on.

    A sentence is also left out if only its ASCII form is known, and no sentence is in both texts.
    """
    seen, texts = {to_ascii(s) for s in read("train")}, []
    for split in ["dev", "test"]:
        sentences = [s for s in read(split) if to_ascii(s) not in seen]
        seen |= {to_ascii(s) for s in sentences}
        np.random.default_rng(0).shuffle(sentences)
        texts.append("\n".join(sentences))
    return texts


def fold(p):
    """The rule: whatever the model gives to ş goes to s, and so on."""
    p = p.copy()
    for turkish, plain in PAIRS:
        p[..., ALPHABET.index(plain)] += p[..., ALPHABET.index(turkish)]
        p[..., ALPHABET.index(turkish)] = 0
    return p


def bits(w, ids, rule=False):
    """Bits for each character, as an array (texts of 128 characters, characters)."""
    n = (len(ids) - 1) // LENGTH
    x, y = ids[: n * LENGTH].reshape(n, -1), ids[1 : n * LENGTH + 1].reshape(n, -1)
    out = []
    for rows in np.array_split(np.arange(n), max(1, n // 32)):
        p = softmax(forward(w, x[rows])[0].astype(np.float64))
        p = fold(p) if rule else p
        out.append(-np.log2(np.take_along_axis(p, y[rows][..., None], axis=-1)[..., 0]))
    return np.concatenate(out)


def make(name, seed=0):
    """'full', 'tables' or 'lora 8'."""
    if name.startswith("lora"):
        return Lora(BASE, int(name.split()[1]), seed)
    return Full(BASE, TABLES if name == "tables" else None)


def run(job):
    """Adapt on ASCII text. The tuning text decides when to stop, the test text is only scored."""
    name, size, rate, seed, pool, tuning, ascii_test, normal_test = job
    method = make(name, seed)
    score = lambda w: bits(w, tuning).mean()
    w, best, step = train(method, pool[:size], rate, STEPS[size], score, seed=seed)
    if ascii_test is None:
        return best
    return {"size": method.size(), "step": step, "weights": w,
            "ascii": bits(w, ascii_test), "normal": bits(w, normal_test)}


def interval(per_text):
    """95% bootstrap interval of a mean. Whole texts are drawn, their characters are not independent."""
    drawn = np.random.default_rng(0).integers(0, len(per_text), (2000, len(per_text)))
    return np.percentile(per_text[drawn].mean(axis=1), [2.5, 97.5])


def write(w, prompt, n=40):
    """Continue a prompt, always with the most probable character."""
    ids = encode(prompt)
    for _ in range(n):
        ids = np.append(ids, forward(w, ids[None])[0][0, -1].argmax())
    return "".join(ALPHABET[i] for i in ids[len(prompt):]).replace("\n", "/")


def tune(pool, tuning):
    jobs = [(name, size, best * factor) for name in RATES for size, best in RATES[name].items()
            for factor in [0.3, 1, 3]]
    with ProcessPoolExecutor() as workers:
        scores = workers.map(run, [(*job, 0, pool, tuning, None, None) for job in jobs])
        for (name, size, rate), score in zip(jobs, scores):
            print(f"{size:>7}  {name:<7} rate {rate:<7.1g}  {score:.3f} bits", flush=True)


def main():
    dev, normal = load()
    pool, tuning = encode(to_ascii(dev))[:-TUNING], encode(to_ascii(dev))[-TUNING:]
    print(f"{len(pool):,} characters to adapt on, {TUNING:,} for tuning, {len(normal):,} for testing")
    if "--tune" in sys.argv:
        return tune(pool, tuning)

    plain = to_ascii(normal)
    normal_ids, ascii_ids = encode(normal), encode(plain)
    before, unchanged, rule = bits(BASE, normal_ids), bits(BASE, ascii_ids), bits(BASE, ascii_ids, True)
    print(f"{np.mean([a != b for a, b in zip(normal, plain)]):.1%} of the test characters change\n")
    print(f"base model, normal spelling  {before.mean():.3f} bits per character")
    print(f"base model, ASCII spelling   {unchanged.mean():.3f}")
    print(f"base model with the rule     {rule.mean():.3f}\n")

    names = ["full", "tables", "lora 1", "lora 8"]
    jobs = [(n, size, 0) for size in STEPS for n in names] + [(f"lora {r}", LARGE, 0) for r in [2, 4]]
    jobs += [(n, LARGE, 1) for n in names]
    with ProcessPoolExecutor() as workers:
        done = workers.map(run, [(n, size, RATES[n][size], seed, pool, tuning, ascii_ids, normal_ids)
                                 for n, size, seed in jobs])
        results = dict(zip(jobs, done))
    print("   text  method   weights          step   ASCII  normal spelling")
    for (name, size, seed), r in results.items():
        print(f"{size:>7}  {name:<7} {r['size']:>7,} ({r['size'] / make('full').size():6.1%})  {r['step']:>4}"
              f"   {r['ascii'].mean():.3f}  {r['normal'].mean():.3f}" + (f"  seed {seed}" if seed else ""))

    print("\nExtra bits compared with full fine-tuning on ASCII text, 95% interval")
    for (name, size, seed), r in results.items():
        if name != "full" and not seed:
            extra = (r["ascii"] - results["full", size, 0]["ascii"]).mean(axis=1)
            low, high = interval(extra)
            print(f"{size:>7}  {name:<7} {extra.mean():+.3f} ({low:+.3f} to {high:+.3f})")

    # Which characters profit? The two spellings have the same length, so they can be compared.
    n = before.size
    was = np.array(list(normal))[1 : n + 1].reshape(before.shape)
    now = np.array(list(plain))[1 : n + 1].reshape(before.shape)
    turkish = was != now
    groups = {"was ç ğ ı ö ş ü": turkish, "always c g i o s u": np.isin(now, list("cgiosu")) & ~turkish}
    groups["everything else"] = ~(groups["was ç ğ ı ö ş ü"] | groups["always c g i o s u"])
    print("\nbits by character       share  normal  as it is   rule  lora 1  lora 8    full")
    for label, here in groups.items():
        rows = [before, unchanged, rule] + [results[n, LARGE, 0]["ascii"] for n in ["lora 1", "lora 8", "full"]]
        print(f"{label:<22} {here.mean():6.1%}  " + "  ".join(f"{r[here].mean():6.2f}" for r in rows))

    for prompt in ["bu aksam arkadas", "kucuk kiz agla", "yarin sabah is"]:
        print(f"\n{prompt}")
        for name in ["base", "lora 1", "lora 8"]:
            w = BASE if name == "base" else results[name, LARGE, 0]["weights"]
            print(f"  {name:<7} {prompt}|{write(w, prompt)}")


if __name__ == "__main__":
    main()
