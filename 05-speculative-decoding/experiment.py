"""How much of a language model's work can a letter-counting model do for it?"""

import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from model import Transformer, softmax
from speculative import NgramDraft, generate

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
ALPHABET = "\n abcçdefgğhıijklmnoöpqrsştuüvwxyz0.,'?-"
LETTERS = set("abcçdefgğhıijklmnoöpqrsştuüvwxyz")
WEIGHTS = Path(__file__).parent / "weights.npz"
PROMPT, LENGTH = 32, 128
ORDERS = [1, 2, 3, 4, 5, 6]


def clean(text):
    """Lower-case with Turkish rules and reduce to a small alphabet."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = re.sub(r"\d", "0", text.translate(str.maketrans("âîû’!", "aiu'.")))
    text = "".join(c for c in text if c in ALPHABET)
    return re.sub(r" +([.,?])", r"\1", re.sub(r" +", " ", text)).strip()


def read(split):
    """Sentences of one split, and for each word form how many letters it shares with its lemma."""
    sentences, stems = [], defaultdict(Counter)
    for name in ["tr_boun", "tr_kenet"]:
        path = next(DATA.glob(f"*/{name}-ud-{split}.conllu"), None)
        if path is None:
            sys.exit(f"{name}-ud-{split}.conllu not found under {DATA}, see 'Run it' in the README")
        for line in path.read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if line.startswith("# text = "):
                sentences.append(clean(line[9:]))
            elif len(cols) == 10 and cols[0].isdigit():
                form, lemma = clean(cols[1]), clean(cols[2])
                same = next((i for i, (a, b) in enumerate(zip(form, lemma)) if a != b),
                            min(len(form), len(lemma)))
                stems[form][same] += 1
    return sentences, {form: c.most_common(1)[0][0] for form, c in stems.items()}


def encode(text):
    return np.array([ALPHABET.index(c) for c in text])


def load_texts():
    """Training text and test text in a fixed random order, without sentences they share."""
    (train_sentences, _), (test_sentences, stems) = read("train"), read("test")
    seen = set(train_sentences)
    test_sentences = [s for s in test_sentences if s not in seen]
    np.random.default_rng(0).shuffle(train_sentences)
    np.random.default_rng(0).shuffle(test_sentences)
    return "\n".join(train_sentences), "\n".join(test_sentences), stems


def target_probs(model, ids):
    """Target distributions on real text, each with at least PROMPT characters of context."""
    starts = np.arange(0, len(ids) - LENGTH, LENGTH - PROMPT)
    places = starts[:, None] + np.arange(LENGTH)
    p = np.concatenate([softmax(model.forward(ids[rows])) for rows in np.array_split(places, 20)])
    return places[:, PROMPT - 1:-1].ravel() + 1, p[:, PROMPT - 1:-1].reshape(-1, len(ALPHABET))


def bits(p, truth):
    return -np.log2(p[np.arange(len(truth)), truth]).mean()


def run(model, prompts, draft=None, k=0, temperature=1.0):
    """Generate from all prompts. Returns texts, characters per pass, characters per second."""
    rng, texts, passes = np.random.default_rng(1), [], 0
    begin = time.perf_counter()
    for prompt in prompts:
        text, pieces = generate(model, prompt, LENGTH, rng, draft, k, temperature)
        texts.append(text)
        passes += len(pieces)
    made = len(prompts) * (LENGTH - PROMPT)
    return texts, made / passes, made / (time.perf_counter() - begin)


def by_place(text, places, overlap, stems):
    """Chance that a guess is kept, by letter number in the word and by stem or suffix."""
    number, part = {}, {}
    for word in re.finditer(f"[{''.join(LETTERS)}]+", text):
        for i in range(len(word[0])):
            number[word.start() + i] = i + 1
            if word[0] in stems:
                part[word.start() + i] = "suffix" if i >= stems[word[0]] else "stem"
        number[word.end()] = "after"
    groups = defaultdict(list)
    for at, chance in zip(places, overlap):
        groups[number.get(at)].append(chance)
        groups[number.get(at), part.get(at)].append(chance)
    return groups


def main():
    train_text, test_text, stems = load_texts()
    train_ids = encode(train_text)
    test_ids = encode(test_text)
    print(f"{len(train_ids):,} characters for training, {len(test_ids):,} for testing")

    model = Transformer(len(ALPHABET), context=LENGTH)
    model.w = {k: w.astype(np.float32) for k, w in np.load(WEIGHTS).items()}
    places, p = target_probs(model, test_ids)
    truth = test_ids[places]
    print(f"\nTarget: {model.n_params():,} weights, {bits(p, truth):.2f} bits per character on test text")

    # The sum of min(p, q) is the exact chance that a drafted character is kept.
    print("\norder  contexts  bits/char  chance a guess is kept")
    drafts, overlaps = {}, {}
    for order in ORDERS:
        drafts[order] = NgramDraft(train_ids, order, len(ALPHABET))
        q = np.array([drafts[order].probs(test_ids[max(0, at - order):at].tolist()) for at in places])
        overlaps[order] = np.minimum(p, q).sum(axis=1)
        print(f"{order:>5}  {len(drafts[order].counts):>8,}  {bits(q, truth):>9.2f}  {overlaps[order].mean():.1%}")

    prompts = test_ids[: 200 * LENGTH].reshape(200, LENGTH)[:, :PROMPT]
    for temperature in [1.0, 0.0]:
        plain, _, base = run(model, prompts, temperature=temperature)
        print(f"\nTemperature {temperature}, 200 prompts. Ordinary decoding: 1.00 characters per pass, {base:.0f}/s")
        print("order  guesses  chars/pass  speed")
        for order, k in [(1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (5, 1), (5, 2), (5, 8), (5, 16)]:
            texts, per_pass, speed = run(model, prompts, drafts[order], k, temperature)
            same = sum(a == b for a, b in zip(texts, plain))
            print(f"{order:>5}  {k:>7}  {per_pass:>10.2f}  {speed / base:.2f}x"
                  + (f"  identical texts: {same}/200" if temperature == 0 else ""))

    groups = by_place(test_text, places, overlaps[5], stems)
    print("\nChance that a 5-gram guess is kept, on real text\nletter    all          stem         suffix")
    for i in range(1, 11):
        cells = [groups[i], groups[i, "stem"], groups[i, "suffix"]]
        print(f"{i:>6}  " + "  ".join(f"{np.mean(c):.0%} ({len(c):>4})" if len(c) >= 50 else " " * 10 for c in cells))
    print(f" after  {np.mean(groups['after']):.0%} ({len(groups['after'])})")

    rng = np.random.default_rng(3)
    _, pieces = generate(model, prompts[0], LENGTH, rng, drafts[5], 4)
    show = lambda ids: "".join(ALPHABET[i] for i in ids).replace("\n", "/")
    print(f"\nExample, one piece per target pass, / is a line break\n{show(prompts[0])} >>> "
          + "|".join(show(piece) for piece in pieces))


if __name__ == "__main__":
    main()
