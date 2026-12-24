"""How many more tokens does Turkish need than English to say the same thing?"""

import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bpe import BPE, chunks

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
TRAIN_BYTES = 1_000_000
VOCAB = 8000
SHARES = [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
CONTEXT = 4096
EXAMPLES = ["evlerimizden", "çalışıyorlar", "government"]
# English PUD uses curly quotes (3 bytes each), Turkish PUD straight ones. Without
# this, the comparison would partly measure typography.
PLAIN = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\xa0": " "})

# Same words without the special letters, to see how much of the cost they cause.
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def read(name):
    """Sentences of one treebank file as {sent_id: text}."""
    path = next(DATA.glob(f"*/{name}.conllu"), None)
    if path is None:
        sys.exit(f"{name}.conllu not found under {DATA}, see 'Run it' in the README")
    sentences, sent_id = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# sent_id = "):
            sent_id = line[12:]
        elif line.startswith("# text = "):
            sentences[sent_id] = line[9:].translate(PLAIN)
    return sentences


def take(sentences, n_bytes):
    """Sentences from the start of the list until the byte budget is used up."""
    out, used = [], 0
    for s in sentences:
        size = len(s.encode("utf-8"))
        if used + size > n_bytes:
            break
        out.append(s)
        used += size
    return out


def train(sentences):
    return BPE.train(sentences, VOCAB)


def token_counts(tokenizer, sentences):
    return np.array([len(tokenizer.encode(s)) for s in sentences])


def ratio_interval(tr, en, n=2000, seed=0):
    """95% bootstrap interval of the total ratio, resampling sentence pairs."""
    rows = np.random.default_rng(seed).integers(0, len(tr), (n, len(tr)))
    return np.percentile(tr[rows].sum(axis=1) / en[rows].sum(axis=1), [2.5, 97.5])


def main():
    train_en = list(read("en_ewt-ud-train").values())
    train_tr = [*read("tr_boun-ud-train").values(), *read("tr_kenet-ud-train").values()]
    pud_en, pud_tr = read("en_pud-ud-test"), read("tr_pud-ud-test")
    ids = [i for i in pud_en if i in pud_tr]
    test_en, test_tr = [pud_en[i] for i in ids], [pud_tr[i] for i in ids]
    held_out = set(test_en) | set(test_tr)
    train_en = [s for s in train_en if s not in held_out]
    train_tr = [s for s in train_tr if s not in held_out]
    random.Random(0).shuffle(train_en)
    random.Random(0).shuffle(train_tr)

    print(f"{len(ids)} parallel test sentences\n\nunit        Turkish  English  ratio")
    for unit, size in [("words", lambda s: len(s.split())), ("characters", len),
                       ("bytes", lambda s: len(s.encode("utf-8")))]:
        tr, en = sum(map(size, test_tr)), sum(map(size, test_en))
        print(f"{unit:<10}  {tr:>7}  {en:>7}  {tr / en:.2f}")

    print(f"\nOne shared tokenizer, {VOCAB} tokens, {TRAIN_BYTES:,} bytes of training text")
    print(f"TR share  vocab  Turkish  English  ratio  95% interval  TR/EN sentences in {CONTEXT} tokens")
    texts = [take(train_tr, share * TRAIN_BYTES) + take(train_en, (1 - share) * TRAIN_BYTES)
             for share in SHARES]
    with Pool(min(4, os.cpu_count() or 1)) as pool:  # the tokenizers are independent
        models = dict(zip(SHARES, pool.map(train, texts, chunksize=1)))
    for share, model in models.items():
        tr, en = token_counts(model, test_tr), token_counts(model, test_en)
        low, high = ratio_interval(tr, en)
        print(f"{share:>8.0%}  {len(model.vocab):>5}  {tr.sum():>7}  {en.sum():>7}  {tr.sum() / en.sum():>5.2f}"
              f"  {low:.2f} - {high:.2f}   {CONTEXT / tr.mean():.0f} / {CONTEXT / en.mean():.0f}")

    print("\nTurkish test text written without ç ğ ı ö ş ü")
    for share in [0, 0.10, 1.0]:
        plain = token_counts(models[share], [s.translate(ASCII) for s in test_tr]).sum()
        print(f"{share:>4.0%} Turkish: {plain} tokens, normal spelling {token_counts(models[share], test_tr).sum()}")

    print("\nEach language with its own tokenizer\nvocab  Turkish  English  ratio")
    for size in [256, 1000, 2000, 4000, 8000]:
        tr = token_counts(models[1.0].truncated(size), test_tr).sum()
        en = token_counts(models[0].truncated(size), test_en).sum()
        print(f"{size:>5}  {tr:>7}  {en:>7}  {tr / en:.2f}")

    print("\nTurkish test words (letters only) by number of tokens")
    words = [c for s in test_tr for c in chunks(s) if c.strip().isalpha()]
    for share in [0, 0.10, 0.50, 1.0]:
        n = np.array([len(models[share].encode_chunk(w)) for w in words])
        print(f"{share:>4.0%} Turkish: {np.mean(n == 1):.0%} are one token, mean {n.mean():.2f}")

    print("\nExamples")
    for word in EXAMPLES:
        for share in [0, 0.10, 0.50, 1.0]:
            print(f"{share:>4.0%}  {models[share].show(' ' + word).replace(' ', '_')}")


if __name__ == "__main__":
    main()
