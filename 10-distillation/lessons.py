"""Texts, and the lessons a student can get: what to read, and what to aim at."""

import re
import sys
from pathlib import Path

import numpy as np

from model import forward, softmax, write

HERE = Path(__file__).parent
DATA = HERE / "data"
ALPHABET = "\n abcçdefgğhıijklmnoöpqrsştuüvwxyz0.,'?-"
LENGTH, WINDOWS = 128, 12_000


def load_weights(path):
    return {name: w.astype(np.float32) for name, w in np.load(path).items()}


def clean(text):
    """Lower-case with Turkish rules and reduce to the alphabet of the model."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = re.sub(r"\d", "0", text.translate(str.maketrans("âîû’!", "aiu'.")))
    text = "".join(c for c in text if c in ALPHABET)
    return re.sub(r" +([.,?])", r"\1", re.sub(r" +", " ", text)).strip()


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
    """Training, development and test text. No sentence is in more than one of them."""
    seen, texts = set(), []
    for split in ["train", "dev", "test"]:
        sentences = [s for s in read(split) if s not in seen]
        seen |= set(sentences)
        np.random.default_rng(0).shuffle(sentences)
        texts.append(encode("\n".join(sentences)))
    return texts


def cut(ids):
    """The same number of evenly spaced pieces from every text, so they overlap if it is short."""
    starts = np.linspace(0, len(ids) - LENGTH - 1, WINDOWS).astype(int)
    return ids[starts[:, None] + np.arange(LENGTH + 1)]


def predict(w, x):
    return np.concatenate([softmax(forward(w, rows)[0]) for rows in np.array_split(x, len(x) // 32 + 1)])


def lesson(name, teacher, train):
    """Pieces of text, and the teacher's distributions, or None if the text itself is the target.

    name is '30000 text', '30000 teacher', 'written text' or 'written teacher'.
    """
    source, target = name.split()[:2]
    if source == "written":
        rng = np.random.default_rng(0)
        first = rng.choice(train, WINDOWS)
        parts = [write(teacher, f, LENGTH, rng) for f in np.array_split(first, 24)]
        pieces, probs = (np.concatenate(p) for p in zip(*parts))
    else:
        pieces = cut(train[: int(source)])
        probs = predict(teacher, pieces[:, :-1]) if target == "teacher" else None
    return pieces, probs.astype(np.float16) if target == "teacher" else None
