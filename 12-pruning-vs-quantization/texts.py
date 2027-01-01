"""Texts from two treebanks as lists of character numbers, and the score of a model on them."""

import re
import sys
from pathlib import Path

import numpy as np

from model import forward, softmax

HERE = Path(__file__).parent
DATA = HERE / "data"
ALPHABET = "\n abcçdefgğhıijklmnoöpqrsştuüvwxyz0.,'?-"
LENGTH = 128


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


def pieces(ids, n=None):
    """Pieces without overlap (all or the first n), and the characters that come next."""
    n = n or (len(ids) - 1) // LENGTH
    return ids[: n * LENGTH].reshape(n, -1), ids[1 : n * LENGTH + 1].reshape(n, -1)


def bits(w, x, y):
    """Bits the model needs for every character, same shape as y."""
    p = np.concatenate([softmax(forward(w, rows)[0]) for rows in np.array_split(x, len(x) // 32 + 1)])
    return -np.log2(np.take_along_axis(p, y[..., None], axis=-1)[..., 0] + 1e-12)


def interval(per_piece):
    """95% bootstrap interval of a mean. Whole pieces are drawn, their characters are not independent."""
    drawn = np.random.default_rng(0).integers(0, len(per_piece), (2000, len(per_piece)))
    return np.percentile(per_piece[drawn].mean(axis=1), [2.5, 97.5])
