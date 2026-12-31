"""Cut texts into chunks, rank the chunks for a question with BM25, and read them within a budget."""

import re

import numpy as np


def words(text, turkish=True):
    if turkish:
        text = text.replace("I", "ı").replace("İ", "i")
    return re.findall(r"\w+", text.lower())


def cut(text, size):
    """Consecutive pieces (start, end) of at most `size` characters that end between two words."""
    pieces, start = [], 0
    while len(text) - start > size:
        end = text.rfind(" ", start + 1, start + size + 1)
        end = end + 1 if 0 <= end < start + size else start + size
        pieces.append((start, end))
        start = end
    return pieces + [(start, len(text))]


class BM25:
    """The standard keyword ranking: rare question words count more, long chunks count less."""

    def __init__(self, documents, k1=1.2, b=0.75):
        self.ids = {}
        rows = [np.array([self.ids.setdefault(t, len(self.ids)) for t in d], dtype=int) for d in documents]
        count = np.array([np.bincount(row, minlength=len(self.ids)) for row in rows], dtype=np.float32)
        length = count.sum(axis=1, keepdims=True)
        found_in = (count > 0).sum(axis=0)
        idf = np.log(1 + (len(rows) - found_in + 0.5) / (found_in + 0.5))
        self.weight = idf * count * (k1 + 1) / (count + k1 * (1 - b + b * length / length.mean()))

    def scores(self, question):
        known = [self.ids[t] for t in set(question) if t in self.ids]
        return self.weight[:, known].sum(axis=1)


def overlapping(text, size):
    """Pieces of the same size, but each one starts in the middle of the one before."""
    halves = cut(text, size // 2)
    return [(a[0], b[1]) for a, b in zip(halves, halves[1:])] or halves


def widen(piece, size, length):
    """A passage of `size` characters around a piece, moved inwards at the ends of the text."""
    start = max(0, min((piece[0] + piece[1] - size) // 2, length - size))
    return start, min(length, start + size)


def read(ranked, budget):
    """Read passages (text, start, end) in order until `budget` characters are used up.

    What was already read is not paid for twice. Returns the positions that were read, per text.
    """
    seen = {}
    for text, start, end in ranked:
        have = seen.setdefault(text, set())
        new = [i for i in range(start, end) if i not in have][:budget]
        have.update(new)
        budget -= len(new)
        if budget == 0:
            break
    return seen
