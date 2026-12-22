"""Vowel harmony helpers and a tiny character n-gram language model."""

import random
from collections import Counter, defaultdict

import numpy as np

VOWELS = "aıoueiöü"
BACK = set("aıou")
ALPHABET = set("abcçdefgğhıijklmnoöprsştuüvyz")
START, END = "^", "$"


def tr_lower(text):
    """Lowercase Turkish text (I -> ı, İ -> i), which str.lower() gets wrong."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def vowel_pairs(word):
    """Neighbouring vowels, ignoring consonants: 'kitaplar' -> [(i,a), (a,a)]."""
    vowels = [ch for ch in word if ch in VOWELS]
    return list(zip(vowels, vowels[1:]))


def harmony_rate(words):
    """Share of neighbouring vowel pairs that agree in backness."""
    pairs = [pair for word in words for pair in vowel_pairs(word)]
    if not pairs:
        return float("nan")
    return sum((a in BACK) == (b in BACK) for a, b in pairs) / len(pairs)


def transition_matrix(words):
    """8x8 matrix of P(next vowel | current vowel), in VOWELS order."""
    counts = np.zeros((len(VOWELS), len(VOWELS)))
    for word in words:
        for a, b in vowel_pairs(word):
            counts[VOWELS.index(a), VOWELS.index(b)] += 1
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)


def split_vowels(matrix):
    """Split the vowels in two using the sign of the second eigenvector.

    Nothing here knows about front and back vowels. The second eigenvector of a
    transition matrix highlights the grouping that the chain rarely leaves.
    """
    values, vectors = np.linalg.eig(matrix)
    second = vectors[:, np.argsort(-np.abs(values))[1]].real
    if second[0] > 0:  # eigenvector signs are arbitrary, keep 'a' negative
        second = -second
    groups = (
        {v for v, x in zip(VOWELS, second) if x < 0},
        {v for v, x in zip(VOWELS, second) if x >= 0},
    )
    return groups, second


class CharNgram:
    """Unsmoothed character model that sees the previous `order - 1` letters."""

    def __init__(self, order):
        self.order = order
        self.counts = defaultdict(Counter)

    def fit(self, words):
        for word in words:
            padded = START * (self.order - 1) + word + END
            for i in range(self.order - 1, len(padded)):
                self.counts[padded[i - self.order + 1 : i]][padded[i]] += 1
        return self

    def sample(self, rng, max_len=25):
        """Generate one word, retrying if it never reaches the end symbol."""
        while True:
            context, word = START * (self.order - 1), ""
            while len(word) <= max_len:
                options = self.counts[context]
                ch = rng.choices(list(options), weights=options.values())[0]
                if ch == END:
                    break
                word += ch
                context = (context + ch)[1:] if self.order > 1 else ""
            if word and len(word) <= max_len:
                return word


def sample_words(model, n, seed=0):
    rng = random.Random(seed)
    return [model.sample(rng) for _ in range(n)]
