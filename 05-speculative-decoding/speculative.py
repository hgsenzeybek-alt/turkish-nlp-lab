"""An n-gram draft model and speculative decoding (Leviathan et al., 2023; Chen et al., 2023)."""

import numpy as np

from model import softmax


class NgramDraft:
    """Character n-gram model. Witten-Bell smoothing mixes in all shorter contexts."""

    def __init__(self, ids, order, vocab):
        self.order, self.vocab, self.cache = order, vocab, {}
        ids = [int(i) for i in ids]
        self.counts = {}
        for n in range(order):
            for i in range(n, len(ids)):
                row = self.counts.setdefault(tuple(ids[i - n:i]), {})
                row[ids[i]] = row.get(ids[i], 0) + 1

    def probs(self, text):
        """Distribution of the next character, given all characters so far."""
        n = min(self.order - 1, len(text))
        return self._probs(tuple(text[len(text) - n:]))

    def _probs(self, context):
        if context not in self.cache:
            shorter = self._probs(context[1:]) if context else np.full(self.vocab, 1 / self.vocab)
            row = self.counts.get(context)
            if row:
                p = len(row) * shorter
                for token, n in row.items():
                    p[token] += n
                shorter = p / (len(row) + sum(row.values()))
            self.cache[context] = shorter
        return self.cache[context]


def sharpen(p, temperature):
    """Apply a temperature. At 0 all probability goes to the best character (greedy)."""
    if temperature == 0:
        return np.eye(len(p))[p.argmax()]
    if temperature == 1:
        return p
    p = p ** (1 / temperature)
    return p / p.sum()


def draw(p, rng):
    return min(int(np.searchsorted(p.cumsum(), rng.random() * p.sum(), side="right")), len(p) - 1)


def accept(drafted, q, p, rng):
    """Check the drafted characters from left to right and return the text to keep.

    q[i] is the draft's distribution at place i and p[i] the target's; p has one row more.
    Keeping a guess with probability p/q and otherwise drawing from what the draft had
    underrated gives exactly the target's distribution, however bad the draft is.
    """
    for i, token in enumerate(drafted):
        if rng.random() * q[i][token] >= p[i][token]:
            rest = np.maximum(p[i] - q[i], 0)
            return [*drafted[:i], draw(rest if rest.sum() > 0 else p[i], rng)]
    return [*drafted, draw(p[len(drafted)], rng)]


def generate(target, prompt, length, rng, draft=None, k=0, temperature=1.0):
    """Extend prompt to `length` characters. Returns the text and what each target pass added.

    With k=0 this is ordinary decoding: one pass, one character.
    """
    text, cache = [int(i) for i in prompt], target.new_cache()
    target.forward(np.array([text[:-1]]), cache)
    pieces = []
    while len(text) < length:
        drafted, q = [], []
        for _ in range(min(k, length - len(text) - 1)):
            q.append(sharpen(draft.probs(text + drafted), temperature))
            drafted.append(draw(q[-1], rng))
        # The last character is not in the cache yet, so it goes in together with the guesses.
        # Entries of rejected guesses need no clean-up: the next pass overwrites them.
        start = len(text) - 1
        logits = target.forward(np.array([[text[-1], *drafted]]), cache, start)[0]
        p = [sharpen(row, temperature) for row in softmax(logits.astype(np.float64))]
        pieces.append(accept(drafted, q, p, rng))
        text += pieces[-1]
    return text, pieces
