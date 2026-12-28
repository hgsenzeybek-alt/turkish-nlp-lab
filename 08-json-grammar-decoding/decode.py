"""Greedy decoding and sampling under a grammar."""

import numpy as np

from grammar import END, NOTHING, advance, allowed
from words import ALPHABET, CONTEXT, INDEX, WIDTH, encode, prompt

_masks = {}


def mask(grammar):
    """0 for allowed characters and minus infinity for all others, computed once per grammar state."""
    if grammar not in _masks:
        _masks[grammar] = np.full(len(ALPHABET), -np.inf, dtype=np.float32)
        _masks[grammar][[INDEX[c] for c in allowed(grammar)]] = 0
    return _masks[grammar]


def generate(model, words, grammar=None, rng=None):
    """One answer per word, without the END character. An answer that never ends is cut off.

    Without rng the best character is always taken, with rng it is sampled at temperature 1.
    """
    cache = model.new_cache(len(words))
    logits = model.forward(np.array([encode(prompt(w)) for w in words]), cache)[:, -1]
    states, answers, running = [grammar] * len(words), [""] * len(words), np.ones(len(words), dtype=bool)
    for now in range(WIDTH + 1, CONTEXT + 1):
        if grammar is not None:
            logits = logits + np.array([mask(s) if r else 0 * logits[0] for s, r in zip(states, running)])
        if rng is not None:  # adding Gumbel noise and taking the maximum is the same as sampling
            logits = logits + rng.gumbel(size=logits.shape)
        chosen = logits.argmax(axis=1)
        for i in np.flatnonzero(running):
            c = ALPHABET[chosen[i]]
            if c == END:
                running[i] = False
            else:
                answers[i] += c
                states[i] = advance(states[i], c) if grammar is not None else None
        if not running.any() or now == CONTEXT:
            break
        logits = model.forward(chosen[:, None], cache, now)[:, -1]
    return [a if not r else a + "..." for a, r in zip(answers, running)]


def generate_skipping(model, word, grammar):
    """Greedy decoding that only asks the model where the grammar leaves a choice.

    Characters without an alternative are written directly and read by the model together with the
    next pass. Returns the answer and the number of passes, including the one that reads the word.
    """
    cache, answer, unread, start, passes = model.new_cache(1), "", prompt(word), 0, 0
    while grammar != ("empty",):
        options = allowed(grammar)
        if len(options) == 1:
            c = next(iter(options))
        else:
            logits = model.forward(encode(unread)[None], cache, start)[0, -1] + mask(grammar)
            start, unread, passes = start + len(unread), "", passes + 1
            c = ALPHABET[logits.argmax()]
        grammar = advance(grammar, c)
        assert grammar != NOTHING
        answer, unread = answer + c, unread + c
    return answer.rstrip(END), passes
