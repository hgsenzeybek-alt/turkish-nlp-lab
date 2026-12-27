"""Which cache entry has to go? Each policy scores all entries, and the lowest score is evicted.

The arguments are arrays (texts, slots): the position of each cached character, the character itself,
and the attention it has received so far. `now` is the position of the character that needs a slot.
`share` is the part of the slots that is reserved for the most recent characters.
"""

import numpy as np

PROTECTED = 1e6  # larger than any score below


def recent_ones(position, now, share):
    return PROTECTED * (position >= now - int(position.shape[1] * share))


def recent(position, char, attention, now):
    """Sliding window: the oldest entry goes."""
    return position


def make_random(seed=0):
    rng = np.random.default_rng(seed)
    return lambda position, char, attention, now: rng.random(position.shape)


def first_and_recent(position, char, attention, now):
    """Sliding window that never gives up the very first characters (as in StreamingLLM)."""
    return position + PROTECTED * (position < max(1, position.shape[1] // 8))


def make_attention_total(share):
    """Keep what has received the most attention in total (as in H2O)."""
    return lambda position, char, attention, now: attention + recent_ones(position, now, share)


def make_attention_per_step(share):
    """The same, divided by the time an entry has been in the cache."""
    return lambda position, char, attention, now: attention / (now - position) + recent_ones(position, now, share)


def make_word_ends(share, is_letter):
    """Letters go before spaces and punctuation, and old ones go before new ones."""
    return lambda position, char, attention, now: (
        position + 1000 * ~is_letter[char] + recent_ones(position, now, share))
