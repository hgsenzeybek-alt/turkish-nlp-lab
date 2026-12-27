import numpy as np

import policies
from experiment import ALPHABET, IS_LETTER, MODEL, clean, encode, place_in_word

TEXT = "evlerimizden geldi, sonra okula"


def read(text, slots, policy=None):
    cache = MODEL.new_cache(1, slots)
    p = [MODEL.step(np.array([c]), now, cache, policy) for now, c in enumerate(encode(text))]
    return np.concatenate(p), cache


def kept(text, slots, policy):
    """The cached characters of the first layer, in text order."""
    return "".join(text[i] for i in sorted(read(text, slots, policy)[1].position[0, 0]))


def plain_transformer(ids):
    """The usual computation over the whole text, without any cache."""
    def norm(x):
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)

    w, time = MODEL.w, len(ids)
    x = w["tok"][ids] + w["pos"][:time]
    for i in range(MODEL.layers):
        q, k, v = (norm(x) @ w[f"qkv{i}"]).reshape(time, 3, MODEL.heads, -1).transpose(1, 2, 0, 3)
        scores = q @ k.swapaxes(1, 2) / np.sqrt(q.shape[-1]) + np.triu(np.full((time, time), -1e9), 1)
        att = np.exp(scores - scores.max(axis=-1, keepdims=True))
        att /= att.sum(axis=-1, keepdims=True)
        x = x + (att @ v).swapaxes(0, 1).reshape(time, -1) @ w[f"proj{i}"]
        x = x + np.maximum(norm(x) @ w[f"up{i}"], 0) @ w[f"down{i}"]
    e = np.exp(norm(x) @ w["out"])
    return e / e.sum(axis=-1, keepdims=True)


def test_large_enough_cache_changes_nothing():
    np.testing.assert_allclose(read(TEXT, len(TEXT))[0], plain_transformer(encode(TEXT)), atol=1e-4)


def test_nothing_changes_before_the_first_eviction():
    small, large = read(TEXT, 10, policies.recent)[0], read(TEXT, 40)[0]
    np.testing.assert_allclose(small[:10], large[:10], atol=1e-6)
    assert np.abs(small[10:] - large[10:]).max() > 1e-3


def test_evicted_characters_have_no_direct_influence():
    """One layer sees exactly the window. With more layers, old characters live on in kept values."""
    a, b = (read(first + TEXT[:13], 8, policies.recent)[1] for first in "ak")
    np.testing.assert_array_equal(a.keys[0], b.keys[0])
    assert np.abs(a.values[2] - b.values[2]).max() > 0


def test_what_the_policies_keep():
    assert kept(TEXT, 8, policies.recent) == TEXT[-8:]
    assert kept(TEXT, 8, policies.first_and_recent) == TEXT[0] + TEXT[-7:]
    assert kept(TEXT, 8, policies.make_word_ends(0.5, IS_LETTER)) == ",  okula"


def test_attention_policies_evict_the_least_attended():
    position, attention = np.array([[0, 4, 6, 9]]), np.array([[5.0, 4.0, 1.0, 0.1]])
    assert policies.make_attention_total(0.25)(position, None, attention, 10).argmin() == 2
    # Per step the scores are 0.50, 0.67 and 0.25. The last entry is new and protected.
    assert policies.make_attention_per_step(0.25)(position, None, attention, 10).argmin() == 2
    old = np.array([[9.0, 8.0, 7.0, 0.1]])
    assert policies.make_attention_total(0.25)(position, None, old, 10).argmin() == 2
    assert policies.make_attention_per_step(0.25)(position, None, old, 10).argmin() == 0


def test_place_in_word():
    text = ("ev, okula " * 13)[:128]
    places = [1, 2, 0, 0, 1, 2, 3, 4, 5, 0]
    assert place_in_word(encode(text)[None])[0, :10].tolist() == places[4:] + places[:4]


def test_turkish_lower_case():
    assert clean("IŞIK İzmir") == "ışık izmir" and set(clean("Ağ 12!")) <= set(ALPHABET)
