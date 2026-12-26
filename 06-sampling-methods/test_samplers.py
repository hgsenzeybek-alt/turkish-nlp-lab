import numpy as np
import pytest

import samplers
from experiment import MODEL, encode, measure, whole_words

P = np.array([[0.5, 0.25, 0.15, 0.07, 0.03]])


def kept(p):
    return (p > 0).sum(axis=-1).tolist()


@pytest.mark.parametrize("method, value, count", [
    ("top_k", 2, 2), ("top_p", 0.5, 1), ("top_p", 0.6, 2), ("top_p", 0.8, 3), ("min_p", 0.25, 3), ("min_p", 0.6, 1)])
def test_number_of_kept_tokens(method, value, count):
    out = getattr(samplers, method)(P, value)
    assert kept(out) == [count]
    # What is kept is only rescaled, so the ratios between tokens stay the same.
    np.testing.assert_allclose(out[0, :count], P[0, :count] / P[0, :count].sum())


@pytest.mark.parametrize("method, value", [("temperature", 1), ("top_k", 5), ("top_p", 1.01), ("min_p", 0)])
def test_neutral_settings_change_nothing(method, value):
    np.testing.assert_allclose(getattr(samplers, method)(P, value), P)


def test_order_of_tokens_does_not_matter():
    shuffle = [3, 0, 4, 2, 1]
    for method, value in [("temperature", 0.5), ("top_k", 2), ("top_p", 0.8), ("min_p", 0.25)]:
        function = getattr(samplers, method)
        np.testing.assert_allclose(function(P[:, shuffle], value), function(P, value)[:, shuffle])


def test_only_top_k_ignores_how_sure_the_model_is():
    p = np.array([[0.96, 0.01, 0.01, 0.01, 0.01], [0.2, 0.2, 0.2, 0.2, 0.2]])
    assert kept(samplers.top_k(p, 3)) == [3, 3]
    assert kept(samplers.top_p(p, 0.9)) == [1, 5]
    assert kept(samplers.min_p(p, 0.1)) == [1, 5]


def test_temperature():
    np.testing.assert_allclose(samplers.temperature(P, 0.5), P**2 / (P**2).sum())
    assert samplers.temperature(P, 0).tolist() == [[1, 0, 0, 0, 0]]


def test_draw_follows_the_distribution():
    drawn = samplers.draw(np.repeat(P, 50000, axis=0), np.random.default_rng(0))
    np.testing.assert_allclose(np.bincount(drawn) / 50000, P[0], atol=0.01)


def test_cache_gives_the_same_distributions():
    ids, cache = encode("evlerimizden geldi")[None], MODEL.new_cache(1)
    parts = [MODEL.probs(ids[:, a:b], cache, a) for a, b in [(0, 7), (7, 8), (8, 18)]]
    np.testing.assert_allclose(np.concatenate(parts, axis=1), MODEL.probs(ids), atol=1e-4)


def test_cut_off_words_are_not_counted():
    assert whole_words("rimizden ev, okul gel") == ["ev", "okul"]
    assert whole_words(" ev okul ") == ["ev", "okul"]
    share, distinct = measure([" ev ev evv okul "], {"ev", "okul"}, 4)
    assert share == 0.75 and distinct == 3
