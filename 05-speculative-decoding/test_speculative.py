import numpy as np

from model import Transformer, softmax
from speculative import NgramDraft, accept, generate

TEXT = np.random.default_rng(0).integers(0, 6, 400)


def tiny():
    return Transformer(6, context=24, dim=16, layers=2, heads=2)


def test_gradients_match_finite_differences():
    model = tiny()
    model.w = {k: w.astype(np.float64) * 10 for k, w in model.w.items()}
    ids, targets = TEXT[:20].reshape(2, 10), TEXT[1:21].reshape(2, 10)
    _, grads = model.loss_and_grads(ids, targets)
    for name, w in model.w.items():
        spot = np.unravel_index(np.abs(grads[name]).argmax(), w.shape)
        losses = []
        for step in [1e-5, -2e-5]:
            w[spot] += step
            losses.append(model.loss_and_grads(ids, targets)[0])
        np.testing.assert_allclose((losses[0] - losses[1]) / 2e-5, grads[name][spot], rtol=1e-3, err_msg=name)


def test_cache_gives_the_same_logits():
    model, cache = tiny(), tiny().new_cache()
    ids = TEXT[:12][None]
    parts = [model.forward(ids[:, a:b], cache, a) for a, b in [(0, 5), (5, 6), (6, 12)]]
    np.testing.assert_allclose(np.concatenate(parts, axis=1), model.forward(ids), atol=1e-5)


def test_ngram_probabilities_sum_to_one():
    draft = NgramDraft(TEXT, 3, 6)
    for context in [[], [1], [1, 2, 3], [5, 5, 5, 5]]:
        assert np.isclose(draft.probs(context).sum(), 1)


def test_accept_keeps_the_target_distribution():
    """A bad draft may cost speed, but must not change what is generated."""
    p, q = np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.2, 0.7])
    rng = np.random.default_rng(0)
    first = [accept([rng.choice(3, p=q)], [q], [p, p], rng)[0] for _ in range(20000)]
    np.testing.assert_allclose(np.bincount(first) / 20000, p, atol=0.015)


def test_greedy_text_does_not_depend_on_the_draft():
    model, rng = tiny(), np.random.default_rng(0)
    model.w["out"] *= 50  # clear winners, so that rounding cannot decide
    plain, slow = generate(model, TEXT[:4], 24, rng, temperature=0)
    assert len(slow) == 20
    for order in [1, 3]:
        fast, pieces = generate(model, TEXT[:4], 24, rng, NgramDraft(TEXT, order, 6), 4, temperature=0)
        assert fast == plain and len(pieces) <= 20


def test_a_perfect_draft_is_always_accepted():
    p = softmax(np.random.default_rng(0).normal(size=(5, 6)))
    rng = np.random.default_rng(1)
    drafted = [int(row.argmax()) for row in p[:4]]
    assert accept(drafted, p[:4], p, rng)[:4] == drafted
