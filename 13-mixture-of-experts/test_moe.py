import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many threads only slow down such small matrices

import numpy as np
import pytest

from experiment import explained
from model import count, expert_layer, forward, loss_and_grads, new_model, softmax
from texts import ALPHABET, encode
from train import letter_table, train

TEXT = encode("evlerimizden geldi, sonra okula gitti\n" * 40)
X, Y = TEXT[:60].reshape(2, 30), TEXT[1:61].reshape(2, 30)


def small(kind, scale=1):
    table = letter_table(TEXT, 4) if kind == "table" else None
    w = new_model(len(ALPHABET), 128, 16, 1 if kind == "dense" else 4, table, dim=32)
    return {k: p if k == "table" else p.astype(np.float64) * scale for k, p in w.items()}


@pytest.mark.parametrize("kind", ["dense", "router", "table"])
def test_gradients_match_numerical_ones(kind):
    rng, w = np.random.default_rng(0), small(kind, scale=5)
    _, grads = loss_and_grads(w, X, Y)
    assert set(grads) == set(w) - {"table"}
    for name, grad in grads.items():
        direction = rng.normal(size=grad.shape)
        # Small steps, because of the kinks of max(x, 0) and because no character may change its expert
        up, down = (loss_and_grads(w | {name: w[name] + s * 1e-7 * direction}, X, Y)[0] for s in [1, -1])
        np.testing.assert_allclose((up - down) / 2e-7, (grad * direction).sum(), rtol=1e-3, atol=1e-6)


def test_expert_layer_equals_a_loop_over_characters():
    w, g = small("router", scale=5), np.random.default_rng(0).normal(size=(20, 32))
    out, _ = expert_layer(w, 0, g, None)
    for row, result in zip(g, out):
        p = softmax(row @ w["route0"])
        e = p.argmax()
        np.testing.assert_allclose(result, p[e] * np.maximum(row @ w["up0"][e], 0) @ w["down0"][e])


@pytest.mark.parametrize("kind", ["router", "table"])
def test_only_the_chosen_expert_matters(kind):
    w, g, ids = small(kind), np.random.default_rng(0).normal(size=(1, 32)), np.array([3])
    out, used = expert_layer(w, 0, g, ids)
    chosen = used[2][0]
    for e in range(4):
        changed = w | {"up0": w["up0"].copy()}
        changed["up0"][e] *= 2
        assert np.allclose(expert_layer(changed, 0, g, ids)[0], out) == (e != chosen)


def test_later_characters_do_not_change_earlier_predictions():
    w, other = small("router", scale=5), X.copy()
    other[:, 20:] = 5
    np.testing.assert_allclose(forward(w, X)[0][:, :20], forward(w, other)[0][:, :20])


def test_count_by_hand():
    stored, read = count(small("router"))
    letters, shared = len(ALPHABET), 2 * (4 * 32 * 32 + 32 * 4)  # attention and router of two layers
    assert stored == 2 * letters * 32 + 128 * 32 + shared + 2 * 4 * 2 * 32 * 16
    assert read == letters * 32 + 2 * 32 + shared + 2 * 2 * 32 * 16


def test_letter_table_is_balanced():
    ids = np.repeat(np.arange(8), [8, 7, 6, 5, 5, 6, 7, 8])
    assert set(np.bincount(letter_table(ids, 4)[ids])) == {13}


def test_explained():
    a = np.array([0, 0, 1, 1])
    assert explained(a, a) == pytest.approx(1) and explained(a, np.array([0, 1, 0, 1])) == pytest.approx(0)


def test_training_helps_and_uses_several_experts():
    w = {k: p.astype(np.float32) for k, p in small("router").items()}
    after, score, _ = train(w, TEXT, TEXT[:600], steps=60, rate=1e-2, every=60)
    assert score < 2.5  # 5.3 bits without training
    assert len(set(forward(after, X)[1][0][0][-1][2])) > 1
