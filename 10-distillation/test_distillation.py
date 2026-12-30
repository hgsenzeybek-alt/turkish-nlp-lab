import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many threads only slow down such small matrices

import numpy as np

from lessons import ALPHABET, HERE, LENGTH, cut, encode, load_weights, predict
from model import loss_and_grads, softmax, write
from train import bits, new_student, train

TEXT = encode("evlerimizden geldi, sonra okula gitti\n" * 12)
TEACHER = load_weights(HERE / "weights.npz")


def test_gradients_match_numerical_ones():
    rng = np.random.default_rng(0)
    w = {k: rng.normal(0, 0.3, p.shape) for k, p in new_student(0, dim=8).items()}
    x, targets = TEXT[:60].reshape(2, 30), softmax(rng.normal(0, 2, (2, 30, len(ALPHABET))))
    _, grads = loss_and_grads(w, x, targets)
    for name, p in list(w.items()):
        direction, loss = rng.normal(size=p.shape), []
        for sign in [1, -1]:
            w[name] = p + sign * 1e-5 * direction
            loss.append(loss_and_grads(w, x, targets)[0])
        w[name] = p
        np.testing.assert_allclose((loss[0] - loss[1]) / 2e-5, (grads[name] * direction).sum(), rtol=1e-4)


def test_nothing_is_left_to_learn_from_yourself():
    """If the targets are the model's own predictions, the gradient is zero."""
    w, x = new_student(0), TEXT[:60].reshape(2, 30)
    _, grads = loss_and_grads(w, x, predict(w, x))
    assert max(np.abs(g).max() for g in grads.values()) < 1e-6


def test_written_text_comes_with_the_right_probabilities():
    """The step-by-step version with kept keys and values must agree with the ordinary one."""
    ids, probs = write(TEACHER, encode("ab\n"), 40, np.random.default_rng(0))
    assert ids.shape == (3, 41) and probs.shape == (3, 40, len(ALPHABET))
    np.testing.assert_allclose(probs, predict(TEACHER, ids[:, :-1]), atol=1e-4)


def test_written_characters_follow_the_probabilities():
    ids, probs = write(TEACHER, np.full(20_000, ALPHABET.index("k")), 1, np.random.default_rng(0))
    np.testing.assert_allclose(np.bincount(ids[:, 1], minlength=len(ALPHABET)) / 20_000, probs[0, 0], atol=0.015)


def test_pieces_cover_a_short_text():
    pieces = cut(np.arange(1000))
    assert pieces.min() == 0 and pieces.max() == 999 and pieces.shape[1] == LENGTH + 1
    assert (np.diff(pieces, axis=1) == 1).all()


def test_a_student_learns_from_a_teacher():
    pieces = cut(TEXT)[::200]
    probs = predict(TEACHER, pieces[:, :-1])
    before = bits(new_student(0), TEXT).mean()
    w, after, _ = train(new_student(0), pieces, probs, TEXT, steps=60, every=20)
    assert after < before - 1 and w["tok"].shape == (len(ALPHABET), 48)


def test_the_best_weights_are_returned_and_not_the_last_ones():
    """Trained on one text and scored on another, a student gets worse again."""
    other = encode("bugün hava çok güzel, dışarı çıkalım mı?\n" * 12)
    w, best, step = train(new_student(0), cut(TEXT)[::200], None, other, steps=200, rate=1e-2, every=10)
    assert step < 200
    np.testing.assert_allclose(bits(w, other).mean(), best)
