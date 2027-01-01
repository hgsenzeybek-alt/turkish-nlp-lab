import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many threads only slow down such small matrices

import numpy as np
import pytest

from compress import choose, file_size, fit_scales, input_strength, position_bits, pruned_size, round_to, share_for, shrink, strongest
from model import loss_and_grads
from repair import repair
from texts import HERE, LENGTH, bits, encode, load_weights, pieces

TEXT = encode("evlerimizden geldi, sonra okula gitti\n" * 40)
WEIGHTS = load_weights(HERE / "weights.npz")
STRENGTH = input_strength(WEIGHTS, TEXT[:LENGTH][None])


def test_rounding_uses_the_allowed_number_of_values():
    values = np.random.default_rng(0).normal(size=32).astype(np.float32)
    errors = []
    for n_bits in [1, 2, 3, 4, 8]:
        rounded = round_to(values, fit_scales(values, n_bits, np.ones_like(values)), n_bits)
        assert len(np.unique(rounded)) <= 2**n_bits
        errors.append(((rounded - values) ** 2).mean())
    assert errors == sorted(errors, reverse=True) and errors[-1] < 1e-3


def test_important_weights_are_rounded_more_exactly():
    values = np.random.default_rng(0).normal(size=32).astype(np.float32)
    importance = np.ones_like(values)
    importance[3] = 1000
    plain, weighted = (round_to(values, fit_scales(values, 2, i), 2) for i in (np.ones_like(values), importance))
    assert abs(weighted[3] - values[3]) < abs(plain[3] - values[3])


def test_position_cost_by_hand():
    assert position_bits(0.5) == 1 and position_bits(1) == 0
    assert position_bits(0.25) == pytest.approx(0.8113, abs=1e-4)
    # Half of the weights with 4 bits, their scales, and one bit per weight for the positions
    assert pruned_size(0.5, 4) == 0.5 * 4.5 + 1


@pytest.mark.parametrize("size, n_bits", [(1.5, 2), (2.5, 4), (4.5, 8)])
def test_share_fills_the_size_exactly(size, n_bits):
    assert pruned_size(share_for(size, n_bits), n_bits) == pytest.approx(size)


def test_strongest():
    np.testing.assert_array_equal(strongest(np.array([[3, 1], [2, 4]]), 0.5), [[True, False], [False, True]])


@pytest.mark.parametrize("method, n_bits", [("none", 3), ("weights", 5), ("neurons", 4)])
def test_model_fits_and_only_removed_weights_are_zero(method, n_bits):
    keep = choose(WEIGHTS, STRENGTH, method, 3.5, n_bits)
    small, _ = shrink(WEIGHTS, STRENGTH, keep, n_bits)
    assert 3.45 < file_size(keep, n_bits, method == "weights") <= 3.5 + 1e-6
    for name, p in small.items():
        assert p.shape == WEIGHTS[name].shape
        np.testing.assert_array_equal(p != 0, keep[name])


def test_a_neuron_is_removed_on_both_sides():
    keep = choose(WEIGHTS, STRENGTH, "neurons", 3.5, 4)
    np.testing.assert_array_equal(keep["up0"][0], keep["down0"][:, 0])
    assert 0 < keep["up0"][0].sum() < 512 and keep["qkv0"].all()


def test_gradients_match_numerical_ones():
    rng = np.random.default_rng(0)
    w = {k: p.astype(np.float64) for k, p in WEIGHTS.items()}
    x, y = TEXT[:60].reshape(2, 30), TEXT[1:61].reshape(2, 30)
    _, grads = loss_and_grads(w, x, y)
    for name, p in list(w.items()):
        direction, loss = rng.normal(size=p.shape), []
        for sign in [1, -1]:
            w[name] = p + sign * 1e-7 * direction  # small, because of the kinks of max(x, 0)
            loss.append(loss_and_grads(w, x, y)[0])
        w[name] = p
        np.testing.assert_allclose((loss[0] - loss[1]) / 2e-7, (grads[name] * direction).sum(), rtol=1e-3)


def test_repair_helps_and_keeps_the_size():
    keep = choose(WEIGHTS, STRENGTH, "weights", 2.5, 3)
    before, _ = shrink(WEIGHTS, STRENGTH, keep, 3)
    after = repair(WEIGHTS, STRENGTH, keep, 3, TEXT, rate=1e-3, steps=15)
    x, y = pieces(TEXT, 8)
    assert bits(after, x, y).mean() < bits(before, x, y).mean() - 0.5
    assert all(np.array_equal(p != 0, keep[name]) for name, p in after.items())
