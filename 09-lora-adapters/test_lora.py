import numpy as np

from adapt import TABLES, Full, Lora, train
from experiment import ALPHABET, BASE, bits, clean, encode, fold, to_ascii
from model import loss_and_grads

TEXT = encode("evlerimizden geldi, sonra okula gitti\n" * 12)
X, Y = TEXT[:60].reshape(2, 30), TEXT[1:61].reshape(2, 30)


def tiny(seed=0):
    """A small model in double precision, so that gradients can be checked numerically."""
    rng = np.random.default_rng(seed)
    shapes = {"tok": (len(ALPHABET), 8), "pos": (30, 8), "out": (8, len(ALPHABET))}
    for i in range(2):
        shapes |= {f"qkv{i}": (8, 24), f"proj{i}": (8, 8), f"up{i}": (8, 16), f"down{i}": (16, 8)}
    return {name: rng.normal(0, 0.3, shape) for name, shape in shapes.items()}


def check_gradient(method):
    rng = np.random.default_rng(1)
    method.params = {k: p + rng.normal(0, 0.1, p.shape) for k, p in method.params.items()}
    grads = method.grads(loss_and_grads(method.weights(), X, Y, heads=2)[1])
    for key, p in method.params.items():
        direction, eps = rng.normal(size=p.shape), 1e-5
        loss = []
        for sign in [1, -1]:
            method.params[key] = p + sign * eps * direction
            loss.append(loss_and_grads(method.weights(), X, Y, heads=2)[0])
        method.params[key] = p
        np.testing.assert_allclose((loss[0] - loss[1]) / (2 * eps), (grads[key] * direction).sum(), rtol=1e-4)


def test_gradients_match_numerical_ones():
    check_gradient(Lora(tiny(), rank=2))
    check_gradient(Full(tiny()))


def test_a_fresh_adapter_changes_nothing():
    for method in [Lora(BASE, 4), Full(BASE)]:
        w = method.weights()
        assert all(np.array_equal(w[name], BASE[name]) for name in BASE)


def test_training_leaves_the_base_model_alone_and_keeps_the_rank():
    before = {name: w.copy() for name, w in BASE.items()}
    score = lambda w: bits(w, TEXT).mean()
    w, best, _ = train(Lora(BASE, 2), TEXT, 1e-3, 10, score, every=5, batch=2)
    assert best < score(BASE) and all(np.array_equal(BASE[name], before[name]) for name in BASE)
    assert np.linalg.matrix_rank(w["up0"] - BASE["up0"], tol=1e-4) == 2
    assert all(w[name] is BASE[name] for name in [*TABLES, "pos"])


def test_sizes():
    assert Full(BASE).size() == 616_448 and Full(BASE, TABLES).size() == 2 * len(ALPHABET) * 128
    # Per layer: qkv 128 + 384, proj 128 + 128, up 128 + 512, down 512 + 128
    assert Lora(BASE, 1).size() == 3 * 2048 and Lora(BASE, 8).size() == 8 * 3 * 2048


def test_the_rule_moves_probability_and_loses_none():
    p = np.random.default_rng(0).dirichlet(np.ones(len(ALPHABET)), 5)
    q = fold(p)
    np.testing.assert_allclose(q.sum(axis=1), 1)
    s, sh = ALPHABET.index("s"), ALPHABET.index("ş")
    np.testing.assert_allclose(q[:, s], p[:, s] + p[:, sh])
    assert (q[:, sh] == 0).all()


def test_ascii_spelling():
    assert clean("IŞIK Çığ") == "ışık çığ" and to_ascii("ışık çığ, öğün") == "isik cig, ogun"
