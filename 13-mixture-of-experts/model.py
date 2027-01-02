"""A small character-level transformer whose feed-forward layers are split into experts.

An ordinary (dense) model is the case of one expert. With several, each character uses only one per layer. Which
one is decided by a small router that learns with the rest, or by a fixed table with one entry per character.
"""

import numpy as np

HEADS = 4
BALANCE = 0.01  # how strongly training pushes the router to use all experts


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def norm(x):
    """RMS normalisation without weights. Returns the scale too, for the backward pass."""
    scale = np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)
    return x / scale, scale


def norm_back(grad, y, scale):
    return (grad - y * (y * grad).mean(axis=-1, keepdims=True)) / scale


def outer(left, right):
    return left.reshape(-1, left.shape[-1]).T @ right.reshape(-1, right.shape[-1])


def n_layers(w):
    return sum(name.startswith("qkv") for name in w)


def new_model(letters, length, hidden, experts=1, table=None, layers=2, dim=64, seed=0):
    """Random weights. hidden is the number of neurons in one expert."""
    shapes = {"tok": (letters, dim), "pos": (length, dim), "out": (dim, letters)}
    for i in range(layers):
        shapes |= {f"qkv{i}": (dim, 3 * dim), f"proj{i}": (dim, dim),
                   f"up{i}": (experts, dim, hidden), f"down{i}": (experts, hidden, dim)}
        if experts > 1 and table is None:
            shapes[f"route{i}"] = (dim, experts)
    rng = np.random.default_rng(seed)
    w = {name: rng.normal(0, 0.02, shape).astype(np.float32) for name, shape in shapes.items()}
    return w if table is None else w | {"table": table}


def route(w, i, g, ids):
    """The expert for every character, and the router's probabilities (None if nothing was learned)."""
    if f"route{i}" in w:
        p = softmax(g @ w[f"route{i}"])
        return p.argmax(axis=-1), p
    return (w["table"][ids] if "table" in w else np.zeros(len(g), dtype=int)), None


def expert_layer(w, i, g, ids, choice=None):
    """Feed-forward layer i for characters g (characters, dim). choice overrules the router."""
    wanted, p = route(w, i, g, ids)
    choice = wanted if choice is None else choice
    # The output is multiplied by the router's probability. Without that, no gradient would reach the router.
    gate = np.ones((len(g), 1), dtype=g.dtype) if p is None else np.take_along_axis(p, wanted[:, None], axis=1)
    y, parts = np.zeros_like(g), []
    for e in range(len(w[f"up{i}"])):
        rows = np.flatnonzero(choice == e)
        u = np.maximum(g[rows] @ w[f"up{i}"][e], 0)
        y[rows] = u @ w[f"down{i}"][e]
        parts.append((rows, u))
    return gate * y, (g, p, choice, gate, y, parts)


def forward(w, ids, choices=None):
    """Logits for ids (batch, time), and everything the backward pass needs."""
    batch, time = ids.shape
    mask = np.triu(np.full((time, time), -1e9, dtype=np.float32), 1)
    x, tape = w["tok"][ids] + w["pos"][:time], []
    for i in range(n_layers(w)):
        h, s1 = norm(x)
        q, k, v = (h @ w[f"qkv{i}"]).reshape(batch, time, 3, HEADS, -1).transpose(2, 0, 3, 1, 4)
        root = np.float32(np.sqrt(q.shape[-1]))
        att = softmax(q @ k.swapaxes(-1, -2) / root + mask)
        a = (att @ v).transpose(0, 2, 1, 3).reshape(batch, time, -1)
        x = x + a @ w[f"proj{i}"]
        g, s2 = norm(x)
        y, used = expert_layer(w, i, g.reshape(-1, g.shape[-1]), ids.ravel(), None if choices is None else choices[i])
        x = x + y.reshape(x.shape)
        tape.append((h, s1, q, k, v, att, a, g, s2, root, used))
    y, s = norm(x)
    return y @ w["out"], (tape, y, s)


def expert_back(w, i, used, dy, grads):
    """Gradient for the input of a feed-forward layer. Also returns the penalty for uneven use of the experts."""
    g, p, choice, gate, y, parts = used
    up, down = w[f"up{i}"], w[f"down{i}"]
    grads[f"up{i}"], grads[f"down{i}"] = np.zeros_like(up), np.zeros_like(down)
    dg, gated = np.zeros_like(g), gate * dy
    for e, (rows, u) in enumerate(parts):
        grads[f"down{i}"][e] = u.T @ gated[rows]
        du = (gated[rows] @ down[e].T) * (u > 0)
        grads[f"up{i}"][e] = g[rows].T @ du
        dg[rows] = du @ up[e].T
    if p is None:
        return dg, 0.0
    # Penalty of the Switch Transformer: share of the characters times mean probability, summed over the experts
    share = np.bincount(choice, minlength=len(up)).astype(g.dtype) / len(g)
    dp = np.tile(BALANCE * len(up) * share / len(g), (len(g), 1)).astype(g.dtype)
    dp[np.arange(len(g)), choice] += (dy * y).sum(axis=1)
    dscore = p * (dp - (p * dp).sum(axis=1, keepdims=True))
    grads[f"route{i}"] = g.T @ dscore
    return dg + dscore @ w[f"route{i}"].T, BALANCE * len(up) * (share * p.mean(axis=0)).sum()


def loss_and_grads(w, ids, targets):
    """Mean cross-entropy in nats plus the balance penalty, and the gradient for every weight matrix."""
    logits, (tape, y, s) = forward(w, ids)
    batch, time = ids.shape
    p = softmax(logits)
    at = targets[..., None]
    likely = np.take_along_axis(p, at, axis=-1)
    loss, grads = -np.log(likely + 1e-9).mean(), {}
    np.put_along_axis(p, at, likely - 1, axis=-1)
    d = p / np.float32(batch * time)
    grads["out"] = outer(y, d)
    dx = norm_back(d @ w["out"].T, y, s)
    for i in reversed(range(len(tape))):
        h, s1, q, k, v, att, a, g, s2, root, used = tape[i]
        dg, penalty = expert_back(w, i, used, dx.reshape(-1, dx.shape[-1]), grads)
        loss += penalty
        dx = dx + norm_back(dg.reshape(g.shape), g, s2)
        grads[f"proj{i}"] = outer(a, dx)
        da = (dx @ w[f"proj{i}"].T).reshape(batch, time, HEADS, -1).transpose(0, 2, 1, 3)
        datt = da @ v.swapaxes(-1, -2)
        dscore = att * (datt - (att * datt).sum(axis=-1, keepdims=True)) / root
        dqkv = np.stack([dscore @ k, dscore.swapaxes(-1, -2) @ q, att.swapaxes(-1, -2) @ da])
        dqkv = dqkv.transpose(1, 3, 0, 2, 4).reshape(batch, time, -1)
        grads[f"qkv{i}"] = outer(h, dqkv)
        dx = dx + norm_back(dqkv @ w[f"qkv{i}"].T, h, s1)
    grads["pos"], grads["tok"] = np.zeros_like(w["pos"]), np.zeros_like(w["tok"])
    grads["pos"][:time] = dx.sum(axis=0)
    np.add.at(grads["tok"], ids, dx)
    return loss, grads


def count(w):
    """Weights stored, and weights needed to read one character."""
    stored = sum(p.size for name, p in w.items() if name != "table")
    unused = sum(p[1:].size for name, p in w.items() if name[:2] in ("up", "do"))
    return stored, stored - unused - w["tok"][1:].size - w["pos"][1:].size  # one row of each table is enough
