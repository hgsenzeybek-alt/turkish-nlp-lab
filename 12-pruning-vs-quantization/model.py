"""The character-level transformer of project 05, with the gradients that are needed to repair it."""

import numpy as np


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


def forward(w, ids, heads=4):
    """Logits for ids (batch, time), and everything the backward pass needs."""
    batch, time = ids.shape
    mask = np.triu(np.full((time, time), -1e9, dtype=np.float32), 1)
    x, tape = w["tok"][ids] + w["pos"][:time], []
    for i in range(n_layers(w)):
        h, s1 = norm(x)
        q, k, v = (h @ w[f"qkv{i}"]).reshape(batch, time, 3, heads, -1).transpose(2, 0, 3, 1, 4)
        root = np.float32(np.sqrt(q.shape[-1]))
        att = softmax(q @ k.swapaxes(-1, -2) / root + mask)
        a = (att @ v).transpose(0, 2, 1, 3).reshape(batch, time, -1)
        x = x + a @ w[f"proj{i}"]
        g, s2 = norm(x)
        u = np.maximum(g @ w[f"up{i}"], 0)
        x = x + u @ w[f"down{i}"]
        tape.append((h, s1, q, k, v, att, a, g, s2, u, root))
    y, s = norm(x)
    return y @ w["out"], (tape, y, s)


def loss_and_grads(w, ids, targets, heads=4):
    """Mean cross-entropy in nats and its gradient for every weight matrix. targets are the next characters."""
    logits, (tape, y, s) = forward(w, ids, heads)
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
        h, s1, q, k, v, att, a, g, s2, u, root = tape[i]
        grads[f"down{i}"] = outer(u, dx)
        du = (dx @ w[f"down{i}"].T) * (u > 0)
        grads[f"up{i}"] = outer(g, du)
        dx = dx + norm_back(du @ w[f"up{i}"].T, g, s2)
        grads[f"proj{i}"] = outer(a, dx)
        da = (dx @ w[f"proj{i}"].T).reshape(batch, time, heads, -1).transpose(0, 2, 1, 3)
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
