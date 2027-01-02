"""Does a language model with experts predict like a large model while reading as few weights as a small one?"""

import numpy as np

from model import count, forward
from texts import ALPHABET, HERE, LENGTH, bits, encode, interval, load, pieces
from train import EXPERTS, NAMES, SEEDS, full_precision

ROUTER, TABLE = "experts router", "experts table"
EXAMPLE = "akşam eve geldiğimizde çocuklar uyuyordu."


def load_models():
    stored, models = np.load(HERE / "models.npz"), {name: {} for name in NAMES}
    for key in stored.files:
        name, k = key.split("/")
        models[name][k] = stored[key]
    return {name: full_precision(w) for name, w in models.items()}


def experts_used(w, x):
    """The expert of every character in every layer, shape (layers, texts, characters)."""
    parts = [forward(w, rows)[1][0] for rows in np.array_split(x, len(x) // 32 + 1)]
    return np.stack([np.concatenate([tape[i][-1][2] for tape in parts]).reshape(x.shape) for i in range(len(parts[0]))])


def entropy(a):
    p = np.unique(a, return_counts=True)[1] / a.size
    return -(p * np.log2(p)).sum()


def explained(expert, feature):
    """Share of the choice of expert (its entropy) that is known once the feature is known."""
    both = entropy(expert * 1000 + feature)
    return (entropy(expert) + entropy(feature) - both) / entropy(expert)


def features(x):
    """What the router could go by, for every character except the first of each text."""
    letter, place = np.isin(x, encode("abcçdefgğhıijklmnoöpqrsştuüvwxyz0'")), np.zeros_like(x)
    for t in range(x.shape[1]):
        place[:, t] = np.where(letter[:, t], (place[:, t - 1] if t else 0) + 1, 0)
    return {"the character itself": x[:, 1:], "the character before it": x[:, :-1],
            "its place in the word": np.minimum(place, 15)[:, 1:],
            "both characters": (x[:, 1:] * len(ALPHABET) + x[:, :-1])}


def wrong_experts(w, x, y, used, layers):
    """Score when every character in these layers is sent to a random other expert."""
    rng, scores = np.random.default_rng(0), []
    for rows in np.array_split(np.arange(len(x)), len(x) // 32 + 1):
        choices = used[:, rows].reshape(len(used), -1).copy()
        for i in layers:
            choices[i] = (choices[i] + rng.integers(1, EXPERTS, choices[i].size)) % EXPERTS
        logits = forward(w, x[rows], choices)[0].astype(np.float64)
        logits -= np.logaddexp.reduce(logits, axis=-1, keepdims=True)
        scores.append(-np.take_along_axis(logits, y[rows][..., None], axis=-1).mean() / np.log(2) * len(rows))
    return sum(scores) / len(x)


def show(c):
    return {" ": "_", "\n": "/"}.get(c, c)


def main():
    train, _, test = load()
    x, y = pieces(test)
    models, scores = load_models(), np.load(HERE / "scores.npz")
    counts = np.bincount(train, minlength=len(ALPHABET)) / len(train)
    print(f"{y.size:,} test characters, letter frequencies only {-np.log2(counts[y]).mean():.3f} bits\n")
    print("model             stored  read per character    bits   each seed")
    mean = {}
    for name in NAMES:
        per_seed = [scores[f"{name}/{seed}"] for seed in SEEDS]
        mean[name] = np.mean(per_seed, axis=0)
        stored, read = count(models[name])
        print(f"{name:<15} {stored:>8,} {read:>19,}   {mean[name].mean():.3f}   {' '.join(f'{s.mean():.3f}' for s in per_seed)}")
        assert abs(bits(models[name], x, y).mean() - per_seed[0].mean()) < 1e-4  # scores.npz fits models.npz
    print("\nDifferences in bits per character, negative if the first is better (95% interval)")
    for first, second in [(ROUTER, name) for name in NAMES if name != ROUTER] + [(TABLE, "dense 256"), (TABLE, "dense 512")]:
        difference = mean[first] - mean[second]
        low, high = interval(difference)
        print(f"{first} - {second:<13} {difference.mean():+.3f} ({low:+.3f} to {high:+.3f})")

    used = {name: experts_used(models[name], x) for name in [ROUTER, TABLE]}
    print("\nShare of the characters that go to each expert, and the characters it gets most")
    for name, layers in used.items():
        for i, expert in enumerate(layers[:1] if name == TABLE else layers):
            print(f"{name}, layer {i + 1}")
            for e in range(EXPERTS):
                got = np.bincount(x[expert == e], minlength=len(ALPHABET))
                top = [c for c in np.argsort(-got)[:6] if got[c]]
                print(f"  {e}  {(expert == e).mean():5.1%}  " + "  ".join(f"{show(ALPHABET[c])} {got[c] / got.sum():.0%}" for c in top))

    print("\nHow much of the router's choice is known from ...")
    for label, feature in features(x).items():
        print(f"{label:<24}", "  ".join(f"layer {i + 1} {explained(e[:, 1:], feature):.0%}" for i, e in enumerate(used[ROUTER])))

    print("\nA text and the expert of every character")
    print("text    ", "".join(show(c) for c in EXAMPLE))
    for i, expert in enumerate(experts_used(models[ROUTER], encode(EXAMPLE)[None])):
        print(f"layer {i + 1} ", "".join(map(str, expert[0])))

    print("\nBits per character if characters go to a random wrong expert")
    for name in used:
        for label, layers in [("none", []), ("layer 1", [0]), ("layer 2", [1]), ("both", [0, 1])]:
            print(f"{name}  {label:<8} {wrong_experts(models[name], x, y, used[name], layers):.3f}")

    print("\nHow often the next character needs the expert that was just used, and experts in 16 characters")
    for name, layers in used.items():
        for i, e in enumerate(layers):
            runs = e.reshape(-1, 16)
            chance = sum((e == k).mean() ** 2 for k in range(EXPERTS))
            print(f"{name}  layer {i + 1}  same {(e[:, 1:] == e[:, :-1]).mean():.1%} (chance {chance:.1%})  "
                  f"different in 16: {np.mean([len(set(r)) for r in runs]):.1f} of {EXPERTS}")


if __name__ == "__main__":
    main()
