"""Does a small language model learn more from a larger one than from the text itself?"""

import os
from collections import defaultdict

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")  # more only get in the way of each other

import numpy as np

from lessons import ALPHABET, HERE, LENGTH, encode, load, load_weights, predict
from model import write
from train import SEEDS, SIZES

LETTERS = encode("abcçdefgğhıijklmnoöpqrsştuüvwxyz")


def cut_test(ids):
    """Pieces of the test text without overlap, and the characters that come next."""
    n = (len(ids) - 1) // LENGTH
    return ids[: n * LENGTH].reshape(n, -1), ids[1 : n * LENGTH + 1].reshape(n, -1)


def bits(p, y):
    return -np.log2(np.take_along_axis(p, y[..., None], axis=-1)[..., 0])


def interval(per_text):
    """95% bootstrap interval of a mean. Whole pieces are drawn, their characters are not independent."""
    drawn = np.random.default_rng(0).integers(0, len(per_text), (2000, len(per_text)))
    return np.percentile(per_text[drawn].mean(axis=1), [2.5, 97.5])


def show(ids):
    return "".join(ALPHABET[i] for i in ids).replace("\n", "/")


def main():
    train, _, test = load()
    x, y = cut_test(test)
    print(f"{len(train):,} characters for training, {y.size:,} for testing")
    teacher, students = load_weights(HERE / "weights.npz"), defaultdict(dict)
    for key, w in load_weights(HERE / "students.npz").items():
        name, seed, matrix = key.split("/")
        students[name, int(seed)][matrix] = w
    size = lambda w: sum(p.size for p in w.values())
    small = size(students["written text", 0])
    print(f"teacher {size(teacher):,} weights, student {small:,} ({small / size(teacher):.1%})\n")

    p_teacher = predict(teacher, x).astype(np.float64)
    of_teacher = bits(p_teacher, y)
    counts = np.bincount(train, minlength=len(ALPHABET)) / len(train)
    print(f"letter frequencies only  {-np.log2(counts[y]).mean():.3f} bits per character")
    print(f"teacher                  {of_teacher.mean():.3f}\n")

    # Distance to the teacher: the bits lost by believing the student where the teacher is right.
    scores, distance = {}, {}
    for key, w in students.items():
        p = predict(w, x).astype(np.float64)
        scores[key] = bits(p, y)
        distance[key] = (p_teacher * np.log2((p_teacher + 1e-12) / (p + 1e-12))).sum(axis=-1).mean()
    print(f"{'lesson':<20} " + "".join(f"  seed {s}" for s in SEEDS) + "    mean  distance to teacher")
    for name in dict.fromkeys(name for name, _ in students):
        own = [scores[name, s].mean() for s in SEEDS if (name, s) in scores]
        cells = "".join(f"{b:8.3f}" for b in own) + " " * 8 * (len(SEEDS) - len(own))
        away = np.mean([distance[name, s] for s in SEEDS if (name, s) in distance])
        print(f"{name:<20} {cells}{np.mean(own):8.3f}  {away:.3f}")

    mean = lambda name: np.mean([scores[name, s] for s in SEEDS], axis=0)
    whole = len(train)
    print("\nBits saved, 95% interval")
    pairs = [(f"{n} text", f"{n} teacher") for n in [*SIZES, whole]]
    pairs += [("written text", "written teacher"), (f"{whole} text", f"{SIZES[0]} teacher"),
              (f"{whole} text", f"{SIZES[1]} teacher"), (f"{whole} text", "written text"),
              (f"{whole} teacher", "written teacher"), (f"{whole} text long", f"{whole} teacher long"),
              (f"{whole} text long", f"{whole} teacher"), (f"{whole} teacher", f"{whole} teacher long")]
    for before, after in pairs:
        saved = (mean(before) - mean(after)).mean(axis=1)
        low, high = interval(saved)
        print(f"{before:<17} -> {after:<20} {saved.mean():+.3f} ({low:+.3f} to {high:+.3f})")

    # Where is the teacher's lesson better? A letter's place in its word, with the whole text to learn from.
    place, inside = np.zeros_like(x), np.zeros(len(x), dtype=int)
    for t in range(LENGTH):
        inside = np.where(np.isin(x[:, t], LETTERS), inside + 1, 0)
        place[:, t] = inside
    known = (np.arange(LENGTH) > 20) & np.isin(y, LETTERS)  # the start of the word is in the piece
    print("\nletter in the word   share  text  teacher's lesson  saved  teacher")
    for label, here in [("1", place == 0), ("2-4", (place > 0) & (place < 4)),
                        ("5-7", (place >= 4) & (place < 7)), ("8 and later", place >= 7)]:
        here = here & known
        a, b = mean(f"{whole} text")[here].mean(), mean(f"{whole} teacher")[here].mean()
        print(f"{label:<18} {here.sum() / known.sum():6.1%}  {a:.2f}  {b:16.2f}  {a - b:5.2f}  {of_teacher[here].mean():7.2f}")

    print("\nWhat the teacher expects after a text")
    for text in ["bu akşam bizim ev", "bu akşam bizim evde "]:
        p = predict(teacher, encode(text)[None])[0, -1]
        print(f"{text!r}: " + ", ".join(f"{show([i])!r} {p[i]:.0%}" for i in np.argsort(-p)[:8]))
    own = -(p_teacher * np.log2(p_teacher + 1e-12)).sum(axis=-1)
    print(f"On average it spreads its probability like {2 ** own.mean():.1f} equally likely characters")
    pieces, _ = write(teacher, encode("\n\n\n"), 70, np.random.default_rng(0))
    print("\nText written by the teacher, / is a line break")
    for piece in pieces:
        print(" ", show(piece[1:]))


if __name__ == "__main__":
    main()
