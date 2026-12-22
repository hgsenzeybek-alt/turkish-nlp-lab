"""Can a model that only counts letters discover Turkish vowel harmony?"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from harmony import (
    VOWELS,
    CharNgram,
    harmony_rate,
    sample_words,
    split_vowels,
    transition_matrix,
)

HERE = Path(__file__).parent
ORDERS = range(1, 7)
N_SAMPLES = 5000
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])


def shuffled_vowels(words, seed=0):
    """Chance level: keep every consonant, deal the vowels out at random."""
    rng = random.Random(seed)
    pool = [ch for word in words for ch in word if ch in VOWELS]
    rng.shuffle(pool)
    deal = iter(pool)
    return ["".join(next(deal) if ch in VOWELS else ch for ch in word) for word in words]


def plot(matrix, rates, real, chance):
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"wspace": 0.28})

    left.imshow(matrix, cmap=BLUES, vmin=0, vmax=0.6)
    left.set_xticks(range(8), VOWELS)
    left.set_yticks(range(8), VOWELS)
    left.tick_params(length=0, labelsize=13)
    left.set_xlabel("next vowel", color=MUTED)
    left.set_ylabel("current vowel", color=MUTED)
    for i in range(8):
        for j in range(8):
            if matrix[i, j] >= 0.095:
                left.text(j, i, f"{matrix[i, j]:.0%}", ha="center", va="center", fontsize=9,
                          color="white" if matrix[i, j] > 0.3 else INK)
    for edge in range(9):
        left.axhline(edge - 0.5, color="white", lw=2)
        left.axvline(edge - 0.5, color="white", lw=2)
    left.spines[:].set_visible(False)
    left.set_title("Which vowel follows which", loc="left", fontsize=13, fontweight="bold", pad=12)

    right.axhline(real, color=MUTED, lw=1)
    right.axhline(chance, color=MUTED, lw=1)
    right.text(1, real + 0.008, f"real Turkish words {real:.0%}", color=MUTED, va="bottom")
    right.text(6, chance - 0.01, f"vowels shuffled {chance:.0%}", color=MUTED, va="top", ha="right")
    right.plot(list(ORDERS), rates, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
    for order, rate in zip(ORDERS, rates):
        above = rate > real  # keep labels off the reference line
        right.text(order if above else order + 0.1, rate + (0.014 if above else -0.012), f"{rate:.0%}",
                   va="bottom" if above else "top", ha="center" if above else "left")
    right.set_xlim(0.7, 6.6)
    right.set_ylim(0.45, 1.0)
    right.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    right.set_xlabel("n-gram order (letters seen, counting the next one)", color=MUTED)
    right.grid(axis="y", color=GRID, lw=0.8)
    right.set_axisbelow(True)
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    right.set_title("Harmonic vowel pairs in generated words", loc="left", fontsize=13,
                    fontweight="bold", pad=12)
    fig.savefig(HERE / "results.png", dpi=160, bbox_inches="tight", facecolor="white")


def main():
    words = (HERE / "data" / "boun_words.txt").read_text(encoding="utf-8").split()
    known = set(words)

    matrix = transition_matrix(words)
    groups, _ = split_vowels(matrix)
    print("Vowel groups found:", *(" ".join(sorted(g, key=VOWELS.index)) for g in groups), sep="\n  ")

    real, chance = harmony_rate(words), harmony_rate(shuffled_vowels(words))
    print(f"\nreal words      {real:.1%}\nshuffled vowels {chance:.1%}\n")

    rates = []
    print("order  harmony  new words  examples")
    for order in ORDERS:
        generated = sample_words(CharNgram(order).fit(words), N_SAMPLES, seed=order)
        new = [w for w in generated if w not in known]
        rates.append(harmony_rate(new))  # copied training words would inflate the score
        examples = [w for w in new if 5 <= len(w) <= 11][:4]
        print(f"{order:>5}  {rates[-1]:>7.1%}  {len(new) / len(generated):>9.0%}  {', '.join(examples)}")

    plot(matrix, rates, real, chance)


if __name__ == "__main__":
    main()
