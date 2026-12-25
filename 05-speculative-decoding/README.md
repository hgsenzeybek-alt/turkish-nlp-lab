# How much of a language model's work can a letter-counting model do for it?

A local LLM writes one token per pass through the whole network, and each pass has to read all
weights from memory. Speculative decoding saves passes: a small draft model guesses the next few
tokens, and the large model checks all of them in a single pass. This mini project builds the method
from scratch for Turkish, with a character n-gram model as the draft and a small transformer as the
target.

With a 5-gram draft and four guesses, the transformer writes 3.3 characters per pass instead of one,
from exactly the same distribution as without a draft.

## What it does

1. **Trains a target model**: a character-level transformer in NumPy (3 layers, 616,448 weights) with
   a KV cache, so that a pass only computes the new characters.
2. **Counts n-grams** of order 1 to 6 on the same training text and uses them as drafts.
3. **Generates** 96 characters for each of 200 prompts from held-out text, with and without a draft,
   and counts the target passes.

On held-out text the transformer needs 2.12 bits per character (lower is better). All rows below use
four guesses per pass. "Kept" is the average chance that a guess survives the check, computed on real
text. The last two columns are measured while generating.

| Draft order | Bits per character | Kept | Characters per pass, sampling | Characters per pass, greedy |
|------------:|-------------------:|-----:|------------------------------:|----------------------------:|
| 1 | 4.54 | 27.7% | 1.37 | 1.22 |
| 2 | 3.56 | 46.4% | 1.80 | 2.20 |
| 3 | 2.98 | 60.4% | 2.28 | 2.22 |
| 4 | 2.49 | 74.3% | 2.93 | 2.63 |
| 5 | 2.26 | 80.5% | 3.29 | 3.95 |
| 6 | 2.23 | 79.3% | 3.18 | 4.06 |

In greedy decoding, where the best character is always taken, all 200 texts are identical to those of
ordinary decoding, for every draft. For sampling, a test checks that the check step reproduces the
target's distribution even when the draft is bad.

One sampled text, cut where each target pass ended (`/` is a line break):

```
kızım benden yemek istedi./nöbet >>>  h|att|a| |o sır|ad|a sör|meye |mi|?/küç|ük s|anır|lar|ı kam|erl|e|ri ka| ...
```

## Why it works

If the draft gives a character probability q and the target gives it p, the guess is kept with
probability min(1, p/q). After a rejection the character is drawn from the part of p that the draft
had underrated. The two steps add up to exactly p, so a bad draft costs speed but never quality.

More guesses help less and less, because everything after the first rejected guess is thrown away:

| Guesses per pass (5-gram, sampling) | 1 | 2 | 4 | 8 | 16 |
|---|--:|--:|--:|--:|--:|
| Characters per pass | 1.79 | 2.41 | 3.29 | 4.20 | 4.79 |

The draft also has to resemble the target, not just be good. The 6-gram predicts real text slightly
better than the 5-gram (2.23 vs. 2.26 bits), but its guesses are kept slightly less often.

## Are Turkish suffixes easier to guess than stems?

A little, and only later in the word. The table compares letters at the same place in the word, since
the place alone already changes how easy a letter is. A letter counts as suffix from the point where the word stops
matching its lemma.

| Letter in the word | 4 | 5 | 6 | 7 | 8 | 9 |
|---|--:|--:|--:|--:|--:|--:|
| Stem, guess kept | 84% | 81% | 69% | 72% | 68% | 69% |
| Suffix, guess kept | 85% | 80% | 74% | 77% | 76% | 79% |

Up to the fifth letter there is no real difference. After that, guesses are kept 5 to 10 points
more often in suffixes. A likely reason is that a 5-gram, which sees four letters, meets the same
few suffixes again and again, while the middle of a long stem is rare.

## Limitations

- This is a toy model. Its tokens are characters, and it writes word-like but mostly meaningless
  Turkish. No real LLM was run. Real systems predict subwords, which are harder to guess than letters.
- The 5-gram is unusually close to the target here (2.26 vs. 2.12 bits). With a much stronger target,
  a letter-counting draft would be kept less often.
- Passes are not time. In two runs, four guesses from the 5-gram made sampling 1.9 to 2.2 times
  faster, not 3.3 times, because drafting and longer passes cost something too. The bad 1-gram draft
  made it slower. Timings of such a small model are noisy and say little about real hardware.
- Greedy text from a small model tends to repeat itself, which makes it easier to guess.
- Stems are found by comparing a word with its lemma, so a changed consonant (*kulak*, *kulağı*)
  already counts as suffix.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (one to two
minutes). The trained weights are included as `weights.npz`.

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

`python train.py` trains the weights again, which takes 20 to 25 minutes on two cores. The numbers
above use the treebank versions of December 2026 (commits `09521f4` and `16a29ae`).

## Data

Training and test text come from the training and test splits of
[UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et al., 2022;
Marşan et al., 2022) and [UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet)
(Kuzgun et al.), both [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The text is
lower-cased and reduced to a small alphabet. `weights.npz` was trained on it and is shared under the
same licence. The method follows Leviathan et al. (2023) and Chen et al. (2023).
