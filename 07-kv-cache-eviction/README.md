# How much of its KV cache can a small language model throw away?

A local LLM keeps the keys and values of every token it has read, so that it does not have to compute
them again. This KV cache grows with the text and can fill the memory of a small computer. One way out
is a cache with a fixed number of slots: when it is full, something is evicted. This mini project
builds such a cache from scratch and asks what should go, and what forgetting costs on Turkish text.

The model here can lose most of its cache. With 16 slots instead of up to 127 it needs 0.8% more bits
per character if the oldest entry is always evicted, and 0.5% more if spaces and punctuation are kept
longer than letters. Most of that small loss is not even missing information. It comes from position
numbers that no longer fit.

## What it does

1. **Loads a small transformer** (616,448 weights, one character per token), the one trained in
   [project 05](../05-speculative-decoding).
2. **Reads** 1,368 held-out texts of 128 characters one character at a time. Each of the three layers
   has its own cache with 4 to 64 slots. What is evicted is gone for good.
3. **Scores** the predictions for the second half of each text in bits per character (lower is better).

The full cache gives 2.123 bits. The table shows the extra bits with fewer slots:

| What is kept | 4 slots | 8 | 16 | 32 | 64 |
|--------------|--------:|--:|---:|---:|---:|
| Random entries | 1.657 | 0.993 | 0.518 | 0.273 | 0.130 |
| The first and the most recent | 0.970 | 0.051 | 0.020 | 0.006 | 0.000 |
| The most recent (sliding window) | 0.378 | 0.044 | 0.017 | 0.005 | 0.000 |
| Most attention in total | 0.378 | 0.051 | 0.020 | 0.005 | 0.000 |
| Most attention per step | 0.599 | 0.033 | 0.011 | 0.003 | 0.000 |
| Word ends (spaces, punctuation) | 0.378 | 0.030 | 0.010 | 0.004 | 0.000 |

The last three methods reserve a part of the slots for the most recent characters (75%, 50% and 75%,
chosen on development text). With 4 slots and a share of 75% nothing is left to choose, so two of them
equal the sliding window.

Compared with the sliding window, word ends save 0.015 bits at 8 slots (95% interval 0.013 to 0.017)
and 0.007 at 16 (0.005 to 0.008). The gain is reliable but small.

## Why it comes out that way

**Recent characters matter most.** Random eviction is far worse than any other method, even with 64
slots.

**Word ends are cheap to keep.** This is what 16 slots hold after the same text (`_` is a space, a dot
is an evicted character):

```
text            dün akşam arkadaşlarımla birlikte yeni açılan lokantaya git
sliding window  ...........................................an_lokantaya_git
word ends       ................................._...._......_lokantaya_git
```

The second cache still shows where the last words ended, and thus how long they were. With 8 slots the
sliding window loses sight of where a long word began, and that is where it suffers:

| Extra bits with 8 slots | No letter | Letter 1 | Letters 2-4 | Letters 5-7 | Letter 8 and later |
|---|--:|--:|--:|--:|--:|
| Sliding window | 0.064 | 0.017 | 0.027 | 0.052 | 0.094 |
| Word ends | 0.019 | 0.013 | 0.023 | 0.041 | 0.066 |

**Total attention favours old entries.** An entry that has been there for long has collected more
attention, even if nobody looks at it now. In the example above, the first layer still holds *dü*, the
first two letters of the text. Dividing by the time in the cache removes this advantage, and the method
then comes close to word ends without knowing what a word is.

## Is it the lost information that hurts?

Mostly not. As a check, the model reads only the last few characters from scratch before every
prediction. This is slow, because nothing is reused, but the model has no cache with gaps in it. The
characters are numbered either from 0, as at the start of a text, or with their original positions:

| Extra bits | 4 characters | 8 | 16 |
|---|--:|--:|--:|
| Read afresh, numbered from 0 | 0.267 | 0.020 | 0.001 |
| Read afresh, original positions | 0.573 | 0.060 | 0.019 |
| Sliding window, for comparison | 0.378 | 0.044 | 0.017 |

The first two rows see the same characters and differ only in the position numbers. Numbered from 0,
the last 16 characters are as good as the whole text up to 0.001 bits. With the original numbers the
loss is about as large as that of the sliding window. In training, the model never saw position 100
without 100 characters before it, and it does not cope well with that. The cached keys and values
already contain their position, so with this kind of position encoding they cannot simply be renumbered.

## Limitations

- This is a toy model that was trained on single sentences in random order, so it had no reason to learn
  to look far back. That 16 slots are enough says nothing about real LLMs, which do use long contexts.
  No real LLM was run.
- The model has learned position vectors. Many current LLMs use rotary positions, which depend on
  distance, so the effect of the position numbers may be different there.
- Keeping the first tokens helps in some large models, where they attract a lot of attention. It does
  not help here, but this is no evidence against it at that scale.
- Tokens are characters. With subwords, a space is usually part of a token, so the word-end rule would
  have to be rewritten.
- All heads of a layer share one eviction decision, and random eviction was run with one seed.
- The word-end rule was picked after comparing several variants on development text.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (about a minute on
four cores). The model weights are included as `weights.npz`.

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

The numbers above use the treebank versions of December 2026 (commits `09521f4` and `16a29ae`).

## Data

The texts come from the development and test splits of
[UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et al., 2022;
Marşan et al., 2022) and [UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet)
(Kuzgun et al.), without sentences that also occur in the training splits, on which the model was
trained. Both treebanks are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and
`weights.npz` is shared under the same licence. Keeping the first tokens follows StreamingLLM (Xiao et
al., 2023), keeping the most attended ones follows H2O (Zhang et al., 2023), both in simplified form.
