# Does a small language model learn more from a larger one than from the text itself?

Many small models that run on a laptop were not trained on text alone. A larger model, the teacher, helped
to train them. This is called distillation. The usual lesson says only which character came next in the
text. The teacher's lesson says how likely each character was. This mini project trains the same small
model with both lessons on Turkish.

The teacher's lesson is better every time, and most of all when there is little text: with 30,000
characters it saves 0.40 bits per character, with 1.5 million only 0.06. With all the text, training three
times as long on the plain text gives almost the same score as the teacher's lesson. So a good part of the
gain there is saved training time.

## What it does

1. **Loads a teacher**, the transformer with 616,448 weights and one character per token from
   [project 05](../05-speculative-decoding).
2. **Trains students** with 37,632 weights (6.1% of the teacher, one layer instead of three). Each student
   reads some text and aims either at the character that really came next (*text*) or at the teacher's
   probabilities (*teacher*). All else is equal.
3. **Scores** the predictions on 175,104 held-out characters in bits per character (lower is better).

The teacher itself needs 2.154 bits, and plain letter frequencies 4.538. Means of two random seeds, which
differ by at most 0.012:

| What the student reads | Aims at the text | Aims at the teacher | Saved (95% interval) |
|---|--:|--:|--:|
| 30,000 characters | 3.045 | 2.641 | 0.404 (0.396 to 0.411) |
| 150,000 characters | 2.608 | 2.480 | 0.128 (0.124 to 0.132) |
| All 1.5 million characters | 2.518 | 2.463 | 0.055 (0.052 to 0.058) |
| All, trained three times as long | 2.459 | 2.427 | 0.031 (0.029 to 0.034) |
| 1.5 million characters written by the teacher | 2.535 | 2.471 | 0.064 (0.061 to 0.067) |

- With the teacher, 150,000 characters are worth more than ten times as much plain text (2.480 against
  2.518). This does not mean that less text is needed overall, because the teacher has read all of it.
- No real text is needed for the student. Text written by the teacher is almost as good as real text, by
  0.016 bits with one lesson and 0.008 with the other.
- The student stays far behind the teacher in every row. Distillation does not make up for its size.

## Why it comes out that way

After *bu akşam bizim ev* ("this evening our house/home ...") the text gives one answer, but many are
possible. The teacher names them all at once:

```
'bu akşam bizim ev':     'i' 45%, 'e' 19%, 'l' 15%, 'd' 7%, ' ' 5%, 'r' 4%, 'v' 3%, ',' 1%
```

From plain text, the student would have to meet many similar places to find out these shares. With 30,000
characters it cannot, and it starts to learn the text by heart: its score on development text was best
after 500 of 4,000 steps. With the teacher's lesson it still improved at the end.

With all the text, the student does meet enough places. The teacher's lesson then mainly removes the
chance in which character happened to come next, so fewer steps are needed.

The gain is not the same everywhere. This is the student with all the text, by place in the word:

| Letter in the word | Share | Aims at the text | Aims at the teacher | Saved | Teacher |
|---|--:|--:|--:|--:|--:|
| 1 | 16.1% | 4.19 | 4.19 | 0.01 | 4.11 |
| 2-4 | 43.9% | 2.50 | 2.46 | 0.05 | 2.25 |
| 5-7 | 26.9% | 2.28 | 2.17 | 0.11 | 1.52 |
| 8 and later | 13.1% | 1.86 | 1.81 | 0.05 | 1.45 |

At the start of a word the teacher hardly knows more than the student, so there is little to pass on. The
largest gain is where the teacher is furthest ahead, in letters 5 to 7.

## A comparison that is easy to get wrong

The learning rate changes the result. These are bits on development text, with all the text and one seed:

| Learning rate | 0.003 | 0.01 | 0.03 |
|---|--:|--:|--:|
| Aims at the text | 2.561 | 2.504 | 2.543 |
| Aims at the teacher | 2.485 | 2.444 | 2.448 |

A high rate hurts the plain text more, because its lesson is noisier. At 0.03 the teacher's advantage would
have been 0.095 bits instead of 0.060. The rate used everywhere above is 0.01, the best one for both.

## Limitations

- This is a toy model with characters as tokens. No real LLM was run, and the sizes of the gains do not
  carry over.
- The teacher was trained on the same 1.5 million characters. With 30,000 and 150,000 characters, its
  lesson therefore contains knowledge from text that the student never sees.
- Most students were still improving at the last step, also the longer ones. With even more training the
  remaining difference could shrink further.
- Only one student size and two seeds were tried. The intervals cover the choice of test text, not the
  randomness of training.
- The learning rates were compared only with all the text, not for each row of the table.
- Distillation often softens the teacher's probabilities with a temperature or mixes both lessons. Neither
  was tried here.
- The teacher's lesson costs extra: the teacher has to read or write all the text once.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (under a minute). The
weights of the teacher (`weights.npz`) and of all students (`students.npz`) are included.

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

`python train.py` trains the students again, which takes about half an hour on four cores, and
`python train.py --tune` compares the learning rates. The numbers above use the treebank versions of
December 2026 (commits `09521f4` and `16a29ae`).

## Data

The texts come from [UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et
al., 2022; Marşan et al., 2022) and
[UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet) (Kuzgun et al.), both
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Students learn from the training splits
and are scored on the test splits, without sentences that also occur in the training or development splits.
`weights.npz` and `students.npz` are shared under the same licence. Distillation in this form goes back to
Hinton et al. (2015), and training on text written by the teacher to Kim and Rush (2016).
