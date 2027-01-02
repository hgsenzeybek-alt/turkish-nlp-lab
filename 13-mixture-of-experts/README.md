# Can a language model be large on disk but small at work?

To write one token, a local LLM normally has to read all of its weights from memory, and this often limits
its speed. A mixture of experts avoids that. Parts of the network exist several times, and each token uses
only one copy, its expert. This mini project builds such a model from scratch for Turkish and compares it
with ordinary (dense) models.

It works. With eight experts and a learned router, the model reads 52,864 weights per character and predicts
as well as a dense model that reads 100,992. But a fixed table that always sends the same letter to the same
expert does better than the learned router, and comes within 0.01 bits of a dense model that reads 166,528.

## What it does

1. **Trains six transformers** in NumPy with two layers and one character per token. They differ only in the
   feed-forward layers, which have 64 to 512 neurons in the dense models. The expert models have eight experts
   with 64 neurons each, in both layers.
2. **Chooses the expert** of a character in one of two ways:
   - *Router*: a small matrix gives each expert a score, and the best one is used. It is trained with the
     rest. A penalty makes sure that all experts get work.
   - *Table*: every character always goes to the same expert. The table is made by counting, so that all
     experts get about the same amount of text. Nothing is learned here.
3. **Scores** the predictions on 175,104 held-out characters in bits per character (lower is better).

| Model | Weights stored | Weights read per character | Bits per character |
|---|--:|--:|--:|
| Dense, 64 neurons | 62,464 | 51,840 | 2.429 |
| Dense, 128 | 78,848 | 68,224 | 2.396 |
| Dense, 256 | 111,616 | 100,992 | 2.327 |
| Dense, 512 | 177,152 | 166,528 | **2.274** |
| 8 experts of 64, router | 178,176 | 52,864 | 2.326 |
| 8 experts of 64, table | 177,152 | 51,840 | 2.284 |

The scores are means of two random seeds, which differ by at most 0.009. Letter frequencies alone need 4.538
bits. Dense models read a little less than they store because only one row of the letter table and one of the
position table are needed at a time.

- Experts beat the dense model that reads about as much (64 neurons) by 0.103 bits with the router (95%
  interval 0.100 to 0.106).
- They do not beat the dense model that stores as much (512 neurons). The router is 0.052 behind (0.050 to
  0.055), the table 0.010 (0.007 to 0.013).
- So experts save reading, not memory. At the same file size, the dense model is still the best one.

## What the experts do

Nobody tells the router what the experts are for. In the second layer, some of them still ended up with
groups that a linguist would recognise. These are the most frequent characters of three experts (`_` is a
space):

| Expert | Gets most |
|--:|---|
| 5 | a 44%, e 34%, _ 10% |
| 3 | i 26%, ı 26%, u 9% |
| 4 | _ 47%, e 18%, i 14% |

*a* and *e* alternate in suffixes like *-lar/-ler* because of vowel harmony, and so do *i*, *ı*, *u* and *ü*
in others. Most experts have no such simple description, though. This is the second layer on one sentence:

```
akşam_eve_geldiğimizde_çocuklar_uyuyordu.
12252707156466363636655046737527071453333
```

The same letter can go to different experts. The character itself explains 36% of the router's choice in this
layer, and together with the character before it 71% (measured as shared information). In the first layer it is
41% and 69%.

The experts are not interchangeable. If every character goes to a random wrong expert in the first layer, the
model with the router needs 4.605 bits instead of 2.326, which is worse than letter frequencies.

## Why the table wins

The router looks at the context, so it could do everything the table does and more. Still, the table was ahead
at all three learning rates that were tried. This experiment does not show why. Two differences are plausible:

- The table is fixed from the first step, so each expert can specialise at once. The router keeps changing
  while the experts learn, and its choice has no exact gradient.
- The router's probability also scales the output of the expert. This is needed to train it, but it is an
  extra burden that the table does not have.

Larger models may behave differently. Here there are only 40 characters, and which one was just read already
says a lot about what comes next.

## Can the unused experts stay on the disk?

If a text needed the same few experts for a long time, only those would have to be in memory. That is not the
case here. Within 16 characters, the router uses 6.8 of the 8 experts on average in each layer. The next
character needs the expert that was just used in 20.8% of the cases in the first layer and 15.6% in the second.
By chance it would be 13.0% and 12.5%.

## Limitations

- This is a toy model with characters as tokens. No real LLM was run, and the sizes of the gains do not carry
  over.
- Weights read are counted, not timed. In NumPy on a CPU, sorting the characters by expert costs extra time.
- All models got the same 4,000 training steps and were still improving at the end. Longer training could
  change the distances between them.
- Only one number of experts was tried, and only one expert per character. Real models often use two or more.
- The strength of the balance penalty was not tuned.
- What the experts do, and the scores with wrong experts, come from one seed.
- The intervals cover the choice of test text, not the randomness of training.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (under a minute).

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

`python train.py` trains all models again, which takes a bit less than an hour on four cores. Each model is
trained with three learning rates and keeps the one that is best on development text. `models.npz` has the
weights of the first seed, `scores.npz` the test scores of both. The numbers above use the treebank versions
of November 2026 (commits `09521f4` and `16a29ae`).

## Data

The texts come from [UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et
al., 2022; Marşan et al., 2022) and
[UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet) (Kuzgun et al.), both
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Training uses the training splits, and the
scores come from the test splits, without sentences that also occur in the training or development splits.
`models.npz` is shared under the same licence. Router and balance penalty follow the Switch Transformer
(Fedus et al., 2022), and a fixed table instead of a router was proposed by Roller et al. (2021).
