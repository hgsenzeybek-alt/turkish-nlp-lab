# How small can an adapter be that teaches a language model a new spelling?

Many Turkish messages are typed without the letters ç, ğ, ı, ö, ş and ü: *aksam* instead of *akşam*
("evening"). A model that has only seen the normal spelling handles this badly. It could be fine-tuned,
but then every new kind of text needs its own copy of the whole model. LoRA (low-rank adaptation) leaves
the model as it is and trains a small add-on instead. This mini project builds LoRA from scratch and asks
how small the add-on can be.

An adapter with 8% as many weights as the model comes within 0.02 bits per character of full fine-tuning.
Even one with 1% as many weights is far better than no training. But with only 4,000 characters of new
text, a simpler method wins: retraining just the two tables that hold the letters.

## What it does

1. **Loads a small transformer** (616,448 weights, one character per token), the one trained on normal
   Turkish in [project 05](../05-speculative-decoding).
2. **Adapts it** to text in ASCII spelling, with 4,000 to 150,000 characters that the model has not seen
   before, in three ways:
   - *full*: all weights may change,
   - *tables*: only the input and output tables with one row per letter,
   - *LoRA*: a low-rank change in each of the 12 matrices of the transformer layers.
3. **Scores** the predictions on 175,000 held-out characters in bits per character (lower is better).

Without training, the model needs 2.154 bits on normal spelling and 3.217 on the same text in ASCII. The
baseline is a rule without any training: whatever probability the model gives to *ş* is moved to *s*, and
so on. It reaches 2.751.

| Method | Trained weights | 4,000 characters | 16,000 | 150,000 |
|---|--:|--:|--:|--:|
| Rule | 0 | 2.751 | 2.751 | 2.751 |
| LoRA, rank 1 | 6,144 (1.0%) | 2.714 | 2.542 | 2.399 |
| LoRA, rank 2 | 12,288 (2.0%) | | | 2.349 |
| LoRA, rank 4 | 24,576 (4.0%) | | | 2.331 |
| LoRA, rank 8 | 49,152 (8.0%) | 2.695 | 2.497 | 2.310 |
| Tables | 10,240 (1.7%) | **2.648** | **2.480** | 2.374 |
| Full | 616,448 (100%) | 2.693 | 2.497 | **2.290** |

With 150,000 characters, rank 8 is 0.019 bits behind full fine-tuning (95% interval 0.017 to 0.022). With
4,000 and 16,000 there is no clear difference between the two. The tables beat full fine-tuning by 0.045
(0.040 to 0.050) and 0.017 (0.012 to 0.021) there. A second random seed changed the results for 150,000
characters by at most 0.002 bits.

## How LoRA works

A matrix with 128 rows and 512 columns has 65,536 numbers. LoRA does not touch them. It adds the product
of a 128 x r and an r x 512 matrix, and only these two are trained. With rank r = 1 that is 640 numbers.
The second matrix starts at zero, so the adapted model starts out as exactly the old one.

The adapter can change a matrix only in r directions. That seems to be enough here because the new
spelling is not a new language. Words, suffixes and word order stay the same, and most of what the model
knows can be used again.

## Why the rule is not enough

| Characters | Share | Normal spelling | As it is | Rule | LoRA 1 | LoRA 8 | Full |
|---|--:|--:|--:|--:|--:|--:|--:|
| Were ç, ğ, ı, ö, ş or ü | 10.0% | 2.28 | 6.85 | 2.53 | 2.45 | 2.19 | 2.17 |
| Always were c, g, i, o, s or u | 16.3% | 2.45 | 2.87 | 2.66 | 2.39 | 2.42 | 2.39 |
| Everything else | 73.7% | 2.07 | 2.80 | 2.80 | 2.39 | 2.30 | 2.28 |

The rule repairs what the model writes, but not what it reads. The last row has no changed letters, and
still costs 0.73 bits more than in normal spelling, because the letters before it look wrong to the model.
The rule cannot help there. Training can.

This also shows when the model continues a prompt, always with the most probable character (`/` is a
line break):

```
yarin sabah is     ("tomorrow morning ...", normal spelling: yarın sabah iş)
  base model  yarin sabah is|teyen bir kadın bir kadın bir kadın bir
  LoRA 8      yarin sabah is|te bir sey degildi./bu kadar sari sarila
```

The base model falls back into the normal spelling at once. The adapted one stays with *sey* and *degildi*
(*şey*, *değildi*). Neither text makes much sense, which is what a model of this size can do.

## What happens to the old spelling?

All methods forget. After training on 150,000 characters, this is the score on *normal* spelling, where
the base model has 2.154:

| Full | Tables | LoRA 1 | LoRA 2 | LoRA 4 | LoRA 8 |
|--:|--:|--:|--:|--:|--:|
| 2.875 | 4.090 | 3.010 | 3.033 | 2.988 | 3.001 |

So LoRA does not protect the old knowledge while it is switched on. The difference is that it can be
switched off: the base weights were never changed, and without the adapter the score is 2.154 again. One
model and several small adapters can thus replace several models.

## Limitations

- This is a toy model with characters as tokens. How large a rank a real LLM needs for a real task cannot
  be read off these numbers. No real LLM was run.
- The new spelling was made by replacing letters. Real messages without Turkish letters also contain
  abbreviations, typos and other topics.
- With 150,000 characters, all methods were still improving at the last of the 300 steps. Longer training
  could change the distances between them.
- Learning rates and the moment to stop were chosen on 25,000 further characters. For the smallest
  training size that is more text than the training itself.
- Only the number of trained weights is small here. This code computes the gradients of the full matrices
  first, so it saves no time and little memory in training. Real implementations avoid that.
- LoRA was not combined with the tables, which could be the better choice for little text.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (about five minutes on
four cores). The weights of the base model are included as `weights.npz`.

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

`python experiment.py --tune` compares the learning rates with lower and higher ones. The numbers above
use the treebank versions of December 2026 (commits `09521f4` and `16a29ae`).

## Data

The texts come from the development and test splits of
[UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et al., 2022;
Marşan et al., 2022) and [UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet)
(Kuzgun et al.), without sentences that also occur in the training splits, on which the base model was
trained. Both treebanks are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and
`weights.npz` is shared under the same licence. LoRA was introduced by Hu et al. (2021).
