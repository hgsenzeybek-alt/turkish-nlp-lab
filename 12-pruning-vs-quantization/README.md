# Is it better to round the weights of a language model or to remove some of them?

A language model has to become smaller to fit on a laptop. Quantization keeps all weights and rounds them
to a few bits. Pruning removes the least useful ones and can store the rest more exactly, but the file then
also has to say which weights are left. This mini project gives both methods the same file size and
compares them on a small Turkish transformer.

Rounding wins at the sizes where the model still works well. With 4.5 bits per weight instead of 16 it
needs 2.206 bits per character, and the best pruned model 2.285 (the original: 2.154). If the small models
are trained a little further, the difference nearly disappears at 2.5 and 3.5 bits.

## What it does

1. **Loads a transformer** with 616,448 weights and one character per token, the one trained in
   [project 05](../05-speculative-decoding).
2. **Shrinks** it in three ways. Every size includes all extra costs, such as a 16-bit scale for each
   block of 32 stored weights.
   - *Rounding*: every weight gets the same number of bits.
   - *Removing weights*: the smallest ones go, where weights with a strong input count as larger. The
     positions are charged at the theoretical minimum, which is generous to pruning.
   - *Removing neurons*: whole neurons of the feed-forward layers go, so no positions are needed.
3. **Scores** the predictions on 175,104 held-out characters in bits per character (lower is better).

The weights that stay after pruning are rounded too. They can get more bits if fewer of them stay. The
best trade was chosen on development text for each size.

| Bits per original weight | Rounding | Removing weights | Removing neurons |
|--:|--:|--:|--:|
| 1.5 | 4.787 | 4.205 (27% left, 2 bits each) | **4.046** (60% left, 2 bits) |
| 2.5 | 3.183 | **3.038** (43%, 3 bits) | 3.140 (71%, 3 bits) |
| 3.5 | **2.395** | 2.467 (56%, 4 bits) | 2.699 (78%, 4 bits) |
| 4.5 | **2.206** | 2.285 (65%, 5 bits) | 2.515 (82%, 5 bits) |
| 5.5 | **2.167** | 2.212 (71%, 6 bits) | 2.441 (85%, 6 bits) |

Letter frequencies alone need 4.538 bits, so the models in the first row are close to useless or worse. The
95% bootstrap intervals of all differences to rounding exclude zero.

## Why it comes out that way

**Positions are expensive.** At a size of 4.5 bits, noting which weights are left takes 21 to 22% of the
file. That space holds no weights.

**Small weights are not useless.** These eight weights feed the same neuron (times 100), at the same file
size of 4.5 bits:

```
original          -10.5  -15.0  -12.7    3.0    9.0   -9.3    5.7    7.0
rounded, 4 bits   -11.3  -15.8  -11.3    2.3   11.3  -11.3    6.8    6.8
pruned, 6 bits    -10.2  -14.5  -12.4      -    9.1   -9.1      -    7.0
```

The pruned version is closer where a weight is left, but it loses the others completely. Over the whole
model, rounding to 4 bits loses 0.75% of the weights' strength (squared error, weighted by the strength of
the input), and this pruned version 3.99%. The best pruned version at this size loses 1.84%.

**Very few bits change this.** With 1 bit, only the sign of a weight and a common size are left, and the
error is 35%. Then it pays to drop the small weights and describe the large ones better. This is why pruning
wins at 1.5 and 2.5 bits, but both methods have already ruined the model there.

In every size, the best trade was the mildest pruning: one bit more per weight, and as many weights as
then fit.

## Repairing the damage

Pruned models are usually trained further, so that the remaining weights can adapt. Here every model gets
300 more training steps, also the rounded ones:

| Bits per original weight | Rounding | Removing weights | Removing neurons |
|--:|--:|--:|--:|
| 1.5 | 4.787 -> 2.647 | 4.365 -> 2.658 | 4.046 -> **2.542** |
| 2.5 | 3.183 -> **2.313** | 3.038 -> 2.332 | 3.140 -> 2.345 |
| 3.5 | 2.395 -> 2.215 | 2.467 -> **2.205** | 2.699 -> 2.256 |

- At 1.5 bits, the best way of removing weights after repair keeps 21% with 3 bits each. Before repair it
  was 27% with 2 bits, so the starting value differs from the first table.
- Repair matters far more than the choice of method. Rounding to 2 bits goes from 3.183 to 2.313.
- Rounding and removing weights now differ by 0.01 to 0.02 bits, and the winner changes with the size.
  With one random seed per model, this is best read as a tie.
- The repair does not work by simply training more. The original model gets slightly worse on development
  text with the same extra steps (2.123 to 2.131 at the learning rate used for 2.5 and 3.5 bits).

There is also a simpler way to a small file: a small model. The one-layer student from
[project 10](../10-distillation), trained on plain text, has 37,632 weights. At 16 bits each, that is 0.98
bits per weight of the large model. It needs 2.465 bits per character, which is better than every shrunken
model with 1.5 bits, repaired or not. Its full training took more steps than a repair, 12,000 instead of 300.

## Limitations

- This is a toy model with characters as tokens. No real LLM was run, and the sizes at which the methods
  cross do not carry over.
- The sizes are calculated, no compressed file format was written. Real formats need a little more space
  for the positions.
- Size is not speed. Removed neurons save computation directly, scattered zeros only with special code.
- Only simple methods were compared. Better ones choose the rounding of each weight with regard to the
  others, or repair a matrix right after pruning it.
- The repair used one seed. Its learning rate was compared for rounding and for removing weights at 1.5 and
  2.5 bits only. The rate for 3.5 bits and for removing neurons was taken over from there. At 1.5 bits, the
  best rate was the highest one tried.
- The intervals cover the choice of test text, not the randomness of training.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the scripts. On four cores, the
first takes about one and a half minutes and the repair about six.

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python repair.py
python -m pytest
```

`python repair.py --tune` compares the learning rates. The numbers above use the treebank versions of
December 2026 (commits `09521f4` and `16a29ae`).

## Data

The texts come from [UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et
al., 2022; Marşan et al., 2022) and
[UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet) (Kuzgun et al.), both
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Training uses the training splits, and the
scores come from the test splits, without sentences that also occur in the training or development splits.
`weights.npz` and `small.npz` are shared under the same licence. Weighting a weight by the strength of its
input follows Wanda (Sun et al., 2023).
