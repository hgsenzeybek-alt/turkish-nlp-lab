# Which sampling method writes the best Turkish?

At every step a language model gives a probability to each possible next token, and a sampler decides
which one is written. Every local LLM program offers the same knobs for this: temperature, top-k,
top-p and min-p. All of them trade variety for safety. This mini project builds the four from scratch
and asks which one gives up the least variety for the same number of correct words.

Top-k is clearly the worst. The other three are nearly the same, so plain temperature does about as
well as the more elaborate top-p and min-p.

## What it does

1. **Loads a small transformer** (616,448 weights, one character per token), the one trained in
   [project 05](../05-speculative-decoding). It spells every word itself, so it can also misspell.
2. **Generates** 96 characters for each of 500 prompts from held-out text, with 28 settings and three
   random seeds each.
3. **Measures two things**: the share of written words that are in a list of 77,776 real Turkish word
   forms, and the number of distinct words among 5,000 written ones.

A sampler can always score better on one of the two by giving up the other. So the fair comparison is
variety at an equal share of real words, read off between neighbouring settings. The table shows
distinct words, as the mean of three seeds with the lowest and highest seed in brackets:

| Real words | Temperature | Top-k | Top-p | Min-p |
|-----------:|------------:|------:|------:|------:|
| 80% | 3,046 (3,026-3,075) | 2,872 (2,852-2,882) | 3,110 (3,085-3,132) | 3,117 (3,080-3,152) |
| 85% | 2,736 (2,715-2,763) | 2,392 (2,376-2,402) | 2,782 (2,761-2,810) | 2,821 (2,744-2,860) |
| 90% | 2,298 (2,294-2,304) | 1,802 (1,766-1,829) | 2,302 (2,284-2,336) | 2,325 (2,303-2,354) |
| 94% | 1,741 (1,728-1,757) | 1,204 (1,168-1,246) | 1,721 (1,643-1,768) | 1,748 (1,705-1,773) |

![Share of real words against distinct words for the four samplers](results.png)

Up and to the right is better. The star is real text, with 85.7% of its words in the list and 3,245
distinct ones. No sampler gets there: choosing well among the model's guesses does not replace a
better model. Top-p and min-p are slightly ahead of temperature at 80% and 85%, but at 90% and above
the seeds overlap.

## Why top-k loses

Turkish is hard to guess at the start of a word and easy inside it. On held-out text the model gives
its best guess 17% on average for the first letter of a word, and 59% after a letter. Top-k keeps the
same number of characters in both cases. These are the characters each method allows, at settings that
are close to each other in real words (about 90%):

| Text so far | Best guess | Top-k 3 | Top-p 0.75 | Min-p 0.2 |
|-------------|-----------:|---------|------------|-----------|
| *bu akşam bizim evde* + space | 15% | e b k | e b k d a y i o g s | e b k d a y i o g s |
| *bu akşam bizim evimizd* | 97% | e i a | e | e |

In the first row many words could follow, and top-k forbids most of them. In the second only
*evimizde* ("in our house") is right, and top-k still leaves room for *evimizda*, which breaks vowel
harmony. The same pattern shows up over all of the held-out text:

| | Top-k 3 | Top-p 0.75 | Min-p 0.2 |
|---|--:|--:|--:|
| Characters kept, start of a word | 3.0 | 10.6 | 11.8 |
| Characters kept, after a letter | 3.0 | 2.7 | 2.8 |
| True character ruled out, start of a word | 64.1% | 22.2% | 19.3% |
| True character ruled out, after a letter | 17.3% | 16.9% | 15.2% |

Top-p and min-p adapt to how sure the model is. Temperature rules nothing out, but it adapts as well:
it hardly changes a distribution that is flat and pushes one with a clear winner further towards it.

## Limitations

- This is a toy model with 40 characters as tokens. No real LLM was run. With tens of thousands of
  subword tokens the unlikely tail is much longer, so cutting it off may matter more than it does here.
  The settings themselves (such as top-k 3) do not carry over either.
- A word in the list is not always the right word in its place. Grammar and meaning are not measured,
  and the generated text is mostly meaningless.
- The list is incomplete: 14.3% of the words in real text are missing from it, among them names and
  rare forms. Rare correct words therefore count as errors, for all four methods alike.
- Each method was tested alone. In practice they are often combined, for example min-p with a
  temperature.
- Three seeds show the rough size of the noise, not more.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (about 90 seconds on
four cores). The model weights are included as `weights.npz`.

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet Turkish-Penn; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

The numbers above use the treebank versions of December 2026 (commits `09521f4`, `16a29ae` and
`56d796d`).

## Data

Prompts come from the test splits of
[UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et al., 2022;
Marşan et al., 2022) and [UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet)
(Kuzgun et al.). The model was trained on their training splits. The word list is built from their
training and development splits and from
[UD_Turkish-Penn](https://github.com/UniversalDependencies/UD_Turkish-Penn). Test sentences that also
occur in one of these are left out. All three treebanks are
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and `weights.npz` is shared under the
same licence. Top-p follows Holtzman et al. (2020), min-p follows Nguyen et al. (2024).
