# How many more tokens does Turkish need than English?

A local LLM has a fixed context window, and its speed is counted in tokens per second. If the
tokenizer cuts Turkish into more pieces than English, the same model remembers less Turkish and
writes it more slowly. This mini project builds a byte-level BPE tokenizer from scratch and measures
how large that gap is, and whether the language or the tokenizer's training text causes it.

## What it does

1. **Trains eight tokenizers.** All have 8,000 tokens and are trained on 1 MB of text. Only the share
   of Turkish in that text changes, the rest is English.
2. **Counts tokens on the same content.** The test set is 1,000 sentences that exist in both
   languages (Parallel Universal Dependencies), so both sides say the same thing.
3. **Compares with a fair baseline**, in which each language gets a tokenizer of its own.

| Turkish in training | Turkish tokens | English tokens | Ratio | Sentences in 4,096 tokens (TR / EN) |
|--------------------:|---------------:|---------------:|------:|------------------------------------:|
| 0% | 71,332 | 29,451 | 2.42 | 57 / 139 |
| 1% | 52,598 | 29,522 | 1.78 | 78 / 139 |
| 5% | 43,975 | 29,728 | 1.48 | 93 / 138 |
| 10% | 40,318 | 30,016 | 1.34 | 102 / 136 |
| 25% | 35,711 | 30,916 | 1.16 | 115 / 132 |
| 50% | 32,911 | 32,593 | 1.01 | 124 / 126 |
| 75% | 31,397 | 35,357 | 0.89 | 130 / 116 |
| 100% | 30,991 | 57,673 | 0.54 | 132 / 71 |

The 95% bootstrap intervals reach at most 0.03 to either side of each ratio.

With its own tokenizer, Turkish needs 30,991 tokens and English 29,451, a ratio of 1.05. So the
language itself accounts for about 5%, and the rest of the gap comes from the training text. The
first bit of Turkish helps most: a 10% share saves 43% of the Turkish tokens and costs English 2%.

## Why it comes out that way

Turkish packs more into a word, but not more into a text. The Turkish side has 22% fewer words
(14,356 vs. 18,430) and almost the same number of characters (110,278 vs. 110,136). BPE merges
whatever is frequent, and Turkish suffixes are very frequent, once the tokenizer gets to see them:

| Turkish in training | *evlerimizden* ("from our houses") | *çalışıyorlar* ("they are working") |
|--------------------:|------------------------------------|-------------------------------------|
| 0% | `ev ler im iz d en` | 14 tokens, mostly single bytes and letters |
| 10% | `ev ler imiz den` | `çalış ıyorlar` |
| 100% | `ev lerimiz den` | `çalış ıyorlar` |

The letters ç, ğ, ı, ö, ş and ü take two bytes each in UTF-8, and a tokenizer that never saw Turkish
often has no merge for them. Written without these letters (*calisiyorlar*), the test text needs
52,698 instead of 71,332 tokens at 0% Turkish. That is a little under half of the excess over the
Turkish-only tokenizer. Once the tokenizer knows some Turkish the trick backfires: at 10% the
simplified spelling needs more tokens (43,327) than the correct one (40,318).

## Limitations

- These are small tokenizers. Those of real LLMs have far larger vocabularies and training texts, so
  the direction should carry over, but not the exact numbers. No real LLM tokenizer was measured.
- The training texts differ in genre: English is web text, Turkish is newspapers, essays and
  dictionary examples. The test set is news and Wikipedia. This may shift the 1.05 either way.
- The test sentences were translated into Turkish, 750 of them from English originals. Translations
  can stay close to the source.
- Fewer tokens mean more room and fewer generation steps. They do not show that a model understands
  Turkish better.
- Curly quotes and long dashes are normalised first. It is mostly the English side that uses them, and
  they take three bytes each.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (under a minute).

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet Turkish-PUD English-EWT English-PUD; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

Newer treebank releases can change the numbers slightly. The table uses the versions of
December 2026 (commits `09521f4`, `16a29ae`, `48492f6`, `491be06` and `a697bab`, in the order above).

## Data

Training text comes from the training splits of
[UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et al., 2022;
Marşan et al., 2022), [UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet)
(Kuzgun et al.) and [UD_English-EWT](https://github.com/UniversalDependencies/UD_English-EWT), all
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). For EWT the licence covers the
annotations, while parts of the underlying web texts belong to their authors. The parallel test
sentences are [UD_Turkish-PUD](https://github.com/UniversalDependencies/UD_Turkish-PUD) and
[UD_English-PUD](https://github.com/UniversalDependencies/UD_English-PUD),
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
