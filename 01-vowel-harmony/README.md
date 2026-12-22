# Can a letter-counting model discover vowel harmony?

In Turkish, the vowels of a word usually agree: *ev-ler* but *okul-lar*. This mini project checks
whether that rule can be recovered from a plain word list, without telling the code that front and
back vowels exist.

![Vowel transitions and harmony by n-gram order](results.png)

## What it does

1. **Finds the vowel classes.** It counts which vowel follows which, ignoring consonants, and takes
   the second eigenvector of the resulting 8×8 transition matrix. Its signs split the vowels into
   `a ı o u` and `e i ö ü`, exactly the back and front vowels.
2. **Generates fake Turkish.** It trains character n-gram models of order 1 to 6, samples 5,000 words
   from each, and measures how often neighbouring vowels agree in backness.

| Order | Harmonic pairs | Not in the word list | Examples |
|------:|---------------:|---------------------:|----------|
| 1 | 50.9% | 93% | ttnnmllrai, khetın |
| 2 | 50.7% | 91% | günre, hikazdırir |
| 3 | 76.7% | 86% | dokula, konatoptık |
| 4 | 91.2% | 83% | yapanyasa, olmakyaj |
| 5 | 92.1% | 66% | ortaokulsu, yanıtlığı |
| 6 | 93.5% | 43% | sarılmış, ücretle |

Real words score 91.4%. The same words with their vowels shuffled score 50.7%.

## Why the jump happens at 3 and 4

A bigram only sees the previous letter, which is usually a consonant, so it learns nothing about
harmony. In this word list 62% of neighbouring vowels are one consonant apart and 36% are two apart.
A trigram can bridge the first gap and a 4-gram can bridge both.

## Limitations

- Only backness harmony is measured, not rounding harmony (*göz-ü* vs. *ev-i*).
- Real words stay below 100% because of loanwords (*kitap*), compounds (*bugün*) and suffixes that
  never change (*-ken*, *-ki*).
- From order 5 on, the models increasingly repeat the word list. Those copies are left out of the
  harmony score, but some "new" words are simply real words the list does not contain.

## Run it

```bash
pip install -r ../requirements.txt
python experiment.py
python -m pytest
```

## Data

`data/boun_words.txt` holds 25,394 unique lowercase word forms taken from the training split of
[UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et al., 2022;
Marşan et al., 2022), without proper nouns, numbers and punctuation. Like the treebank, the list is
licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). `build_wordlist.py`
rebuilds it.
