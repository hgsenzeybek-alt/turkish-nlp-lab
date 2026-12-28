# Does forcing a language model to write valid JSON make its answers right?

Programs that use a local LLM often need its answer as JSON. Small models get the format wrong now and
then, so many runtimes offer grammar-constrained decoding: at every step, all tokens that would break
the format are forbidden. This mini project builds that from scratch and asks what it does to the
content, using a small model that analyses Turkish words.

It repairs the form and almost never the content. Every answer becomes valid, but of the 778 broken
answers in this experiment only 10 become right. And if the grammar asks for a form the model did not
learn, even for a space after each colon and comma, all answers are still valid and none is right.

## What it does

1. **Trains a small transformer** in NumPy (113,024 weights, one character per token) to turn a Turkish
   noun or verb into JSON. Its weights are saved at five moments of the training, so that there are
   models that know the format badly and models that know it well.
2. **Builds a grammar engine.** A grammar is the set of texts that may still follow. Reading a character
   turns it into the grammar of the rest, and its possible first characters are the allowed ones.
3. **Analyses** 2,712 word forms that do not occur in the training data, always taking the best allowed
   character.

A right answer for *hantallaşmış* ("he/she/it has become clumsy", stem *hantallaş*, not negated, third
person):

```
{"tür":"fiil","kök":"hantallaş","olumsuz":false,"kişi":"o"}
```

There are two grammars: *any JSON* allows every JSON text, and *schema* allows only the fields and values
of this task. The baseline without a grammar is to try again: up to nine more answers are sampled until
one fits the schema. The first three columns after the training steps show how many answers fit the
schema, the other three how many are the right analysis:

| Training steps | Fits: free | Fits: any JSON | Fits: retry | Right: free | Right: retry | Right: schema |
|---:|--:|--:|--:|--:|--:|--:|
| 100 | 95.2% | 95.2% | 95.6% | 0.0% | 0.0% | 0.0% |
| 150 | 78.8% | 79.6% | 93.1% | 3.5% | 3.5% | 3.5% |
| 250 | 98.5% | 98.5% | 100.0% | 18.0% | 18.1% | 18.0% |
| 500 | 98.8% | 98.9% | 100.0% | 37.4% | 37.4% | 37.7% |
| 4,000 | 100.0% | 100.0% | 100.0% | 76.8% | 76.8% | 76.8% |

With the schema grammar, 100% fit in every row. The any-JSON grammar makes every answer valid JSON, but
that hardly helps, because most broken answers are valid JSON with a value that does not exist.

## Why it comes out that way

**An answer that was fine does not change.** If every character the model prefers is allowed, the grammar
never steps in. So it can only change the broken answers, and those come from words the model has not
understood. After 150 steps:

```
ablasıyla    free    {"tür":"isim","kök":"abla","çoğul":true,"sahip":null,"hal":"ayal"}
             schema  {"tür":"isim","kök":"abla","çoğul":true,"sahip":null,"hal":"ayrılma"}
```

*Ablasıyla* means "with his/her sister", so three values are wrong. The case should be *araç*
(instrumental). The model had started
with *ay*, and the only case that begins like this is *ayrılma* (ablative). The error is still there, but
it no longer looks like one.

**The model learns the format long before the task.** After 250 steps 98.5% of the answers fit the schema,
and 18.0% are right.

## When the grammar asks for a different form

The next two schemas have the same content as before. One wants a space after each colon and comma, the
other wants the fields after *tür* in reverse order. The fully trained model has never seen either:

| Schema | Valid | Right | Stem right | Case right |
|---|--:|--:|--:|--:|
| As in training | 100.0% | 76.8% | 85.7% | 93.3% |
| With spaces | 100.0% | 0.0% | 0.0% | 38.0% |
| Other order | 100.0% | 0.0% | 0.0% | 14.3% |

```
uzantısı ("its extension")
  as in training  {"tür":"isim","kök":"uzantı","çoğul":false,"sahip":"o","hal":"yalın"}
  other order     {"tür":"isim","hal":"ayrılma","sahip":"sen","çoğul":false,"kök":"yalın"}
  with spaces     {"tür": "isim", "kök": "stı", "çoğul": false, "sahip": null, "hal": "yalın"}
```

In the other order, the model writes the case *yalın* where the stem belongs: it goes by the place in the
answer and not by the name of the field. With spaces, everything moves to the right, and the copied stem
starts too late in the word. A likely reason is that the model learned which position to copy from. The
grammar hides all of this, because a wrong stem is a valid string.

## What the grammar saves

Often the grammar leaves only one character, for example after `"ol` in a verb. Then the model does not
have to be asked. Over 272 words, the fully trained model needs 11.9 passes per answer instead of 67.9,
and all answers stay the same. The skipped characters still have to be read, but together with the next
pass.

## Limitations

- This is a toy model that knows a single task in a single format. A real LLM has seen JSON in many forms,
  so another order or a space should hurt it far less than the total collapse here. No real LLM was run.
- The badly trained models stand in for models that are unsure about a format. Real models also fail in
  other ways, for example by adding an explanation around the JSON.
- With subword tokens the masking is harder, because one token can cover several grammar symbols, and
  skipping saves less, because a forced piece of text is only a few tokens.
- Passes are not time, and no time was measured.
- Only the greedy case is measured with a grammar. When sampling, forbidding characters step by step also
  shifts the probabilities between valid answers, which was not studied here.
- Words are analysed without their sentence. An answer counts as right if the treebanks' test splits give
  it for this word at least once, and they contain some doubtful stems. For the single fields, the most
  frequent analysis counts, and only words whose *tür* is right are included.
- The model was trained once, with one random seed.

## Run it

The treebanks are not included here. Clone them into `data/`, then run the script (about a minute on four
cores). The trained weights are included as `weights.npz`.

```bash
pip install -r ../requirements.txt
for name in Turkish-BOUN Turkish-Kenet; do
  git clone --depth 1 https://github.com/UniversalDependencies/UD_$name data/UD_$name
done
python experiment.py
python -m pytest
```

`python train.py` trains the weights again, which takes about eight minutes. The numbers above use the
treebank versions of December 2026 (commits `09521f4` and `16a29ae`).

## Data

Words, stems and grammatical features come from
[UD_Turkish-BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN) (Türk et al., 2022; Marşan et
al., 2022) and [UD_Turkish-Kenet](https://github.com/UniversalDependencies/UD_Turkish-Kenet) (Kuzgun et
al.), both [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The features were translated
into Turkish JSON fields. `weights.npz` was trained on the training splits and is shared under the same
licence. The grammar engine uses the derivatives of Brzozowski (1964).
