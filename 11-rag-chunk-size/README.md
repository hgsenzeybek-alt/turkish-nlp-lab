# How large should the pieces be when a program looks up Turkish text for a local LLM?

A local LLM can answer questions about your own documents if a search step first finds the right
passages and puts them into the prompt. This is called RAG (retrieval-augmented generation). The
documents are cut into chunks, and the best chunks are read until the context is full. This mini project
builds the search step from scratch and asks how large the chunks should be, when the model may read only
a fixed number of characters.

With room for 1,000 characters, two chunks of 500 work best: they contain the answer to 89.8% of the
Turkish questions. Eight chunks of 125 reach only 71.8%, although they cost the same. Letting the chunks
overlap raises 89.8% to 92.7%.

## What it does

1. **Cuts** 48 Turkish Wikipedia articles (189,471 characters) into chunks that end between two words.
2. **Ranks** the chunks for each question with BM25, a keyword search that gives rare words more weight.
   Only the first five letters of each word are compared.
3. **Reads** the best chunks until the budget is used up, and checks whether the complete answer is in
   what was read. No language model is involved, so this measures the search step only.

The articles are split in half. All choices are made on 612 questions about one half, and all numbers
below come from 578 questions about the other half. The search always runs over all 48 articles.

| Chunk size | Budget 500 | 1,000 | 2,000 | 4,000 |
|-----------:|-----------:|------:|------:|------:|
| 60 | 44.5% | 52.6% | 58.3% | 63.1% |
| 125 | 66.3% | 71.8% | 77.7% | 81.8% |
| 250 | 76.6% | 84.1% | 88.9% | 92.2% |
| 500 | **78.9%** | **89.8%** | **95.7%** | 97.2% |
| 1,000 | | 86.5% | 94.5% | **98.1%** |
| 2,000 | | | 92.4% | 97.6% |

With a budget of 1,000, chunks of 500 find 3.3 to 8.0 points more answers than chunks of 250, and 0.7 to 6.0
more than chunks of 1,000 (95% bootstrap intervals over articles).

## Why small chunks fail

The search nearly always finds the right article. With a budget of 1,000, no chunk size misses it for more
than 2.1% of the questions. The hard part is the right place in the article:

| Chunk size | 60 | 125 | 250 | 500 | 1,000 |
|---|--:|--:|--:|--:|--:|
| Question words that are in the chunk of the answer | 21% | 37% | 48% | 57% | 62% |
| Answers cut in two by a chunk border | 21.6% | 14.2% | 5.4% | 3.1% | 1.7% |

A small chunk often holds the answer but not the words of the question, so a keyword search cannot see it.
An example is *Kim ilk modern jeolog olarak görülmektedir?* ("Who is seen as the first modern
geologist?"). With 125 characters, a border falls right after the name:

```
rank 879   ... alüvyon birikimi ile oluştuğu sonucuna vardı. James Hutton
rank 1     genellikle ilk modern jeolog olarak görülür. 1785'te Edinburgh Kraliyet Cemiyeti'ne ...
```

The best chunk says "is generally seen as the first modern geologist", but not who. With 500 characters,
both parts are in the same chunk, and it has rank 1.

Large chunks have the opposite problem. They are easier to find, but only one or two fit into the budget,
so there is no second try if the first one is wrong. This is why larger chunks catch up when the budget
grows.

## Can it be repaired?

Three common ideas, all with a budget of 1,000. The settings of each one were chosen on the first half of
the articles. The interval is for the difference to plain chunks.

| Method | Chosen chunk size | Answers read | 95% interval |
|---|--:|--:|--:|
| Plain chunks | 500 | 89.8% | |
| Search small chunks, read a wider passage around them | 500, read 1,000 | 90.5% | -1.5 to +2.8 |
| Add the score of the whole article | 500 | 91.7% | +0.7 to +3.0 |
| Overlapping chunks, each starts in the middle of the last | 500 | 92.7% | +1.2 to +4.7 |
| Wider passage and article score | 125, read 500 | 92.9% | +1.0 to +5.4 |
| Overlap and article score | 500 | **93.4%** | +1.8 to +5.5 |

Overlap is the simplest of them and brings most of the gain. Its price is an index with about twice as
many chunks. The differences between the last three rows are too small to rank them.

## Is Turkish harder to search?

The same questions and articles exist in English and German. The texts are about equally long in Turkish and
English, so the budget is comparable. With chunks of 500 and a budget of 1,000:

| Language | Whole words | First five letters | Gain, 95% interval |
|---|--:|--:|--:|
| Turkish | 84.1% | 89.8% | +3.5 to +8.0 |
| German | 81.0% | 86.2% | +2.8 to +8.0 |
| English | 89.4% | 90.0% | -2.2 to +3.3 |

With whole words, *şirket* ("company") does not match *şirketinde* ("in the company"). Five letters are a
crude replacement for a real stemmer, but they are enough to bring Turkish to the level of English here. In
English, where words change little, the trick does nothing reliable. German gains about as much as Turkish.

## Limitations

- Containing the answer is not the same as answering. A small LLM can still overlook it, or be distracted
  by the rest. No LLM was run.
- The search compares words only. Many RAG systems use embeddings, which can match a question and a chunk
  without shared words. The best chunk size may be different there.
- The questions were written by people who had the paragraph in front of them, so they share more words with it
  than real questions would. This helps a keyword search.
- 48 articles are a small collection. With thousands, finding the right article would be harder.
- The Turkish and German texts are translations from English, and some are clumsy.
- Only the marked place counts as the answer. If it also stands elsewhere in the article, that is not
  noticed.
- The best size depends on the texts. The two halves already differ: plain chunks of 500 reach 82.4% on the
  first half and 89.8% on the second.

## Run it

The questions are not included here. Clone them into `data/`, then run the script (about 15 seconds on
four cores).

```bash
pip install -r ../requirements.txt
git clone --depth 1 https://github.com/google-deepmind/xquad data/xquad
python experiment.py
python -m pytest
```

The numbers above use commit `7d30520`.

## Data

Articles and questions come from [XQuAD](https://github.com/google-deepmind/xquad) (Artetxe et al., 2020),
professional translations of a part of SQuAD 1.1 (Rajpurkar et al., 2016), under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The five paragraphs of each article are
joined into one text here. The short quotes above are from the same source.
