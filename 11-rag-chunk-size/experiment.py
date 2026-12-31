"""How large should the pieces be when a program looks up Turkish text for a local LLM?"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

from search import BM25, cut, overlapping, read, widen, words

HERE = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
SIZES, BUDGETS = [60, 125, 250, 500, 1000, 2000], [500, 1000, 2000, 4000]
BUDGET = 1000  # characters the language model gets to read, unless something else is said
EXAMPLE = 578  # number of the question that is printed
PREFIX = 5  # letters kept of each word, so that some endings disappear


@lru_cache
def load(language):
    """Articles as texts, and questions as (question, article, start and end of the answer)."""
    path = next(DATA.glob(f"**/xquad.{language}.json"), None)
    if path is None:
        sys.exit(f"xquad.{language}.json not found under {DATA}, see 'Run it' in the README")
    texts, questions = [], []
    for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
        text = ""
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                answer = qa["answers"][0]
                start = len(text) + answer["answer_start"]
                questions.append((qa["question"], len(texts), start, start + len(answer["text"])))
            text += paragraph["context"] + "\n"
        texts.append(text)
    return texts, questions


def run(job):
    """One setting for all questions. Returns what happened to each answer.

    2: it was read completely, 1: only its article was read, 0: not even that.
    """
    language, prefix, size, overlap, width, article_weight, budgets = job
    texts, questions = load(language)

    def terms(text):
        return [w[:prefix] for w in words(text, language == "tr")]

    pieces = [(i, *p) for i, t in enumerate(texts) for p in (overlapping if overlap else cut)(t, size)]
    owner = np.array([i for i, _, _ in pieces])
    index = BM25([terms(texts[i][a:b]) for i, a, b in pieces])
    articles = BM25([terms(t) for t in texts])
    if width > size:
        passages = [(i, *widen((a, b), width, len(texts[i]))) for i, a, b in pieces]
    else:
        passages = pieces
    result = np.zeros((len(budgets), len(questions)), dtype=int)
    for n, (question, article, start, end) in enumerate(questions):
        asked = terms(question)
        score = index.scores(asked) + article_weight * articles.scores(asked)[owner]
        order = np.argsort(-score, kind="stable")
        for m, budget in enumerate(budgets):
            seen = read((passages[i] for i in order), budget)
            if article in seen:
                result[m, n] = 1 + seen[article].issuperset(range(start, end))
    return result


def job(size=500, language="tr", prefix=PREFIX, overlap=False, width=0, article_weight=0, budgets=(BUDGET,)):
    return language, prefix, size, overlap, width, article_weight, budgets


def interval(difference, article, rounds=2000):
    """95% bootstrap interval. Whole articles are drawn, since their questions are not independent."""
    names = np.unique(article)
    total = np.array([difference[article == a].sum() for a in names])
    count = np.array([(article == a).sum() for a in names])
    drawn = np.random.default_rng(0).integers(len(names), size=(rounds, len(names)))
    return np.percentile(total[drawn].sum(axis=1) / count[drawn].sum(axis=1), [2.5, 97.5])


def look_at_chunks(texts, questions):
    """Why size matters: what the chunk with the answer shares with the question, and what is cut."""
    for size in SIZES[:5]:
        pieces, shared, whole = [cut(t, size) for t in texts], [], []
        for question, article, start, end in questions:
            a, b = next(p for p in pieces[article] if p[0] <= start < p[1])
            asked, there = ({w[:PREFIX] for w in words(t)} for t in (question, texts[article][a:b]))
            shared.append(len(asked & there) / len(asked))
            whole.append(end <= b)
        print(f"{size:>5}  {np.mean(shared):.0%} of the question words are in the chunk of the answer, "
              f"{1 - np.mean(whole):.1%} of the answers are cut in two")


def show_example(texts, question):
    """The first chunk for one question and the one with the answer, small and large."""
    print(f"\n{question[0]}  Answer: {texts[question[1]][question[2]:question[3]]}")
    for size in [125, 500]:
        pieces = [(i, *p) for i, t in enumerate(texts) for p in cut(t, size)]
        index = BM25([[w[:PREFIX] for w in words(texts[i][a:b])] for i, a, b in pieces])
        order = np.argsort(-index.scores([w[:PREFIX] for w in words(question[0])]), kind="stable")
        rank = next(r for r, i in enumerate(order)
                    if pieces[i][0] == question[1] and pieces[i][1] <= question[2] < pieces[i][2])
        for r in sorted({0, rank}):
            i, a, b = pieces[order[r]]
            print(f"size {size}, rank {r + 1:,} of {len(pieces):,}: {texts[i][a:b]!r}")


def main():
    texts, questions = load("tr")
    article = np.array([q[1] for q in questions])
    dev, test = article % 2 == 0, article % 2 == 1  # settings are chosen on dev, results are from test
    print(f"{len(texts)} articles, {sum(map(len, texts)):,} characters, "
          f"{dev.sum()} dev and {test.sum()} test questions")

    weights = [0.3, 1, 3, 10]
    wide = [(s, w) for s, w in product(SIZES[:4], [250, 500, 1000]) if w > s]
    methods = {
        "plain": [job(s) for s in SIZES[:5]],
        "overlapping": [job(s, overlap=True) for s in SIZES[:5]],
        "read wider": [job(s, width=w) for s, w in wide],
        "plain + article": [job(s, article_weight=a) for s in SIZES[:5] for a in weights],
        "overlapping + article": [job(s, overlap=True, article_weight=a) for s in SIZES[:5] for a in weights],
        "read wider + article": [job(s, width=w, article_weight=a) for s, w in wide for a in weights],
    }
    sizes = {s: job(s, budgets=tuple(BUDGETS)) for s in SIZES}
    forms = {(la, p, s): job(s, la, p) for la, p, s in product(["tr", "en", "de"], [99, PREFIX], SIZES[:5])}
    jobs = list(dict.fromkeys([*sizes.values(), *forms.values(), *(j for js in methods.values() for j in js)]))
    with ProcessPoolExecutor() as pool:
        done = dict(zip(jobs, pool.map(run, jobs)))

    def found(j, part, budget=0):
        return (done[j][budget] == 2)[part]

    print("\nAnswers read, by chunk size and budget")
    for s, j in sizes.items():
        cells = [f"{found(j, test, m).mean():6.1%}" if s <= b else "     -" for m, b in enumerate(BUDGETS)]
        print(f"{s:>5}  " + "  ".join(cells))

    for s in [250, 1000]:
        low, high = interval(found(sizes[s], test, 1) * 1.0 - found(sizes[500], test, 1), article[test])
        print(f"{s} instead of 500, budget {BUDGET}: {low:+.1%} to {high:+.1%}")

    print(f"\nWhat happens to the answers with a budget of {BUDGET}")
    for s in SIZES[:5]:
        outcome = done[sizes[s]][1][test]
        print(f"{s:>5}  read {np.mean(outcome == 2):.1%}  only the article {np.mean(outcome == 1):.1%}  "
              f"wrong articles {np.mean(outcome == 0):.1%}")

    print("\nThe chunk that holds the answer")
    look_at_chunks(texts, [q for q, t in zip(questions, test) if t])

    print("\nWhole words and first letters")
    for la, s in product(["tr", "en", "de"], SIZES[:5]):
        whole, short = found(forms[la, 99, s], test), found(forms[la, PREFIX, s], test)
        low, high = interval(short * 1.0 - whole, article[test])
        print(f"{la} {s:>5}  {whole.mean():.1%}  {short.mean():.1%}  gain {short.mean() - whole.mean():+.1%} "
              f"({low:+.1%} to {high:+.1%})")

    print("\nMethods, each with the setting that is best on dev, compared with plain")
    best = {name: max(js, key=lambda j: found(j, dev).mean()) for name, js in methods.items()}
    for name, j in best.items():
        low, high = interval(found(j, test) * 1.0 - found(best["plain"], test), article[test])
        print(f"{name:>21}  size {j[2]}, width {j[4]}, article {j[5]}  dev {found(j, dev).mean():.1%}  "
              f"test {found(j, test).mean():.1%} ({found(j, test).mean() - found(best['plain'], test).mean():+.1%}, "
              f"{low:+.1%} to {high:+.1%})")
    show_example(texts, questions[EXAMPLE])


if __name__ == "__main__":
    main()
