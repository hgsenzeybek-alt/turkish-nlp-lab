"""Does forcing a small language model to write valid JSON also make its answers right?"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per process, the processes run in parallel

import numpy as np

from decode import generate, generate_skipping
from grammar import END, json_grammar, matches, schema_grammar
from model import Transformer
from words import ALPHABET, CONTEXT, read

HERE = Path(__file__).parent
STEPS = [100, 150, 250, 500, 4000]
TRIES = 10
GRAMMARS = {"free": None, "any JSON": json_grammar(), "schema": schema_grammar(),
            "schema, spaces": schema_grammar(space=" "), "schema, other order": schema_grammar(flip=True)}
FORMS = ["schema", "schema, spaces", "schema, other order"]


def load_model(step):
    model, weights = Transformer(len(ALPHABET), CONTEXT), np.load(HERE / "weights.npz")
    model.w = {k: weights[f"{step}/{k}"].astype(np.float32) for k in model.w}
    return model


def parse(answer):
    try:
        return json.loads(answer)
    except json.JSONDecodeError:
        return None


def fits(answer, form="schema"):
    return matches(GRAMMARS[form], answer + END)


def score(answers, gold):
    """Three yes/no values per word: valid JSON, fits the schema, is a right analysis.

    Any of the three forms of the schema will do, so other spaces or another order of the fields are
    not counted as errors. An analysis is right if the treebanks give it for this word at least once.
    """
    out = []
    for answer, right in zip(answers, gold):
        parsed = parse(answer)
        fitting = any(fits(answer, form) for form in FORMS)
        out.append((parsed is not None, fitting, fitting and parsed in [json.loads(r) for r in right]))
    return np.array(out)


def run(job):
    step, name, words = job
    return generate(load_model(step), words, GRAMMARS[name])


def run_retry(job):
    """Baseline without a grammar: the best answer first, then sample until one fits the schema."""
    step, words = job
    model, rng = load_model(step), np.random.default_rng(0)
    answers = generate(model, words)
    tries = np.ones(len(words), dtype=int)
    for _ in range(TRIES - 1):
        open_ = [i for i, a in enumerate(answers) if not fits(a)]
        if not open_:
            break
        for i, a in zip(open_, generate(model, [words[i] for i in open_], rng=rng)):
            answers[i] = a
            tries[i] += 1
    return answers, tries


def run_skipping(words):
    model = load_model(STEPS[-1])
    return [generate_skipping(model, w, GRAMMARS["schema"]) for w in words]


def interval(x):
    drawn = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
    return np.percentile(x[drawn].mean(axis=1), [2.5, 97.5])


def percent(x):
    return f"{100 * np.mean(x):5.1f}%"


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
    train, dev, test = (read(data, split) for split in ["train", "dev", "test"])
    words = sorted(w for w in test if w not in train and w not in dev)
    gold = [test[w] for w in words]
    print(f"{len(words):,} test words that do not occur in the training or development split")
    print(f"{load_model(STEPS[0]).n_params():,} weights")

    with ProcessPoolExecutor() as pool:
        jobs = {(s, n): pool.submit(run, (s, n, words)) for s in STEPS for n in GRAMMARS}
        retry_jobs = {s: pool.submit(run_retry, (s, words)) for s in STEPS}
        skip_job = pool.submit(run_skipping, words[::10])
        answers = {key: job.result() for key, job in jobs.items()}
        retries = {s: job.result() for s, job in retry_jobs.items()}
        skipped = skip_job.result()
    answers |= {(s, "retry"): a for s, (a, _) in retries.items()}
    scores = {key: score(a, gold) for key, a in answers.items()}

    print("\nsteps  method                valid JSON  fits schema  right")
    for s in STEPS:
        for n in ["free", "any JSON", "retry", *FORMS]:
            print(f"{s:>5}  {n:<20}  {'  '.join(percent(x) for x in scores[s, n].T)}")
        print(f"       tries per word with retry: {retries[s][1].mean():.2f}")

    broken_right = [scores[s, "schema"][~scores[s, "free"][:, 1], 2] for s in STEPS]
    print(f"\nBroken answers in all rows: {sum(map(len, broken_right))}, right with the schema: {sum(map(sum, broken_right))}")
    print("\nWhat the schema does to words, by what the model writes without it")
    for s in STEPS:
        broken = ~scores[s, "free"][:, 1]
        right = scores[s, "schema"][:, 2]
        same = np.mean([a == b for a, b, k in zip(answers[s, "free"], answers[s, "schema"], broken) if not k])
        line = f"{s:>5}  broken: {broken.sum():>5}"
        if broken.any() and (~broken).any():
            line += f", right after repair {percent(right[broken])}, right among the unbroken {percent(right[~broken])}"
        print(line + f", unbroken answers unchanged {percent(same)}")

    last = STEPS[-1]
    print("\nLoss of right answers after full training, compared with the schema in training form")
    for n in ["schema, spaces", "schema, other order"]:
        lost = scores[last, "schema"][:, 2].astype(float) - scores[last, n][:, 2]
        print(f"  {n}: {100 * lost.mean():.1f} points ({100 * interval(lost)[0]:.1f} to {100 * interval(lost)[1]:.1f})")

    print("\nShare of right fields after full training")
    for n in FORMS:
        fields = {}
        for a, right in zip(answers[last, n], gold):
            best = json.loads(right.most_common(1)[0][0])
            got = json.loads(a)
            fields.setdefault("tür", []).append(got["tür"] == best["tür"])
            for k in best:
                if k != "tür" and got["tür"] == best["tür"]:
                    fields.setdefault(k, []).append(got[k] == best[k])
        print(f"  {n:<20} " + "  ".join(f"{k} {percent(v)}" for k, v in fields.items()))

    same = all(a == b for (a, _), b in zip(skipped, answers[last, "schema"][::10]))
    passes, length = np.mean([p for _, p in skipped]), np.mean([len(a) + 1 for a, _ in skipped])
    print(f"\nSkipping characters without a choice, {len(skipped)} words: {passes:.1f} passes instead of "
          f"{length:.1f} per answer, same answers: {same}")

    print("\nExamples")
    for s in STEPS[:3]:
        broken = np.flatnonzero(~scores[s, "free"][:, 1])
        for i in broken[:: max(1, len(broken) // 4)][:4]:
            print(f"{s:>5}  {words[i]}")
            for n in ["free", "any JSON", "schema"]:
                print(f"         {n:<9} {answers[s, n][i]}   {'right' if scores[s, n][i, 2] else ''}")
    changed = np.flatnonzero(scores[last, "schema"][:, 2] & ~scores[last, "schema, other order"][:, 2])
    for i in changed[:: max(1, len(changed) // 6)][:6]:
        print(f"{last:>5}  {words[i]}\n         {answers[last, 'schema'][i]}\n         {answers[last, 'schema, other order'][i]}"
              f"\n         {answers[last, 'schema, spaces'][i]}")


if __name__ == "__main__":
    main()
