import json
from collections import Counter

import numpy as np
import pytest

from decode import generate, generate_skipping
from experiment import GRAMMARS, fits, load_model, score
from grammar import END, advance, allowed, json_grammar, matches, schema_grammar
from model import Transformer
from words import ALPHABET, analysis

JSON, SCHEMA = json_grammar(), schema_grammar()
NOUN = '{"tür":"isim","kök":"ev","çoğul":true,"sahip":"biz","hal":"ayrılma"}'
WORDS = ["evlerimizden", "gelmediler", "kitap", "xqzw"]


@pytest.mark.parametrize("text", ["0", "-1.50", '""', "[]", "{ }", "[1, [2, {\"a\": null}], true]", NOUN])
def test_json_grammar_accepts(text):
    json.loads(text)
    assert matches(JSON, text + END)


@pytest.mark.parametrize("text", ["", "01", "1.", "[1,]", "{a:1}", '{"a"}', "[[1]", '"a', "true false"])
def test_json_grammar_rejects(text):
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)
    assert not matches(JSON, text + END)


def test_random_walks_through_the_json_grammar_are_json():
    rng, finished = np.random.default_rng(0), 0
    for _ in range(500):
        g, text = JSON, ""
        while g != ("empty",) and len(text) < 60:
            c = str(rng.choice(sorted(allowed(g))))
            g, text = advance(g, c), text + c
        if g == ("empty",):
            json.loads(text)
            finished += 1
    assert finished > 50


def test_schema():
    assert fits(NOUN)
    assert not fits(NOUN.replace("ayrılma", "ayrıl"))
    assert not fits(NOUN.replace('"hal"', '"kişi"'))
    assert not fits(NOUN.replace("ev", ""))
    assert allowed(SCHEMA) == {"{"}


def test_an_untrained_model_can_only_write_valid_answers():
    model = Transformer(len(ALPHABET), 120)
    assert not any(fits(a) for a in generate(model, WORDS))
    for name in ["schema", "schema, spaces", "schema, other order"]:
        for rng in [None, np.random.default_rng(0)]:
            answers = generate(model, WORDS, GRAMMARS[name], rng)
            assert all(matches(GRAMMARS[name], a + END) for a in answers)
            assert score(answers, [Counter()] * 4)[:, :2].all()


@pytest.mark.parametrize("step", [150, 4000])
def test_skipping_gives_the_same_answers_with_fewer_passes(step):
    model = load_model(step)
    for word, answer in zip(WORDS, generate(model, WORDS, SCHEMA)):
        skipped, passes = generate_skipping(model, word, SCHEMA)
        assert skipped == answer and passes < len(answer) / 2


def test_a_valid_free_answer_is_not_changed_by_the_grammar():
    model = load_model(4000)
    for free, forced in zip(generate(model, WORDS), generate(model, WORDS, SCHEMA)):
        assert not fits(free) or free == forced


def test_score_ignores_field_order_but_not_content():
    flipped = '{"tür":"isim","hal":"ayrılma","sahip":"biz","çoğul":true,"kök":"ev"}'
    wrong, broken = NOUN.replace("biz", "siz"), NOUN[:-1]
    twice = NOUN.replace('"hal"', '"hal":null,"hal"')  # Python reads this, but the schema forbids it
    assert score([NOUN, flipped, wrong, broken, twice], [Counter([NOUN])] * 5).tolist() == [
        [True, True, True], [True, True, True], [True, True, False], [False, False, False], [True, False, False]]


def test_analysis():
    assert analysis("NOUN", "ev", "Case=Abl|Number=Plur|Number[psor]=Plur|Person[psor]=1") == NOUN
    assert analysis("VERB", "gel", "Number=Plur|Person=3|Polarity=Neg|VerbForm=Fin") == (
        '{"tür":"fiil","kök":"gel","olumsuz":true,"kişi":"onlar"}')
    assert analysis("VERB", "gel", "Polarity=Pos|VerbForm=Conv") is None


def test_gradients():
    model = Transformer(6, 5, dim=8, layers=2, heads=2)
    model.w = {k: w.astype(np.float64) * 10 for k, w in model.w.items()}
    rng = np.random.default_rng(0)
    ids, targets, weight = rng.integers(0, 6, (2, 5)), rng.integers(0, 6, (2, 5)), rng.integers(0, 2, (2, 5))
    _, grads = model.loss_and_grads(ids, targets, weight)
    # The loss weights are stored in single precision, so the comparison is not exact.
    for k, w in model.w.items():
        at = tuple(rng.integers(0, n) for n in w.shape) if k != "tok" else (ids[0, 0], 1)
        old, values = w[at], []
        for change in [1e-4, -1e-4]:
            w[at] = old + change
            values.append(model.loss_and_grads(ids, targets, weight)[0])
        w[at] = old
        assert abs((values[0] - values[1]) / 2e-4 - grads[k][at]) < 1e-4
