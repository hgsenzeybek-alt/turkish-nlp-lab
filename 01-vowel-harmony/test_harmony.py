import random
from pathlib import Path

from harmony import CharNgram, harmony_rate, split_vowels, tr_lower, transition_matrix, vowel_pairs


def test_turkish_lowercase():
    assert tr_lower("ISPARTA İZMİR") == "ısparta izmir"


def test_vowel_pairs_skip_consonants():
    assert vowel_pairs("kitaplar") == [("i", "a"), ("a", "a")]


def test_harmony_rate():
    assert harmony_rate(["evlerimiz", "okullar"]) == 1.0
    assert harmony_rate(["kitap"]) == 0.0


def test_split_recovers_front_and_back():
    path = Path(__file__).parent / "data" / "boun_words.txt"
    groups, _ = split_vowels(transition_matrix(path.read_text(encoding="utf-8").split()))
    assert {frozenset(g) for g in groups} == {frozenset("aıou"), frozenset("eiöü")}


def test_ngram_only_uses_seen_transitions():
    model = CharNgram(2).fit(["ev", "el"])
    assert {model.sample(random.Random(i)) for i in range(50)} == {"ev", "el"}
