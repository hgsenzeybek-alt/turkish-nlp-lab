"""Turkish nouns and finite verbs from two treebanks, with their analysis as a JSON text."""

import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from grammar import END, LETTERS

ALPHABET = END + '>_ "{}[]:,.-0123456789' + LETTERS  # > ends the word, _ fills it up to WIDTH
INDEX = {c: i for i, c in enumerate(ALPHABET)}
WIDTH = 18  # longer words are left out
CONTEXT = 120
CASE = {"Nom": "yalın", "Acc": "belirtme", "Dat": "yönelme", "Loc": "bulunma", "Abl": "ayrılma",
        "Gen": "tamlayan", "Ins": "araç"}
PERSON = {"1Sing": "ben", "2Sing": "sen", "3Sing": "o", "1Plur": "biz", "2Plur": "siz", "3Plur": "onlar"}


def lower(text):
    return text.replace("I", "ı").replace("İ", "i").lower()


def analysis(kind, stem, feats):
    """The JSON text for one treebank word, or None if the word is not a plain noun or finite verb."""
    f = dict(x.split("=") for x in feats.split("|")) if feats != "_" else {}
    if kind == "NOUN" and f.get("Case") in CASE and f.get("Number") in ("Sing", "Plur"):
        owner = PERSON.get(f.get("Person[psor]", "") + f.get("Number[psor]", ""))
        out = {"tür": "isim", "kök": stem, "çoğul": f["Number"] == "Plur", "sahip": owner, "hal": CASE[f["Case"]]}
    elif (kind == "VERB" and "Case" not in f and f.get("VerbForm", "Fin") == "Fin"
          and f.get("Person", "") + f.get("Number", "") in PERSON):
        out = {"tür": "fiil", "kök": stem, "olumsuz": f.get("Polarity") == "Neg",
               "kişi": PERSON[f["Person"] + f["Number"]]}
    else:
        return None
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def read(data, split):
    """word -> how often each analysis occurs"""
    words = defaultdict(Counter)
    for name in ["boun", "kenet"]:
        path = next(data.glob(f"*/tr_{name}-ud-{split}.conllu"), None)
        if path is None:
            sys.exit(f"tr_{name}-ud-{split}.conllu not found under {data}, see 'Run it' in the README")
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.match(r"\d+\t", line):
                _, form, lemma, kind, _, feats, *_ = line.split("\t")
                form, stem = lower(form), lower(lemma)
                if set(form + stem) <= set(LETTERS) and max(len(form), len(stem)) <= WIDTH:
                    text = analysis(kind, stem, feats)
                    if text:
                        words[form][text] += 1
    return words


def encode(text):
    return np.array([INDEX[c] for c in text])


def prompt(word):
    """All words are filled up to the same width, so that every answer starts at the same position."""
    return word.ljust(WIDTH, "_") + ">"
