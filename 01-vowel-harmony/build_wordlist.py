"""Rebuild data/boun_words.txt from a clone of UD_Turkish-BOUN.

    git clone --depth 1 https://github.com/UniversalDependencies/UD_Turkish-BOUN
    python build_wordlist.py UD_Turkish-BOUN/tr_boun-ud-train.conllu
"""

import sys
from pathlib import Path

from harmony import ALPHABET, VOWELS, tr_lower

SKIP = {"PROPN", "PUNCT", "NUM", "X"}  # names and symbols do not follow harmony


def surface_words(path):
    """Yield (form, tags), joining split tokens such as 'yılında' + 'yız'."""
    span_end, form, tags = 0, None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) != 10 or "." in cols[0]:
            continue
        if "-" in cols[0]:
            span_end, form, tags = int(cols[0].split("-")[1]), cols[1], []
        elif form is not None:
            tags.append(cols[3])
            if int(cols[0]) == span_end:
                yield form, tags
                form = None
        else:
            yield cols[1], [cols[3]]


def main(path):
    words = {tr_lower(form) for form, tags in surface_words(path) if not SKIP & set(tags)}
    words = sorted(w for w in words if set(w) <= ALPHABET and set(w) & set(VOWELS))
    out = Path(__file__).parent / "data" / "boun_words.txt"
    out.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"{len(words)} words -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
