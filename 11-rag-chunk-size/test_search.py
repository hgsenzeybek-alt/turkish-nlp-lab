import pytest

from search import BM25, cut, overlapping, read, widen, words

TEXT = "Ankara Türkiye'nin başkentidir. İstanbul ise ülkenin en kalabalık şehridir."


def test_turkish_lower_case():
    assert words("IŞIK İzmir'de") == ["ışık", "izmir", "de"]
    assert words("ISLAND", turkish=False) == ["island"]


@pytest.mark.parametrize("size", [5, 12, 30, 500])
def test_chunks_cover_the_text_once(size):
    pieces = cut(TEXT, size)
    assert "".join(TEXT[a:b] for a, b in pieces) == TEXT
    assert max(b - a for a, b in pieces) <= size


def test_chunks_end_between_words():
    assert [TEXT[a:b].strip() for a, b in cut(TEXT, 32)][:1] == ["Ankara Türkiye'nin başkentidir."]
    assert all(" " in TEXT[b - 1:b + 1] for _, b in cut(TEXT, 20)[:-1])


def test_overlapping_chunks_share_one_half():
    pieces = overlapping(TEXT, 40)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(TEXT)
    assert all(a[0] < b[0] < a[1] for a, b in zip(pieces, pieces[1:]))
    assert overlapping("kısa", 40) == [(0, 4)]


def test_bm25_by_hand():
    index = BM25([["a", "b"], ["b", "b"], ["c", "d"]])
    # "a" is in one of three documents: idf = ln(1 + 2.5 / 1.5). Its count is 1 at average length.
    assert index.scores(["a"]) == pytest.approx([0.98083, 0, 0], abs=1e-4)
    # A second "b" raises the score, but does not double it.
    once, twice, _ = index.scores(["b"])
    assert once < twice < 2 * once
    assert index.scores(["unknown"]).tolist() == [0, 0, 0]


def test_wider_passages_stay_inside_the_text():
    assert widen((40, 50), 30, 100) == (30, 60)
    assert widen((0, 10), 30, 100) == (0, 30)
    assert widen((95, 100), 30, 100) == (70, 100)
    assert widen((0, 10), 30, 20) == (0, 20)


def test_budget_is_never_exceeded_and_counts_nothing_twice():
    seen = read([(0, 0, 10), (0, 5, 15), (1, 0, 10)], 20)
    assert seen == {0: set(range(15)), 1: set(range(5))}
