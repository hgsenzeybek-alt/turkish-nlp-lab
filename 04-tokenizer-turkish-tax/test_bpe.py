from bpe import BPE, chunks, merge

TEXT = ["evler evlerde evlerden", "okullar okullarda ışık şeker"] * 3


def test_chunks_lose_nothing():
    text = "Ankara'nın  nüfusu 5,8 milyon."
    assert "".join(chunks(text)) == text


def test_merge_does_not_overlap():
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1]


def test_round_trip_on_unseen_text():
    model = BPE.train(TEXT, 300)
    for text in ["evlerimizden çıktık", "naïve 東京 🙂"]:
        assert model.decode(model.encode(text)) == text


def test_most_frequent_pair_is_merged_first():
    model = BPE.train(["abab ab", "cd"], 257)
    assert model.vocab[256] == b"ab"


def test_fast_training_matches_recounting():
    """The incremental counts must give the same merges as counting from scratch."""
    words = [list(c.encode()) for s in TEXT for c in chunks(s)]
    expected = []
    for new in range(256, 290):
        counts = {}
        for w in words:
            for p in zip(w, w[1:]):
                counts[p] = counts.get(p, 0) + 1
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        if counts[best] < 2:
            break
        expected.append(best)
        words = [merge(w, best, new) for w in words]
    assert BPE.train(TEXT, 290).merges == expected


def test_truncated_equals_training_smaller():
    assert BPE.train(TEXT, 290).truncated(270).merges == BPE.train(TEXT, 270).merges
