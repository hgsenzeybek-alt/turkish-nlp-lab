"""Byte-level BPE from scratch, the scheme behind most tokenizers of local LLMs."""

import heapq
import re
from collections import Counter, defaultdict

# Words keep their leading space, as in GPT-2: "ev" and " ev" are different strings.
CHUNK = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def chunks(text):
    """Split text into the pieces that merges are not allowed to cross."""
    return CHUNK.findall(text)


def merge(symbols, pair, new):
    """Replace every occurrence of `pair` in a list of token ids."""
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


class BPE:
    """Ids 0-255 are raw bytes, every later id is the merge of two earlier ones."""

    def __init__(self, merges):
        self.merges = list(merges)
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.cache = {}

    @classmethod
    def train(cls, sentences, vocab_size):
        counts = Counter(c for s in sentences for c in chunks(s))
        words = [list(c.encode("utf-8")) for c in counts]
        freqs = list(counts.values())
        pairs, where = Counter(), defaultdict(set)
        for i, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pairs[pair] += freqs[i]
                where[pair].add(i)

        # The heap may hold outdated counts. They are skipped when they come up,
        # which is much cheaper than recounting all pairs after every merge.
        heap = [(-n, pair) for pair, n in pairs.items()]
        heapq.heapify(heap)
        merges = []
        while heap and 256 + len(merges) < vocab_size:
            n, pair = heapq.heappop(heap)
            if -n != pairs[pair]:
                continue
            if -n < 2:  # a pair seen once is not a pattern
                break
            new = 256 + len(merges)
            merges.append(pair)
            changed = set()
            for i in where.pop(pair):
                old, word = words[i], merge(words[i], pair, new)
                for p in zip(old, old[1:]):
                    pairs[p] -= freqs[i]
                    changed.add(p)
                for p in zip(word, word[1:]):
                    pairs[p] += freqs[i]
                    where[p].add(i)
                    changed.add(p)
                words[i] = word
            for p in changed:
                if pairs[p] > 0:
                    heapq.heappush(heap, (-pairs[p], p))
        return cls(merges)

    def truncated(self, vocab_size):
        """Smaller tokenizer. Merges are learned in order, so a prefix is enough."""
        return BPE(self.merges[: vocab_size - 256])

    def encode_chunk(self, chunk):
        if chunk not in self.cache:
            symbols = list(chunk.encode("utf-8"))
            while len(symbols) > 1:
                # Apply the merge that was learned first, as during training.
                pair = min(zip(symbols, symbols[1:]), key=lambda p: self.ranks.get(p, float("inf")))
                if pair not in self.ranks:
                    break
                symbols = merge(symbols, pair, self.ranks[pair])
            self.cache[chunk] = symbols
        return self.cache[chunk]

    def encode(self, text):
        return [t for c in chunks(text) for t in self.encode_chunk(c)]

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def show(self, text):
        """Readable segmentation. Bytes that are only part of a letter appear as <c5>."""
        parts = []
        for i in self.encode(text):
            try:
                parts.append(self.vocab[i].decode("utf-8"))
            except UnicodeDecodeError:
                parts.append("".join(f"<{b:02x}>" for b in self.vocab[i]))
        return "|".join(parts)
