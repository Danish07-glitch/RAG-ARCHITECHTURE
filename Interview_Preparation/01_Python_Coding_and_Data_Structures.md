# Interview Preparation 01 — Python Coding and Data Structures

> **Coding problems C1–C18 and Python questions PY1–PY10** · Draws on Chapters 1, 2, 3, 6, 9, 10, 11 and
> 12 · Roadmap weeks 1–2, then one or two problems in the weeks listed below · Difficulty: *(Easy)*,
> *(Medium)*, *(Hard)*
>
> These are representative problems of the kind asked in coding rounds for GenAI and backend engineering
> roles. None is attributed to a company. Every solution below was run, and the output under it is the
> output of that run. A test suite of 166 cases, including randomized checks against brute-force
> answers, passed against these exact solutions; it is reproduced at the end of the file.

**How to use this file.** Read the problem, close the file, and solve it in 25 to 35 minutes on paper or
in a plain editor, talking aloud. Then compare with the solution, run it, and write two tests of your own
before reading the follow-up. Save each solution under the file name in its heading if you want to run the
test suite at the end.

---

## What a Coding Round Looks For

Many GenAI engineering loops include one or two coding rounds. Some use classic data-structure puzzles;
more and more use practical problems close to the job: parse a stream, rank results, limit a rate, batch
requests. Both are scored on the same five things:

| Signal | What the interviewer wants to see |
|---|---|
| Clarifying | You ask about input sizes, empty and duplicate inputs, ties and ordering before writing code |
| Correctness | A working solution first, then improvements; edge cases handled on purpose |
| Complexity | Time and memory stated without being asked, and the cheaper alternative named |
| Testing | You run through an example by hand and name the tests you would write |
| Code quality | Clear names, small functions, type hints, no clever tricks you cannot explain |

The problems below are practical ones, each tied to a part of the course where the same algorithm does
real work. They cover the standard patterns: hashing, heaps, intervals, sliding windows, stacks, graphs,
dynamic programming and concurrency. For pure puzzle practice, work through a standard problem list on a
practice site as well, by pattern rather than at random: two problems a week over the 26 weeks gives about
fifty, enough to meet each common pattern several times.

**Suggested order.**

| Week | Problems | Connects to |
|---|---|---|
| 1 | C1, C3 (arrays and hashing) | §1.13 interview questions |
| 2 | C2, C5 | §1.2, §5.2 similarity; §6.13 citations |
| 3–4 | C14 | §2.3 tokenization |
| 5–6 | C15, C16 | §3.6 decoding |
| 8–10 | C4, C9 | §5.7, §6.6 chunking; §5.9–§5.13 vector search |
| 12 | C10, C11 | §4.5 structured output; §7.4 streaming provider layer |
| 17–19 | C12 | §7.7, §9.10 graphs and workflows |
| 20–21 | C13 | §10.5 measuring speech recognition |
| 22–23 | C7, C8, C17, C18 | §11.6 caching, §11.10 rate limits, §11.3 concurrency, §11.11 batching |
| 24 | C6 | §12.3 contamination |
| any | PY1–PY10 | Python itself |

---

## Arrays, Hashing and Intervals

**C1. Deduplicate documents.** *(Easy)* · `c01_dedupe.py`

Given a list of documents, return the indices of the first occurrence of each distinct document, in input
order. Two documents are the same if they differ only in case, Unicode form or whitespace.

*What the interviewer looks for:* a set for membership in O(1), a normalization function separated from
the loop, and a question about what "the same" means before any code.

Normalize, hash, and keep the first index whose hash has not been seen. Hashing the normalized text with
SHA-256 keeps the set small when documents are long; for short strings, the normalized text itself can be
the key.

```python
import hashlib
import re
import unicodedata


def normalize(text: str) -> str:
    """Unify Unicode forms, ignore case and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def dedupe(docs: list[str]) -> list[int]:
    """Indices of the first occurrence of each distinct document, in input order."""
    seen: set[str] = set()
    keep = []
    for i, doc in enumerate(docs):
        key = hashlib.sha256(normalize(doc).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep


if __name__ == "__main__":
    docs = ["Refunds take 5 days.", "refunds  take 5 days.", "Refunds take 7 days.",
            "ＲＥＦＵＮＤＳ take 5 days.", "Refunds take 5 days.\n"]
    print(dedupe(docs))
```

Output from our run:

```text
[0, 2]
```

Time O(total characters); memory O(distinct documents). The full-width "ＲＥＦＵＮＤＳ" matches after NFKC
normalization.

- *Follow-up:* Documents that differ by one word should also count as duplicates. What changes? (Exact
  hashing cannot see them. Compare sets of word n-grams or character shingles with Jaccard similarity, as
  in C6, and use MinHash with locality-sensitive hashing to avoid comparing every pair.)
- **Go deeper:** §6.5 (deduplication), §8.8.

**C2. Top-k most similar vectors.** *(Easy)* · `c02_top_k.py`

Given a query vector and n stored vectors, return the k most cosine-similar, best first.

*What the interviewer looks for:* a heap of size k instead of a full sort, a zero-norm guard, and, if
NumPy is allowed, a vectorized version.

`heapq.nlargest` keeps a heap of k items, O(n log k) instead of O(n log n) for sorting. With NumPy,
normalize the rows once, compute all scores with one matrix-vector product, and use `argpartition` to find
the k best in O(n) before sorting only those k.

```python
import heapq
import math

import numpy as np


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def top_k(query: list[float], vectors: list[list[float]], k: int) -> list[tuple[int, float]]:
    """The k most similar vectors as (index, score), best first; ties keep input order."""
    scores = [cosine(query, v) for v in vectors]
    best = heapq.nlargest(k, range(len(vectors)), key=scores.__getitem__)  # O(n log k)
    return [(i, round(scores[i], 3)) for i in best]


def top_k_numpy(query: np.ndarray, matrix: np.ndarray, k: int) -> np.ndarray:
    """Same result for a (n, d) matrix: normalize once, one matrix-vector product."""
    rows = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    scores = rows @ (query / np.linalg.norm(query))
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]           # the k best, unordered: O(n)
    return part[np.argsort(-scores[part], kind="stable")]  # order only those k


if __name__ == "__main__":
    vectors = [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0.7, 0.7, 0], [-1, 0, 0]]
    print(top_k([1, 0.2, 0], vectors, k=3))
    print(top_k_numpy(np.array([1, 0.2, 0]), np.array(vectors, dtype=float), k=3))
```

Output from our run:

```text
[(1, 0.996), (0, 0.981), (3, 0.832)]
[1 0 3]
```

- *Follow-up:* The store holds 100 million vectors. What then? (Exact search reads every vector for every
  query; an approximate index such as HNSW or IVF answers in milliseconds at a small recall cost, which
  you measure against exact search on a sample.)
- **Go deeper:** §1.2, §5.2, §5.9–§5.11.

**C3. Reciprocal rank fusion.** *(Easy)* · `c03_rrf.py`

Given several ranked lists of document IDs from different retrievers, merge them into one ranking. The
retrievers' scores are not comparable.

*What the interviewer looks for:* knowing that rank-based fusion avoids score normalization, a dictionary
of accumulated scores, and a deterministic tie-break.

Each list adds $1/(k + \text{rank})$ to every document it contains, with $k = 60$ by convention, and the
documents are sorted by their sums. `dict.fromkeys` drops repeated IDs within one list while keeping the
order, so a retriever cannot vote twice for the same document.

```python
from collections import defaultdict


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) for each document it ranks."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(dict.fromkeys(ranking), start=1):  # first appearance only
            scores[doc] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


if __name__ == "__main__":
    bm25 = ["d3", "d1", "d7", "d2"]
    dense = ["d1", "d2", "d3", "d9"]
    for doc, score in rrf([bm25, dense]):
        print(f"{doc} {score:.5f}")
```

Output from our run:

```text
d1 0.03252
d3 0.03227
d2 0.03175
d7 0.01587
d9 0.01562
```

Document d1, ranked first and second, beats d3, ranked first and third. Time O(total list length plus d
log d) for d distinct documents.

- *Follow-up:* What does $k$ do? (It flattens the curve: with a large $k$, rank 1 and rank 5 contribute
  almost the same, so agreement between lists matters more than top positions.)
- **Go deeper:** §5.5 · [File 05](05_Prompting_Embeddings_and_RAG.md), Q47.

**C4. Chunk tokens with overlap.** *(Easy)* · `c04_chunk.py`

Split a list of tokens into windows of `size` tokens, where each window repeats the last `overlap` tokens
of the previous one. Do not produce a final window that is contained in the one before it.

*What the interviewer looks for:* validating `overlap < size` (otherwise the loop never advances), and the
two edge cases: an empty list and a list shorter than one window.

```python
def chunk(tokens: list[str], size: int, overlap: int) -> list[list[str]]:
    """Windows of `size` tokens, each sharing `overlap` tokens with the previous one."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    step = size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        chunks.append(tokens[start:start + size])
        if start + size >= len(tokens):  # this window reached the end: stop
            break
    return chunks


if __name__ == "__main__":
    words = "one two three four five six seven eight nine ten".split()
    for piece in chunk(words, size=4, overlap=1):
        print(piece)
    print(chunk(words[:4], size=4, overlap=1), chunk([], size=4, overlap=1))
```

Output from our run:

```text
['one', 'two', 'three', 'four']
['four', 'five', 'six', 'seven']
['seven', 'eight', 'nine', 'ten']
[['one', 'two', 'three', 'four']] []
```

- *Follow-up:* How would you chunk by sentences instead of tokens? (Split into sentences first, then pack
  whole sentences into windows up to the size, carrying the last sentence or two as the overlap; a
  sentence longer than the window falls back to token splitting.)
- **Go deeper:** §5.7, §6.6.

**C5. Merge overlapping spans.** *(Medium)* · `c05_merge_spans.py`

A RAG answer cites several character spans of a source document. Merge spans that overlap or touch, so
that the interface highlights each region once.

*What the interviewer looks for:* sorting by start first, then one pass; a decision about whether touching
spans merge; and the half-open convention `[start, end)`.

```python
def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge half-open character spans [start, end) that overlap or touch."""
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


if __name__ == "__main__":
    cited = [(40, 52), (0, 10), (8, 15), (15, 20), (60, 61), (45, 50)]
    print(merge_spans(cited))
```

Output from our run:

```text
[(0, 20), (40, 52), (60, 61)]
```

Time O(n log n) for the sort, then O(n). The test suite checks the result against a brute-force set of
covered positions on 200 random cases.

- *Follow-up:* Now count, for each merged region, how many citations cover it. (Keep a counter per merged
  span while merging; for coverage depth at each position, use a sweep line over +1 at starts and −1 at
  ends.)
- **Go deeper:** §6.13.

**C6. Find test items that leaked into training data.** *(Medium)* · `c06_overlap.py`

Return the indices of test items that share a word n-gram with any training document, and write a Jaccard
similarity for near-duplicates.

*What the interviewer looks for:* building the training n-grams once into a set, so each test item costs
only its own n-grams, and noticing what the check cannot see.

```python
import re


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def leaked(test_items: list[str], train_docs: list[str], n: int = 13) -> list[int]:
    """Indices of test items that share at least one word n-gram with the training data."""
    train: set[tuple[str, ...]] = set()
    for doc in train_docs:
        train |= ngrams(doc, n)
    return [i for i, item in enumerate(test_items) if ngrams(item, n) & train]


def jaccard(a: str, b: str, n: int = 3) -> float:
    x, y = ngrams(a, n), ngrams(b, n)
    return len(x & y) / len(x | y) if x | y else 0.0


if __name__ == "__main__":
    train = ["Who was the 3rd president of the United States ?",
             "The quick brown fox jumps over the lazy dog near the river bank at dawn every day"]
    test = ["Who was the 23rd president of the United States ?",
            "Yesterday the quick brown fox jumps over the lazy dog near the river bank at dawn"]
    print(leaked(test, train, n=13), leaked(test, train, n=5))
    print(round(jaccard(test[0], train[0]), 2))
```

Output from our run:

```text
[1] [0, 1]
0.4
```

The first test question differs from a training question by one word, but it has fewer than 13 words, so
the 13-gram rule cannot flag it; at n = 5 it is caught. That is the blind spot §12.3 measured: only 16 of
TREC's 500 test questions have 13 or more words. The word 3-gram Jaccard of the pair is 0.4, because one
changed word removes up to three shared 3-grams; Chapter 8's character 5-grams scored the same pair 0.80.

- *Follow-up:* The training set has a billion documents. (Hash the n-grams and keep them in a Bloom filter
  or a sorted on-disk set, and shard by hash.)
- **Go deeper:** §8.8, §12.3 · [File 06](06_Agents_Fine_Tuning_and_Evaluation.md), Q94.

---

## Caches, Queues and Heaps

**C7. An LRU cache whose entries expire.** *(Medium)* · `c07_ttl_cache.py`

Implement `get` and `put` for a cache that holds at most `capacity` entries, evicts the least recently
used, and treats entries older than `ttl` seconds as missing.

*What the interviewer looks for:* O(1) operations with an ordered dictionary (or a hash map plus a doubly
linked list), a clock passed in so tests can control time, and a way to tell a stored `None` from a miss.

```python
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any


class TTLCache:
    """Least-recently-used cache whose entries also expire `ttl` seconds after they are written."""

    def __init__(self, capacity: int, ttl: float, clock: Callable[[], float] = time.monotonic):
        self.capacity, self.ttl, self.clock = capacity, ttl, clock
        self._data: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()

    def get(self, key: Hashable, default: Any = None) -> Any:
        item = self._data.get(key)
        if item is None:
            return default
        expires, value = item
        if self.clock() >= expires:
            del self._data[key]
            return default
        self._data.move_to_end(key)  # now the most recently used
        return value

    def put(self, key: Hashable, value: Any) -> None:
        self._data[key] = (self.clock() + self.ttl, value)
        self._data.move_to_end(key)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)  # evict the least recently used


if __name__ == "__main__":
    now = [0.0]
    cache = TTLCache(capacity=2, ttl=10, clock=lambda: now[0])
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")       # "a" is now more recent than "b"
    cache.put("c", 3)    # evicts "b"
    print(cache.get("a"), cache.get("b"), cache.get("c"))
    now[0] = 10.0
    print(cache.get("a"), len(cache._data))
```

Output from our run:

```text
1 None 3
None 1
```

Expired entries are removed lazily, when read. The last line shows the cost: the expired entry still
occupies its slot until someone reads it or it is evicted.

- *Follow-up:* This cache sits in front of an LLM. What goes into the key? (Everything that changes the
  answer: model, prompt version, the full messages and parameters such as `max_tokens`, scoped by tenant
  and permission set; and only complete answers are stored.)
- **Go deeper:** §11.6 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q100.

**C8. A token bucket.** *(Medium)* · `c08_token_bucket.py`

Implement a limiter that allows bursts up to `capacity` and a sustained `rate` per second, where one
request may cost many units (LLM tokens), and that tells a refused caller how long to wait.

*What the interviewer looks for:* refilling from elapsed time instead of a background timer, capping at
the capacity, and computing the wait instead of returning a constant.

```python
import time
from collections.abc import Callable


class TokenBucket:
    """Allows bursts up to `capacity` and a sustained `rate` per second; one request may cost many."""

    def __init__(self, rate: float, capacity: float, clock: Callable[[], float] = time.monotonic):
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.tokens = capacity
        self.updated = clock()

    def try_acquire(self, cost: float = 1.0) -> tuple[bool, float]:
        """(admitted, seconds to wait before retrying)."""
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity: this request can never be admitted")
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        return False, (cost - self.tokens) / self.rate


if __name__ == "__main__":
    now = [0.0]
    bucket = TokenBucket(rate=100, capacity=1000, clock=lambda: now[0])  # LLM tokens per second
    print(bucket.try_acquire(800), bucket.try_acquire(300))
    now[0] = 1.0
    print(bucket.try_acquire(300))
```

Output from our run:

```text
(True, 0.0) (False, 1.0)
(True, 0.0)
```

After the burst of 800, 200 units remain, so the request for 300 must wait for 100 more: one second at 100
per second. One second later the bucket holds 300 and admits it.

- *Follow-up:* Ten replicas share the limit. (Keep the bucket in Redis and update it in one Lua script: a
  read-then-write from each replica is a race, which in §11.10 admitted 50 of 50 requests at a limit of
  20.)
- **Go deeper:** §11.10 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q103.

**C9. Merge ranked results from shards.** *(Medium)* · `c09_merge_shards.py`

A vector index is split across shards. Each returns its hits as `(score, doc)` sorted best first, and a
document may appear on more than one shard. Return the global top k without duplicates.

*What the interviewer looks for:* a k-way merge with a heap that stops after k results, instead of
concatenating and sorting everything.

```python
import heapq


def merge_shards(shards: list[list[tuple[float, str]]], k: int) -> list[tuple[float, str]]:
    """Global top k from shards that each return (score, doc) sorted best first; skip duplicates."""
    out: list[tuple[float, str]] = []
    seen: set[str] = set()
    for score, doc in heapq.merge(*shards, key=lambda hit: -hit[0]):  # lazy k-way merge
        if doc in seen:
            continue
        seen.add(doc)
        out.append((score, doc))
        if len(out) == k:
            break
    return out


if __name__ == "__main__":
    shard_a = [(0.91, "a1"), (0.72, "a2"), (0.40, "a3")]
    shard_b = [(0.88, "b1"), (0.85, "a1"), (0.30, "b2")]  # a replica of a1 lives on shard b too
    shard_c = [(0.79, "c1")]
    print(merge_shards([shard_a, shard_b, shard_c], k=4))
```

Output from our run:

```text
[(0.91, 'a1'), (0.88, 'b1'), (0.79, 'c1'), (0.72, 'a2')]
```

`heapq.merge` is lazy, so the work is O((k + d) log s) for s shards and d skipped duplicates. Scores must
be comparable across shards, which holds when every shard uses the same model and metric.

- *Follow-up:* What if the shards use different retrievers? (Their scores are not comparable; fuse by rank
  instead, as in C3.)
- **Go deeper:** §5.13, §6.7.

---

## Streams and Parsing

**C10. Detect the first complete JSON object in a stream.** *(Medium)* · `c10_json_stream.py`

A model streams its reply in chunks. Somewhere in it, possibly after some prose, is a JSON object. Return
it, parsed, as soon as its closing brace arrives, and not before.

*What the interviewer looks for:* tracking nesting depth while ignoring brackets inside strings, handling
escaped quotes, and state that survives across chunk boundaries.

```python
import json


class FirstJsonObject:
    """Feed streamed text; returns the first complete top-level JSON object as soon as it closes."""

    def __init__(self) -> None:
        self.buf: list[str] = []
        self.depth = 0
        self.in_string = False
        self.escaped = False
        self.done = False

    def feed(self, chunk: str) -> dict | None:
        if self.done:
            return None
        for ch in chunk:
            if not self.buf and ch != "{":
                continue  # skip any prose before the object
            self.buf.append(ch)
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == '"':
                    self.in_string = False
            elif ch == '"':
                self.in_string = True
            elif ch in "{[":
                self.depth += 1
            elif ch in "}]":
                self.depth -= 1
                if self.depth == 0:
                    self.done = True
                    return json.loads("".join(self.buf))  # also checks that brackets match
        return None


if __name__ == "__main__":
    chunks = ['Sure! Here it is: {"answer": "use {braces}', ' and \\"quotes\\"", "sources": [1, ',
              '2]} Anything else?']
    finder = FirstJsonObject()
    for i, chunk in enumerate(chunks):
        result = finder.feed(chunk)
        print(i, result)
```

Output from our run:

```text
0 None
1 None
2 {'answer': 'use {braces} and "quotes"', 'sources': [1, 2]}
```

One counter suffices for depth; `json.loads` at the end checks that the brackets match. The tests split
the text at random positions 50 times, including inside escape sequences, and always get the same object.

- *Follow-up:* Why not ask the provider for structured output instead? (Do, when it is available: it
  constrains generation to the schema. A parser like this one is still useful for models without that
  feature and for showing partial results while the reply streams.)
- **Go deeper:** §4.5, §7.4.

**C11. Stop sequences that span chunks.** *(Hard)* · `c11_stop_filter.py`

Pass streamed text to the user, but stop at the first of several stop sequences, which may be split across
chunks. Never show any part of a stop sequence.

*What the interviewer looks for:* the insight that the end of each chunk may be the start of a stop
sequence, so that much text must be held back until the next chunk decides; and a `flush` for the end of
the stream.

```python
class StopFilter:
    """Pass streamed text through until a stop sequence appears, even one split across chunks."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.pending = ""
        self.stopped = False

    def feed(self, chunk: str) -> str:
        if self.stopped:
            return ""
        text = self.pending + chunk
        hits = [i for s in self.stops if (i := text.find(s)) != -1]
        if hits:
            self.stopped, self.pending = True, ""
            return text[:min(hits)]
        hold = 0  # the longest end of `text` that could be the start of a stop sequence
        for s in self.stops:
            for n in range(min(len(s) - 1, len(text)), hold, -1):
                if text.endswith(s[:n]):
                    hold = n
                    break
        self.pending = text[len(text) - hold:]
        return text[:len(text) - hold]

    def flush(self) -> str:
        """Call when the stream ends: release text held back for a stop that never came."""
        out, self.pending = ("" if self.stopped else self.pending), ""
        return out


if __name__ == "__main__":
    f = StopFilter(["\nUser:", "</answer>"])
    for chunk in ["The refund was", " issued.\nUs", "er: thanks", " anyway"]:
        print(repr(f.feed(chunk)))
    g = StopFilter(["</answer>"])
    print([g.feed("Total: 4 <"), g.feed("/b>"), g.flush()])
```

Output from our run:

```text
'The refund was'
' issued.'
''
''
['Total: 4 ', '</b>', '']
```

The second chunk ends with "\nUs", which could begin "\nUser:", so the filter holds it back; the third
chunk completes the stop sequence and nothing more is shown. In the second example the held "<" turns out
to be harmless and is released. The work per chunk grows with the chunk's length times the number of stop
sequences; with many stop sequences, an Aho–Corasick automaton scans each character once.

- *Follow-up:* Most APIs accept stop sequences. Why write this? (When you stream through your own service,
  filter tool-call markers, or run a local model whose server does not implement them; the same hold-back
  logic also keeps a partial secret or a partial Markdown image link from reaching the client.)
- **Go deeper:** §3.6, §11.4 · [File 04](04_LLM_Architecture_and_Inference.md), Q17.

---

## Graphs and Dynamic Programming

**C12. Run workflow steps in parallel waves.** *(Medium)* · `c12_waves.py`

A workflow maps each step to the steps whose outputs it needs. Return the steps grouped into waves that
can run in parallel, or report a cycle.

*What the interviewer looks for:* Kahn's algorithm (counting unmet inputs, releasing steps whose count
reaches zero), handling steps that appear only as inputs, and detecting a cycle from the steps left over.

```python
def waves(needs: dict[str, set[str]]) -> list[list[str]]:
    """Group workflow steps into waves that can run in parallel; `needs` maps a step to its inputs."""
    steps = set(needs) | {n for inputs in needs.values() for n in inputs}
    waiting = {s: len(needs.get(s, ())) for s in steps}  # unmet inputs per step
    users: dict[str, list[str]] = {s: [] for s in steps}
    for step, inputs in needs.items():
        for n in inputs:
            users[n].append(step)
    ready = sorted(s for s in steps if waiting[s] == 0)
    order: list[list[str]] = []
    while ready:
        order.append(ready)
        unlocked = []
        for s in ready:
            for user in users[s]:
                waiting[user] -= 1
                if waiting[user] == 0:
                    unlocked.append(user)
        ready = sorted(unlocked)
    if sum(len(w) for w in order) != len(steps):
        raise ValueError(f"cycle among {sorted(s for s in steps if waiting[s] > 0)}")
    return order


if __name__ == "__main__":
    workflow = {"answer": {"search_docs", "lookup_order"}, "search_docs": {"rewrite"},
                "lookup_order": {"auth"}, "rewrite": set(), "check": {"answer"}}
    print(waves(workflow))
    try:
        waves({"a": {"b"}, "b": {"c"}, "c": {"a"}, "d": set()})
    except ValueError as e:
        print(e)
```

Output from our run:

```text
[['auth', 'rewrite'], ['lookup_order', 'search_docs'], ['answer'], ['check']]
cycle among ['a', 'b', 'c']
```

Time and memory O(steps + edges). The waves are the same idea as a graph framework's super-steps: every
step in a wave has all its inputs, so the wave can run concurrently.

- *Follow-up:* A step fails. What runs next? (Nothing that depends on it, directly or transitively; the
  steps of the current wave that succeeded keep their results so a retry resumes from the failure, which
  is what checkpointing gives you.)
- **Go deeper:** §9.9, §9.10.

**C13. Word error rate.** *(Medium)* · `c13_wer.py`

Compute the word error rate of a speech transcript against a reference: the minimum number of word
substitutions, deletions and insertions, divided by the number of reference words.

*What the interviewer looks for:* the edit-distance recurrence, written as dynamic programming, and the
memory improvement from keeping one previous row.

```python
def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / reference words, by edit distance over words."""
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        raise ValueError("empty reference")
    prev = list(range(len(hyp) + 1))  # distance from the empty reference prefix
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1,              # delete r
                         cur[j - 1] + 1,           # insert h
                         prev[j - 1] + (r != h))   # match or substitute
        prev = cur
    return prev[-1] / len(ref)


if __name__ == "__main__":
    ref = "please refund order a one zero four two"
    print(round(word_error_rate(ref, "please refund order a one zero four two"), 3))
    print(round(word_error_rate(ref, "please fund order a one zero for two"), 3))
    print(round(word_error_rate(ref, "refund order one zero four two today"), 3))
```

Output from our run:

```text
0.0
0.25
0.375
```

Time O(n·m), memory O(m). The third hypothesis drops two words and adds one: 3 errors over 8 reference
words. Insertions can push the rate above 1, which surprises people the first time.

- *Follow-up:* Why is WER a poor metric for a voice agent's order IDs? (It weighs every word equally:
  "for" instead of "four" costs as much as a wrong filler word, but only one of them changes the order.
  Score the extracted fields as well.)
- **Go deeper:** §10.5.

---

## Algorithms Inside Language Models

**C14. Byte-pair encoding.** *(Medium)* · `c14_bpe.py`

Train BPE merges on a word-frequency table: repeatedly join the most frequent adjacent pair of symbols.
Then encode a new word with the learned merges.

*What the interviewer looks for:* counting pairs weighted by word frequency, a deterministic tie-break,
and applying merges in the order learned when encoding.

```python
from collections import Counter

Symbols = tuple[str, ...]


def merge(symbols: Symbols, pair: tuple[str, str]) -> Symbols:
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def train_bpe(word_counts: Counter[str], num_merges: int) -> list[tuple[str, str]]:
    """Learn merges: repeatedly join the most frequent adjacent pair (ties: smallest pair)."""
    vocab = {tuple(word): count for word, count in word_counts.items()}
    merges = []
    for _ in range(num_merges):
        pairs: Counter[tuple[str, str]] = Counter()
        for symbols, count in vocab.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += count
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        vocab = {merge(symbols, best): count for symbols, count in vocab.items()}
    return merges


def encode(word: str, merges: list[tuple[str, str]]) -> Symbols:
    symbols: Symbols = tuple(word)
    for pair in merges:  # apply in the order learned
        symbols = merge(symbols, pair)
    return symbols


if __name__ == "__main__":
    corpus = Counter({"low": 5, "lower": 2, "newest": 6, "widest": 3})
    merges = train_bpe(corpus, num_merges=6)
    print(merges)
    print(encode("lowest", merges), encode("newer", merges))
```

Output from our run:

```text
[('e', 's'), ('es', 't'), ('l', 'o'), ('lo', 'w'), ('e', 'w'), ('ew', 'est')]
('low', 'est') ('n', 'ew', 'e', 'r')
```

"est" is learned from "newest" and "widest" before "low", because its pairs are more frequent in the
table. "lowest" never occurred, yet it encodes as two known pieces. Each merge costs a pass over the
vocabulary; production trainers update pair counts incrementally instead of recounting.

- *Follow-up:* Why do real tokenizers work on bytes? (Byte-level BPE can encode any string with no unknown
  token, which matters for code, emoji and every script.)
- **Go deeper:** §2.3 · [File 04](04_LLM_Architecture_and_Inference.md), Q1.

**C15. Nucleus (top-p) sampling.** *(Medium)* · `c15_top_p.py`

Given next-token logits, apply a temperature, keep the smallest set of most likely tokens whose total
probability reaches p, renormalize, and sample.

*What the interviewer looks for:* subtracting the maximum logit before exponentiating, temperature 0 as
greedy decoding, and an injected random generator for reproducible tests.

```python
import math
import random
from collections import Counter


def nucleus(logits: dict[str, float], p: float, temperature: float = 1.0) -> dict[str, float]:
    """The smallest set of most likely tokens whose probability reaches p, renormalized."""
    if temperature <= 0:
        return {max(logits, key=logits.get): 1.0}  # greedy
    scaled = {t: v / temperature for t, v in logits.items()}
    top = max(scaled.values())
    weights = {t: math.exp(v - top) for t, v in scaled.items()}  # subtract the max: no overflow
    total = sum(weights.values())
    kept, mass = {}, 0.0
    for token, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        kept[token] = w / total
        mass += w / total
        if mass >= p:
            break
    return {t: q / mass for t, q in kept.items()}


def sample(dist: dict[str, float], rng: random.Random) -> str:
    return rng.choices(list(dist), weights=list(dist.values()))[0]


if __name__ == "__main__":
    logits = {"Paris": 5.0, "Lyon": 3.0, "Nice": 2.5, "the": 1.0, "banana": -2.0}
    for p, t in [(0.9, 1.0), (0.9, 0.5), (0.99, 1.0), (0.9, 0.0)]:
        print(p, t, {k: round(v, 3) for k, v in nucleus(logits, p, t).items()})
    rng = random.Random(0)
    dist = nucleus(logits, 0.9)
    print(Counter(sample(dist, rng) for _ in range(10_000)))
```

Output from our run:

```text
0.9 1.0 {'Paris': 0.881, 'Lyon': 0.119}
0.9 0.5 {'Paris': 1.0}
0.99 1.0 {'Paris': 0.809, 'Lyon': 0.11, 'Nice': 0.066, 'the': 0.015}
0.9 0.0 {'Paris': 1.0}
Counter({'Paris': 8852, 'Lyon': 1148})
```

At temperature 1 and p = 0.9, two tokens survive; halving the temperature sharpens the distribution until
"Paris" alone exceeds 0.9. The 10,000 draws match the renormalized probabilities: 8,852 against 8,808
expected.

- *Follow-up:* Why combine temperature and top-p at all? (Temperature reshapes the whole distribution;
  top-p cuts off the long tail of unlikely tokens, which is where incoherent continuations come from.)
- **Go deeper:** §3.5, §3.6 · [File 04](04_LLM_Architecture_and_Inference.md), Q15.

**C16. Beam search.** *(Hard)* · `c16_beam.py`

Implement beam search over a next-token function, with an end-of-sequence token and length normalization,
and show a case where it beats greedy decoding.

*What the interviewer looks for:* expanding every beam, keeping the best `width` unfinished sequences,
moving finished ones aside, and dividing by length so that short sequences are not favored.

```python
import math
from collections.abc import Callable

Seq = tuple[str, ...]


def beam_search(next_logprobs: Callable[[Seq], dict[str, float]], width: int, max_len: int,
                eos: str = "</s>", alpha: float = 1.0) -> tuple[Seq, float]:
    """Keep the `width` best partial sequences; rank finished ones by score / length**alpha."""
    beams: list[tuple[Seq, float]] = [((), 0.0)]
    finished: list[tuple[Seq, float]] = []
    for _ in range(max_len):
        candidates = [(seq + (tok,), score + lp)
                      for seq, score in beams for tok, lp in next_logprobs(seq).items()]
        candidates.sort(key=lambda c: -c[1])
        beams = []
        for seq, score in candidates:
            if seq[-1] == eos:
                finished.append((seq, score))
            elif len(beams) < width:
                beams.append((seq, score))
            if len(beams) == width:
                break
        if not beams:
            break
    pool = finished or beams
    return max(pool, key=lambda c: c[1] / len(c[0]) ** alpha)


TOY = {(): {"the": 0.5, "a": 0.4, "an": 0.1},
       ("the",): {"cat": 0.3, "dog": 0.3, "end": 0.4},
       ("a",): {"cat": 0.9, "dog": 0.1}}


def toy_model(seq: Seq) -> dict[str, float]:
    probs = TOY.get(seq, {"</s>": 1.0})
    return {tok: math.log(p) for tok, p in probs.items()}


if __name__ == "__main__":
    for width in (1, 2):
        seq, score = beam_search(toy_model, width=width, max_len=4)
        print(width, seq, round(math.exp(score), 2))
```

Output from our run:

```text
1 ('the', 'end', '</s>') 0.2
2 ('a', 'cat', '</s>') 0.36
```

Greedy decoding takes "the" (0.5) and ends with probability 0.2; a beam of two keeps "a" (0.4) alive and
finds "a cat" with 0.36. Each step costs O(width · vocabulary) scores plus a sort.

- *Follow-up:* Why do chat models rarely use beam search? (It favors bland, repetitive text in open-ended
  generation; it still helps where one correct output exists, such as translation or constrained
  decoding.)
- **Go deeper:** §3.6.

---

## Concurrency

**C17. Bounded concurrency with retries and a deadline.** *(Hard)* · `c17_bounded_retries.py`

Call an async model function for each of many items, with at most `limit` calls in flight, retries with
exponential backoff and full jitter for retryable errors, one deadline for the whole batch, and results in
input order.

*What the interviewer looks for:* a semaphore for the limit, retries inside the semaphore so a retry does
not jump the queue, `asyncio.timeout` for the deadline, a `TaskGroup` so one hard failure cancels the
rest, and an injected random generator.

```python
import asyncio
import random
from collections.abc import Awaitable, Callable


class Retryable(Exception):
    """A failure worth retrying: rate limit, overload, timeout."""


async def with_retries(call: Callable[[], Awaitable], attempts: int = 4, base: float = 0.5,
                       cap: float = 8.0, rng: random.Random | None = None):
    rng = rng or random.Random()
    for attempt in range(attempts):
        try:
            return await call()
        except Retryable:
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(rng.uniform(0, min(cap, base * 2 ** attempt)))  # full jitter


async def map_bounded(fn: Callable[[str], Awaitable], items: list[str], limit: int,
                      deadline: float, **retry) -> list:
    """Run fn over items with at most `limit` in flight, retries, and one deadline; keep order."""
    gate = asyncio.Semaphore(limit)

    async def one(item: str):
        async with gate:
            return await with_retries(lambda: fn(item), **retry)

    async with asyncio.timeout(deadline):
        async with asyncio.TaskGroup() as tg:  # one failure cancels the rest
            tasks = [tg.create_task(one(item)) for item in items]
    return [t.result() for t in tasks]


if __name__ == "__main__":
    in_flight, peak = 0, 0
    calls: dict[str, int] = {}

    async def fake_model(item: str) -> str:
        """Item qN is rate-limited on its first N % 3 calls."""
        global in_flight, peak
        calls[item] = calls.get(item, 0) + 1
        in_flight += 1
        peak = max(peak, in_flight)
        try:
            await asyncio.sleep(0.01)
            if calls[item] <= int(item[1:]) % 3:
                raise Retryable("429")
            return item.upper()
        finally:
            in_flight -= 1

    items = [f"q{i}" for i in range(10)]
    out = asyncio.run(map_bounded(fake_model, items, limit=3, deadline=5.0, base=0.01,
                                  rng=random.Random(0)))
    print(out)
    print(f"calls {sum(calls.values())} for {len(items)} items, peak in flight {peak}")
```

Output from our run:

```text
['Q0', 'Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9']
calls 19 for 10 items, peak in flight 3
```

Item qN fails on its first N mod 3 calls, so ten items take 19 calls; the peak never exceeds the limit
of 3. The default random generator is created inside the function: a `random.Random()` written as the
default value would be created once and shared by every call (PY3).

- *Follow-up:* Should a retry hold its semaphore slot while it sleeps? (Here it does, which keeps the
  total in-flight count honest towards the provider; releasing the slot while sleeping raises throughput
  but lets retries pile up behind new work. Either way, keep a retry budget.)
- **Go deeper:** §11.3, §11.12 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q106 and
  Q107.

**C18. A micro-batcher.** *(Hard)* · `c18_micro_batcher.py`

Callers submit single texts to embed; the model is much faster per text in batches. Collect requests into
batches of at most `max_size`, waiting at most `max_wait` seconds for a batch to fill, and give each
caller its own result.

*What the interviewer looks for:* a queue plus one future per request, a deadline measured from the first
item in the batch, propagating a batch failure to every caller, and skipping callers that gave up.

```python
import asyncio
from collections.abc import Awaitable, Callable


class MicroBatcher:
    """Collect single requests into batches of up to max_size, waiting at most max_wait seconds."""

    def __init__(self, process: Callable[[list], Awaitable[list]], max_size: int = 8,
                 max_wait: float = 0.01):
        self.process, self.max_size, self.max_wait = process, max_size, max_wait
        self.queue: asyncio.Queue = asyncio.Queue()

    async def submit(self, item):
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((item, future))
        return await future

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            deadline = loop.time() + self.max_wait
            while len(batch) < self.max_size and (left := deadline - loop.time()) > 0:
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), left))
                except TimeoutError:
                    break
            batch = [(item, f) for item, f in batch if not f.done()]  # skip cancelled callers
            if not batch:
                continue
            try:
                results = await self.process([item for item, _ in batch])
            except Exception as e:  # one failed batch fails its callers, not the batcher
                for _, f in batch:
                    f.set_exception(e)
                continue
            for (_, f), result in zip(batch, results, strict=True):
                f.set_result(result)


if __name__ == "__main__":
    sizes = []

    async def embed(texts: list[str]) -> list[int]:
        sizes.append(len(texts))
        await asyncio.sleep(0.005)  # one forward pass for the whole batch
        return [len(t) for t in texts]

    async def main() -> None:
        batcher = MicroBatcher(embed, max_size=8, max_wait=0.01)
        worker = asyncio.create_task(batcher.run())
        results = await asyncio.gather(*(batcher.submit("x" * i) for i in range(20)))
        worker.cancel()
        print(results)
        print("batch sizes", sizes)

    asyncio.run(main())
```

Output from our run:

```text
[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
batch sizes [8, 8, 4]
```

Twenty simultaneous requests became batches of 8, 8 and 4; the last batch waited up to 10 ms for more work
before running. `max_wait` is the latency a request may pay for throughput.

- *Follow-up:* How is this related to continuous batching in an inference server? (Both trade a little
  latency for throughput, but continuous batching admits new sequences at every decoding step of a running
  batch, which a request-level batcher cannot do.)
- **Go deeper:** §11.11 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q105.

---

## Python Questions (PY1–PY10)

**PY1. asyncio, threads or processes for an LLM service?** *(Medium)*

Model calls are network waits, so `asyncio` with async clients handles thousands of them on one thread. A
library without an async client goes to a thread with `asyncio.to_thread`. CPU-heavy work such as parsing
PDFs or tokenizing large batches goes to processes, because the global interpreter lock lets only one
thread run Python bytecode at a time; NumPy and PyTorch release it inside their own kernels. Python 3.13
added an optional free-threaded build without the lock, and 3.14 made it officially supported, but it is
not the default and not every extension supports it.

- *Follow-up:* What happens if a blocking call slips into `async def`? (It freezes the event loop and
  every request on that worker waits; in §11.3 fifty requests took 25 s, one at a time.)
- **Go deeper:** §11.3 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q96.

**PY2. What do generators give you for streaming?** *(Easy)*

A generator produces values one at a time and pauses between them, so a streaming endpoint can send each
token as it arrives without holding the whole answer. Async generators (`async def` with `yield`) do the
same inside the event loop. Their `try`/`finally` runs when the generator is closed, including when a
server closes it because the client disconnected, which is where usage is settled and the provider stream
is closed.

- *Follow-up:* Why generate inside the response generator rather than in a separate task? (A detached
  producer keeps generating after the client leaves: in §11.4 it produced all 60 tokens where the pulling
  stream stopped at 5.)
- **Go deeper:** §11.4 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q98.

**PY3. What is wrong with `def f(history=[])`?** *(Easy)*

Default values are evaluated once, when the function is defined, so every call that uses the default
shares one list, and items appended in one call appear in the next. In an LLM service this leaks one
user's conversation into another's. Use `None` and create the object inside the function. The same holds
for any mutable default, including a random generator or a client object, as in C17.

- *Follow-up:* And class attributes? (A mutable class attribute is shared by all instances in the same
  way; create per-instance state in `__init__`, or use `field(default_factory=list)` in a dataclass.)
- **Go deeper:** C17.

**PY4. A dataclass, a `TypedDict` or a Pydantic model?** *(Medium)*

A dataclass for plain internal data: typed fields, no validation, cheap. A `TypedDict` to describe the
shape of a dictionary, such as a JSON payload, for the type checker only, with no runtime checks. A
Pydantic model at boundaries, where data arrives from outside: request bodies, configuration and a model's
structured output, because it validates and converts types and can reject unknown fields. The course's
services set `extra="forbid"` on request models so that a misspelled field fails loudly.

- *Follow-up:* Why validate a model's structured output if the API enforces a schema? (Schemas check
  shape, not meaning: a valid object can still name a nonexistent order or a date in the past, so business
  rules are validated in code too.)
- **Go deeper:** §4.5, §11.2.

**PY5. How do you make code that calls several LLM providers testable?** *(Medium)*

Define a small interface, a `typing.Protocol` or an abstract base class with one method such as
`complete(messages, **options)`, and write one implementation per provider plus a fake that returns
scripted replies. The application receives an instance (dependency injection) instead of constructing a
client. Tests then run without network or cost, deterministically, including failure paths such as
timeouts and rate limits, and fallback between providers becomes a matter of trying the next instance.

- *Follow-up:* What does the fake not test? (The real provider's behavior: formats, errors and limits.
  Keep a few contract tests against the real API, run separately and rarely.)
- **Go deeper:** §11.1, §11.2, §9.4.

**PY6. How do you cancel work cleanly in asyncio?** *(Medium)*

Cancellation raises `CancelledError` inside the task at its next `await`. Let it propagate: catching and
ignoring it leaves the caller waiting. Clean up in `finally` or `async with` blocks. Use `asyncio.timeout`
for deadlines and `TaskGroup` for related tasks, so that one failure or timeout cancels the siblings.
`asyncio.shield` protects a step that must finish, such as writing a usage record, from the cancellation
of its caller.

- *Follow-up:* A client disconnects mid-stream. What is cancelled? (The response generator; the provider
  stream must be closed in its `finally`, or the provider keeps generating and billing.)
- **Go deeper:** §11.3, §11.4.

**PY7. What makes a good cache key?** *(Medium)*

A dictionary key must be hashable, which in practice means immutable: strings, numbers, tuples of them,
`frozenset`. A list or dict cannot be a key, because changing it would change its hash. For an LLM
response cache, build the key from everything that changes the answer, serialize it canonically (for
example `json.dumps(..., sort_keys=True)`), and hash that string, so that equal requests produce equal
keys regardless of dictionary order.

- *Follow-up:* What happens without `sort_keys`? (The same parameters in a different order produce a
  different key, and the cache misses for no reason.)
- **Go deeper:** §11.6, C7.

**PY8. Where do you create API clients in a web service, and why?** *(Easy)*

Once per process, in the application's startup (FastAPI's lifespan handler), with explicit timeouts and
retry settings, and closed at shutdown. A client per request opens a new connection pool and TLS handshake
every time, which adds latency and can exhaust sockets under load. Context managers (`with`, `async with`,
`contextlib.asynccontextmanager`) make the setup and teardown explicit.

- *Follow-up:* Which retry setting for the SDK client? (`max_retries=0` if your own code retries, so
  retries happen in one layer.)
- **Go deeper:** §11.2, §11.12.

**PY9. How much memory do a million floats take?** *(Easy)*

In a Python list, each float is a separate 24-byte object plus an 8-byte pointer in the list. A NumPy
array stores the raw values contiguously.

```python
import sys

import numpy as np

n = 1_000_000
values = [float(i) for i in range(n)]
as_list = sys.getsizeof(values) + sum(sys.getsizeof(v) for v in values)
print(f"list of {n:,} floats: {as_list / 1e6:.1f} MB "
      f"(each float object {sys.getsizeof(1.5)} bytes, plus an 8-byte pointer)")
for dtype in (np.float64, np.float32, np.float16):
    print(f"numpy {np.dtype(dtype).name:<8} {np.zeros(n, dtype=dtype).nbytes / 1e6:.1f} MB")
```

Output from our run:

```text
list of 1,000,000 floats: 32.4 MB (each float object 24 bytes, plus an 8-byte pointer)
numpy float64  8.0 MB
numpy float32  4.0 MB
numpy float16  2.0 MB
```

The list costs four times a float64 array and sixteen times a float16 one, before counting the time spent
following pointers. Embedding matrices belong in arrays, and float32 is the usual storage type.

- *Follow-up:* What about the embeddings of ten million chunks at 768 dimensions? (10⁷ × 768 × 4 bytes is
  about 31 GB in float32; float16 halves it, and int8 or binary quantization cuts it further, at a recall
  cost to measure.)
- **Go deeper:** §5.11, §5.13.

**PY10. A Python service is slow. How do you find out why?** *(Medium)*

Measure before changing anything. For a running service, a sampling profiler such as py-spy attaches
without a restart and shows where time goes, including in native code. For a script, `cProfile` gives
per-function totals. For memory, `tracemalloc` compares snapshots. For asyncio, debug mode logs callbacks
that block the loop for longer than 100 ms, which finds blocking calls in `async def`. Then compare with
the traces: in an LLM service, most latency is usually the model call, and profiling your own code only
helps once that is ruled out.

- *Follow-up:* The model call dominates. What do you do? (Stream, shorten prompts and outputs, cache, use
  a smaller or faster model for the step, and parallelize independent calls.)
- **Go deeper:** §11.3, §11.18 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q120.

---

## The Test Suite

These are the tests that ran against the solutions above (166 cases with the parametrized ones). Save them
as `test_code01.py` next to the solution files and run `pytest -q`. They show what interviewers mean by
"how would you test this?": edge cases (empty input, too-short text, a stored `None`), properties checked
on random inputs against a brute-force answer (C2, C5), and streaming code checked under random chunk
boundaries (C10, C11).

```python
import asyncio
import json
import math
import random
from collections import Counter

import numpy as np
import pytest

from c01_dedupe import dedupe
from c02_top_k import cosine, top_k, top_k_numpy
from c03_rrf import rrf
from c04_chunk import chunk
from c05_merge_spans import merge_spans
from c06_overlap import jaccard, leaked
from c07_ttl_cache import TTLCache
from c08_token_bucket import TokenBucket
from c09_merge_shards import merge_shards
from c10_json_stream import FirstJsonObject
from c11_stop_filter import StopFilter
from c12_waves import waves
from c13_wer import word_error_rate
from c14_bpe import encode, train_bpe
from c15_top_p import nucleus
from c16_beam import beam_search, toy_model
from c17_bounded_retries import Retryable, map_bounded, with_retries
from c18_micro_batcher import MicroBatcher


def test_dedupe():
    assert dedupe([]) == []
    assert dedupe(["a", "A ", "b", "a"]) == [0, 2]


def test_top_k_matches_sort():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(200, 16))
    q = rng.normal(size=16)
    ref = sorted(range(200), key=lambda i: -cosine(q.tolist(), m[i].tolist()))[:10]
    assert [i for i, _ in top_k(q.tolist(), m.tolist(), 10)] == ref
    assert top_k_numpy(q, m, 10).tolist() == ref
    assert top_k_numpy(q, m, 500).shape == (200,)
    assert cosine([0, 0], [1, 1]) == 0.0


def test_rrf():
    fused = dict(rrf([["a", "b"], ["b", "a", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)  # duplicate "a" counted once
    assert rrf([]) == []


def test_chunk():
    words = list("abcdefghij")
    pieces = chunk(words, 4, 1)
    assert all(a[-1] == b[0] for a, b in zip(pieces, pieces[1:]))
    assert pieces[-1][-1] == "j" and sum(len(p) for p in pieces) - 1 * (len(pieces) - 1) == 10
    assert chunk(words, 5, 0) == [words[:5], words[5:]]
    with pytest.raises(ValueError):
        chunk(words, 4, 4)


def test_merge_spans_brute_force():
    rng = random.Random(1)
    for _ in range(200):
        spans = [(s, s + rng.randint(1, 5)) for s in (rng.randint(0, 30) for _ in range(6))]
        covered = {x for s, e in spans for x in range(s, e)}
        merged = merge_spans(spans)
        assert {x for s, e in merged for x in range(s, e)} == covered
        assert all(a[1] < b[0] for a, b in zip(merged, merged[1:]))  # disjoint, not touching


def test_overlap():
    assert leaked(["short one"], ["short one"], n=13) == []  # too short for a 13-gram
    assert leaked(["a b c d e"], ["x a b c d e y"], n=5) == [0]
    assert jaccard("a b c d", "a b c d") == 1.0


def test_ttl_cache():
    now = [0.0]
    c = TTLCache(2, ttl=5, clock=lambda: now[0])
    c.put("k", None)
    assert c.get("k", "missing") is None  # a stored None is not a miss
    now[0] = 5.0
    assert c.get("k", "missing") == "missing"


def test_token_bucket():
    now = [0.0]
    b = TokenBucket(rate=10, capacity=20, clock=lambda: now[0])
    assert b.try_acquire(20) == (True, 0.0)
    ok, wait = b.try_acquire(5)
    assert not ok and wait == pytest.approx(0.5)
    now[0] = wait
    assert b.try_acquire(5)[0]
    with pytest.raises(ValueError):
        b.try_acquire(21)


def test_merge_shards():
    shards = [[(0.9, "x"), (0.1, "y")], [(0.8, "x"), (0.5, "z")], []]
    assert merge_shards(shards, k=5) == [(0.9, "x"), (0.5, "z"), (0.1, "y")]


@pytest.mark.parametrize("seed", range(50))
def test_json_any_chunking(seed):
    rng = random.Random(seed)
    obj = {"a": "x}]{[\"\\", "b": [1, {"c": None}], "d": "é"}
    text = "prefix {not json " * 0 + "Answer: " + json.dumps(obj, ensure_ascii=False) + " tail {"
    cuts = sorted(rng.sample(range(1, len(text)), 5))
    pieces = [text[i:j] for i, j in zip([0] + cuts, cuts + [len(text)])]
    finder = FirstJsonObject()
    results = [r for p in pieces if (r := finder.feed(p)) is not None]
    assert results == [obj]


@pytest.mark.parametrize("seed", range(100))
def test_stop_filter_any_chunking(seed):
    rng = random.Random(seed)
    stops = ["\nUser:", "<<END>>", "<<"]
    text = rng.choice(["Hello <b> world\nUse", "abc <<END>> def", "x\nUser: y", "a < b << c"])
    expected_cut = min([i for s in stops if (i := text.find(s)) != -1], default=len(text))
    cuts = sorted(rng.sample(range(1, len(text)), min(4, len(text) - 1)))
    pieces = [text[i:j] for i, j in zip([0] + cuts, cuts + [len(text)])]
    f = StopFilter(stops)
    out = "".join(f.feed(p) for p in pieces) + f.flush()
    assert out == text[:expected_cut]


def test_waves():
    assert waves({}) == []
    assert waves({"b": {"a"}, "c": {"a"}}) == [["a"], ["b", "c"]]
    with pytest.raises(ValueError):
        waves({"a": {"a"}})


def test_wer():
    assert word_error_rate("a b c", "a b c") == 0
    assert word_error_rate("a b", "") == 1.0
    assert word_error_rate("a", "a b c") == 2.0  # insertions can push WER above 1
    with pytest.raises(ValueError):
        word_error_rate("", "a")


def test_bpe_roundtrip():
    merges = train_bpe(Counter({"banana": 3, "bandana": 2}), 10)
    for word in ["banana", "bandana", "nab", "x"]:
        assert "".join(encode(word, merges)) == word


def test_nucleus():
    logits = {"a": 2.0, "b": 1.0, "c": 0.0}
    for p in (0.1, 0.5, 0.9, 1.0):
        d = nucleus(logits, p)
        assert math.isclose(sum(d.values()), 1.0)
    assert list(nucleus(logits, 1.0)) == ["a", "b", "c"]
    assert nucleus({"a": 1000.0, "b": 999.0}, 1.0)["a"] > 0.7  # no overflow


def test_beam_never_worse_than_greedy():
    greedy = beam_search(toy_model, 1, 4)
    for w in (2, 3, 5):
        assert beam_search(toy_model, w, 4)[1] >= greedy[1]


def test_retries_give_up_and_respect_limit():
    calls = 0

    async def always_429():
        nonlocal calls
        calls += 1
        raise Retryable

    with pytest.raises(Retryable):
        asyncio.run(with_retries(always_429, attempts=3, base=0.001))
    assert calls == 3

    async def slow(item):
        await asyncio.sleep(1)

    with pytest.raises(TimeoutError):
        asyncio.run(map_bounded(slow, ["a", "b"], limit=1, deadline=0.05))


def test_micro_batcher_failure_reaches_callers():
    async def broken(items):
        raise RuntimeError("model down")

    async def main():
        b = MicroBatcher(broken, max_size=4, max_wait=0.001)
        worker = asyncio.create_task(b.run())
        results = await asyncio.gather(b.submit(1), b.submit(2), return_exceptions=True)
        worker.cancel()
        return results

    assert all(isinstance(r, RuntimeError) for r in asyncio.run(main()))
```

---

## Self-Check

| Pattern | You are ready when you can… | Problems |
|---|---|---|
| Hashing and sets | Deduplicate and detect overlap, and say what exact hashing misses | C1, C6 |
| Heaps | Find a top k in O(n log k) and merge sorted streams lazily | C2, C9 |
| Sorting and intervals | Merge spans and fuse rankings with deterministic ties | C3, C5 |
| Sliding windows | Chunk with overlap and handle the edge cases | C4 |
| Caches and limiters | Build an LRU with expiry and a token bucket with an injected clock | C7, C8 |
| Stream parsing | Keep state across chunk boundaries | C10, C11 |
| Graphs | Topologically sort a workflow and detect a cycle | C12 |
| Dynamic programming | Write edit distance in O(m) memory | C13 |
| Model internals | Implement BPE, nucleus sampling and beam search from memory | C14–C16 |
| Concurrency | Bound concurrency with retries and a deadline; batch requests | C17, C18 |
| Python | Answer PY1–PY10 in a minute each | PY1–PY10 |
