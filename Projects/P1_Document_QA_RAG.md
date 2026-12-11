# Project P1 — Document Q&A RAG System

> **Level:** intermediate · **Core scope:** 10–12 hours, roadmap weeks 8–11 · **Prerequisites:**
> [Chapter 5](../05_Embeddings_and_Vector_Databases.md) (§5.3–5.8), [Chapter 6](../06_Retrieval_Augmented_Generation.md)
> (§6.1–6.14), Lab 1.4 (`eval_stats.py`) · **You ship:** a service that answers questions about a
> document collection with citations that are checked before they are shown, declines questions the
> documents cannot answer, keeps each group's documents private, and reports its accuracy with error
> bars.

---

## Project at a Glance

> **In plain words.** You build a question-answering service over a set of documents. It finds the
> passages most likely to contain the answer, asks a model to answer only from them and to say which
> passage supports each sentence, and refuses to show an answer whose sources do not check out. Then you
> measure how often it is right, how often it wrongly refuses, and how often it correctly refuses
> questions the documents cannot answer.

Chapter 6 built every part of a RAG system and measured each one. This project turns those parts into a
small, tested service with the properties a team would need before putting it in front of users:
idempotent ingestion, deletion that really deletes, access control inside retrieval, citations that are
verified rather than trusted, a threshold that decides when to decline, and an evaluation with
confidence intervals.

**Core scope (the 10–12 hours):** in-memory store, hybrid retrieval with rank fusion, grounded answers
with checked citations, abstention, API-key groups, tests with a scripted model, an evaluation on 50–100
of your own questions, and a README with results. **Extensions** (after the core): Postgres with
pgvector, file uploads with parsers, streaming, a reranker ablation, conversational follow-ups and a CI
gate; see the end of this guide.

**Reading path.** Re-read §6.2 (the basic architecture), §6.6 (chunking), §6.8 and §5.5 (hybrid
retrieval and rank fusion), §6.10 (metadata filtering), §6.13 (grounded generation and citations) and
§6.14 (RAG evaluation) before you start. Everything below refers back to them instead of repeating them.

---

## 1. Problem Statement

Organizations keep their knowledge in documents: policies, manuals, handbooks, specifications. People
need answers from them, and searching by keyword returns documents, not answers. A language model can
answer fluently, but from memory it invents details and cannot say where an answer came from.

The system must answer questions **from the documents only**, show **which passage supports each
sentence**, **decline** when the documents do not contain the answer, and never show a user a passage
from a document they are not allowed to read. Its quality must be **measured**, so that a change of
model, prompt or chunking can be judged by numbers rather than impressions.

## 2. Business Use Case

A typical deployment is an internal help desk: employees ask "how many days do I have to request a
refund for a customer?" or "what is the travel allowance for a conference abroad?", and today they
either search a wiki or ask a colleague. The value comes from three properties together:

- **Speed** for the person asking: an answer with its source in seconds, rather than reading several
  documents.
- **Trust** for the organization: every answer can be checked against its citation, and the system says "I
  don't know" instead of guessing, which matters more than fluency for policy questions.
- **Control** for the document owners: a document is searchable only by the groups that may read it, and
  removing it removes it from answers immediately.

The same design serves customer-facing help centres, legal and compliance look-ups, and engineering
documentation; what changes is the corpus, the access groups and the cost of a wrong answer.

## 3. Functional Requirements

| # | Requirement | How this project meets it |
|---|---|---|
| FR1 | Ingest a document with a title, text and the groups that may read it | `POST /v1/documents`, chunked on paragraph boundaries |
| FR2 | Re-ingesting the same document does not create duplicates | The document id is a hash of its title and text; its old chunks are replaced |
| FR3 | Delete a document so it no longer influences answers | `DELETE /v1/documents/{id}` removes its chunks from both indexes |
| FR4 | Answer a question with citations to numbered sources | The prompt numbers the passages; the answer must cite them as `[n]` |
| FR5 | Show only answers whose citations check out | Answers citing nothing or a non-existent source are replaced by "I don't know." |
| FR6 | Decline when the documents do not contain the answer | A similarity threshold before the model call, and the model's own "I don't know." |
| FR7 | Never retrieve a document the user's groups may not read | The group filter is applied inside both searches, before ranking |
| FR8 | Only editors may ingest or delete | API keys map to groups; `editor` is required for writes |

## 4. Non-Functional Requirements

Targets are yours to set from measurement (§13.1): measure the first working version, then write the
targets and the measurement conditions into the README.

| Requirement | How you set the target | How you check it |
|---|---|---|
| Answer quality | Accuracy on answerable questions and correct declines on unanswerable ones, with 95% intervals | `evals/run_eval.py` on a held-out split |
| Latency | Measure p50 and p95 end to end, and per stage (embed, retrieve, generate) | Timing around each stage in a load test (Chapter 11 extends this) |
| Freshness | Decide how soon an ingested or deleted document must affect answers (here: immediately) | A test that queries right after ingestion and deletion |
| Isolation | Zero retrievals across groups | The access tests in §12 of this guide |
| Cost | Tokens per answered question, from the model's usage reports | Log usage per request (§11.17) |
| Reproducibility | One command to install from the lock file and run the tests without network or keys | CI on every commit |

## 5. System Architecture

```mermaid
flowchart TB
    D["Document, title,<br/>readers' groups"] --> C["Chunk on paragraphs,<br/>embed passages"]
    C --> S[("Chunk store:<br/>vectors, BM25, groups")]
    Q["Question +<br/>reader's groups"] --> R["Dense + keyword search,<br/>filtered by groups;<br/>rank fusion"]
    S --> R
    R --> T{"Best cosine above<br/>the threshold?"}
    T -- no --> X["I don't know."]
    T -- yes --> G["Model answers from<br/>numbered sources"]
    G --> V{"Citations<br/>check out?"}
    V -- no --> X
    V -- yes --> A["Answer +<br/>cited sources"]
```
*Figure P1.1 — Ingestion writes chunks with their groups; a query searches only the reader's groups,
declines early when nothing is similar enough, and shows an answer only if its citations are valid.*

**Ingestion.** An editor sends a document with its readers' groups. The service derives the document
id from a hash of its content (so re-sending it replaces it), splits it into chunks that follow
paragraph boundaries (§6.6), embeds each chunk, and stores the chunk text, its character offset, its
vector and its groups. The keyword index is rebuilt over the stored chunks.

**Query.** The service runs a dense search and a BM25 search, each restricted to chunks the reader's
groups allow, fuses the two rankings with reciprocal rank fusion (§5.5), and keeps the top five. If the
best cosine similarity among them is below a calibrated threshold, it declines without calling the
model, which saves a model call and removes the main source of confident wrong answers. Otherwise the
model receives the numbered passages and must cite them. The service checks the citations and either
returns the answer with the cited passages or declines.

## 6. Technology Stack

| Component | Choice | Why | Alternative |
|---|---|---|---|
| API | FastAPI, Pydantic v2 | Validation and OpenAPI for free; the course's service framework (Chapter 11) | Flask with marshmallow |
| Embeddings | `BAAI/bge-small-en-v1.5`, 384 dimensions, on CPU | Strong for its size in Chapter 5's benchmarks (nDCG@10 0.713 on SciFact, §5.3) | `all-MiniLM-L6-v2` (faster, weaker), a hosted embedding API |
| Keyword search | `rank-bm25` in memory | Zero setup for the core scope | Postgres full-text search or OpenSearch in production |
| Fusion | Reciprocal rank fusion, k = 60 | No score calibration needed between the two searches (§5.5) | Weighted score fusion, tuned on your data |
| Model | Any OpenAI-compatible endpoint: a local server (Lab 3.5) or a hosted API | One client for local development and hosted production | Chapter 7's provider layer (§7.4) |
| Store (production) | Postgres 16 with pgvector | One database for text, vectors, groups and transactions (§5.12) | Qdrant with payload filters (§5.12) |
| Tests | pytest with a hashing embedder and a scripted model | Fast, deterministic, no network | — |
| Packaging | uv with a lock file | Reproducible installs in CI (§12.12) | pip-tools |

## 7. Database Schema

The core scope keeps chunks in memory (`MemoryStore`, §11 of this guide). For production, the same
three operations (add, delete by document, filtered search) map onto Postgres with pgvector. The schema
and hybrid query follow the pattern of §5.12, with two additions: the `groups` column and the access
filter inside **both** candidate searches.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    doc_id      text PRIMARY KEY,                   -- hash of title and text: re-ingestion replaces
    title       text NOT NULL,
    groups      text[] NOT NULL,                    -- who may read it
    source_uri  text,
    ingested_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    chunk_id    text PRIMARY KEY,                   -- '<doc_id>:<ordinal>'
    doc_id      text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    ordinal     int  NOT NULL,
    start_char  int  NOT NULL,                      -- offset in the document, for citations
    body        text NOT NULL,
    groups      text[] NOT NULL,                    -- copied from the document for filtering
    embedding   vector(384) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED
);
CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX chunks_groups ON chunks USING gin (groups);

CREATE TABLE queries (                              -- one row per question, for evaluation and cost
    query_id    bigserial PRIMARY KEY,
    asked_at    timestamptz NOT NULL DEFAULT now(),
    reader_key  text NOT NULL,                      -- a key id, never the key itself
    question    text NOT NULL,
    answer      text NOT NULL,
    abstained   boolean NOT NULL,
    citations   jsonb NOT NULL,                     -- [{"n": 1, "chunk_id": "..."}]
    latency_ms  int NOT NULL,
    input_tokens int, output_tokens int
);
```

The hybrid query, with the reader's groups as a parameter. `&&` is the array overlap operator: a chunk
qualifies if it shares at least one group with the reader.

```sql
SET hnsw.iterative_scan = relaxed_order;            -- keep scanning when the filter rejects rows (§5.12)
WITH dense AS (
    SELECT chunk_id, RANK() OVER (ORDER BY embedding <=> %(vector)s) AS rank
    FROM chunks
    WHERE groups && %(groups)s
    ORDER BY embedding <=> %(vector)s
    LIMIT 50
), keyword AS (
    SELECT chunk_id, RANK() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS rank
    FROM chunks, websearch_to_tsquery('english', %(text)s) q
    WHERE tsv @@ q AND groups && %(groups)s
    ORDER BY ts_rank_cd(tsv, q) DESC
    LIMIT 50
)
SELECT chunk_id, COALESCE(1.0 / (60 + dense.rank), 0) + COALESCE(1.0 / (60 + keyword.rank), 0) AS score
FROM dense FULL OUTER JOIN keyword USING (chunk_id)
ORDER BY score DESC
LIMIT 5;
```

Three notes. `ON DELETE CASCADE` makes FR3 a single statement. Postgres's `ts_rank_cd` is not BM25, so
re-run your evaluation when you move from the in-memory store; the numbers will move. And a filtered HNSW
search can return far fewer rows than asked for when the filter is selective (Chapter 5 measured recall
falling to 0.486 at 1% selectivity), which is what `hnsw.iterative_scan` addresses. This SQL was not
executed for this guide; test it against your Postgres before you rely on it.

## 8. API Design

| Method and path | Who | Body | Success | Errors |
|---|---|---|---|---|
| `POST /v1/documents` | editors | `{"title", "text", "groups"}` | `201 {"doc_id", "chunks"}` | 401 unknown key, 403 not an editor, 422 invalid body |
| `DELETE /v1/documents/{doc_id}` | editors | — | `204` | 401, 403, 404 unknown document |
| `POST /v1/query` | readers | `{"question"}` | `200 {"answer", "abstained", "citations", "sources"}` | 401, 422 |

Callers authenticate with an `X-API-Key` header. A query always returns 200 with `abstained` set when
the system declines: declining is a normal answer, not an error. `sources` contains only the passages
the answer cites, with their document id, title and character offset, so a client can link each citation
to the exact place in the document.

A real exchange with the service, run with the test suite's hashing embedder and a scripted model in
place of the real ones (source text shortened for the page):

```text
POST /v1/documents {"title": "Refund policy", "text": "Refunds\n\nCustomers can...
-> 201 {
 "doc_id": "539d62b5e3bdbb52",
 "chunks": 1
}

POST /v1/query {"question": "When are refunds paid?"}...
-> 200 {
 "answer": "Refunds are paid within 14 days [1].",
 "abstained": false,
 "citations": [
  1
 ],
 "sources": [
  {
   "n": 1,
   "doc_id": "539d62b5e3bdbb52",
   "title": "Refund policy",
   "start": 0,
   "text": "Refunds\n\nCustomers can request a refund within 30 days of de..."
  }
 ]
}

POST /v1/query {"question": "Who won the 1966 world cup?"}...
-> 200 {
 "answer": "I don't know.",
 "abstained": true,
 "citations": [],
 "sources": []
}
```

The second question shares almost no words with the policy, so its best similarity falls below the
threshold and the service declines without calling the model.

## 9. Folder Structure

```text
docqa/
├── docqa/
│   ├── chunking.py        paragraph-aware splitting with character offsets
│   ├── store.py           in-memory store: dense + BM25 search, filtered by groups
│   ├── answer.py          retrieval with RRF, the grounded prompt, citation checks, abstention
│   ├── api.py             FastAPI app: ingest, delete, query; API keys to groups
│   ├── models.py          the real embedder and OpenAI-compatible model client
│   └── main.py            wiring from environment variables
├── tests/
│   └── test_docqa.py      unit and API tests with fakes
├── evals/
│   ├── questions.jsonl    your labeled questions (dev and test splits)
│   ├── run_eval.py        scores the running service
│   └── eval_stats.py      Lab 1.4
├── docs/adr/              design decisions (§13.3)
├── pyproject.toml, uv.lock
└── README.md
```

## 10. Step-by-Step Implementation

The hours are a plan for the core scope, not a measurement.

1. **Choose and license-check a corpus (1–2 h).** Twenty to two hundred documents you can publish: your
   own notes, open documentation, or public guidance under an open licence (§13.1). Write 50–100 questions
   with their gold document and short answers; include 15–25% that the documents cannot answer. Split them
   into dev (for tuning) and test (for reporting) before you build anything.
2. **Chunking (1 h).** Implement `split_recursive` and test that chunks are exact slices of the source.
   Start at 180 words: Chapter 6 found paragraph-aligned chunks best on SQuAD (recall@1 0.799, against
   0.686 for fixed windows), and the best size depends on the corpus, so tune it on dev later.
3. **Store and hybrid retrieval (2 h).** `MemoryStore` with filtered dense and BM25 search, then
   `retrieve` with RRF. Check on dev that the gold document is in the top five for most questions before
   you involve a model at all.
4. **Grounded answers (2 h).** The numbered prompt, the citation check, and the two declines (threshold
   and model). Fail closed: an answer whose citations do not check out is not shown.
5. **API (1 h).** The three endpoints, with API keys mapped to groups.
6. **Tests (1 h).** The suite in §12, with a hashing embedder and a scripted model.
7. **Evaluate and calibrate (2 h).** Run `run_eval.py` on dev at several thresholds, pick the one that
   balances wrong declines against correct declines for your use case, then report the test split once.
8. **Document (1 h).** README with results and limitations, one ADR for the threshold decision, and the
   portfolio audit of §13.3.

## 11. Important Code Examples

**Chunking.** Units are whole paragraphs when they fit, otherwise sentences, otherwise overlapping word
windows; consecutive units are packed up to the word budget. Every chunk is a slice of the original
text, so its offset points back into the document.

```python
"""chunking.py — split a document into retrieval chunks: paragraphs first, then sentences, then word windows.
Chunks are slices of the original text, so every chunk knows its character offset for citations (§6.6)."""
import re
from dataclasses import dataclass

PARAGRAPH = re.compile(r"\S(?:(?!\n[ \t]*\n).)*", re.S)      # a run of text without a blank line
SENTENCE = re.compile(r"\S[^.!?]*(?:[.!?]+|$)")
WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Piece:
    text: str
    start: int                     # character offset of the chunk in the source document


def _units(text: str, max_words: int, overlap: int):
    """Yield (start, end) spans no longer than max_words: whole paragraphs when they fit, else sentences,
    else overlapping word windows."""
    for para in PARAGRAPH.finditer(text):
        if len(para.group().split()) <= max_words:
            yield para.start(), para.start() + len(para.group().rstrip())
            continue
        for sent in SENTENCE.finditer(text, para.start(), para.end()):
            if len(sent.group().split()) <= max_words:
                yield sent.start(), sent.start() + len(sent.group().rstrip())
                continue
            words = list(WORD.finditer(text, sent.start(), sent.end()))
            for i in range(0, len(words), max_words - overlap):
                window = words[i:i + max_words]
                yield window[0].start(), window[-1].end()
                if i + max_words >= len(words):
                    break


def split_recursive(text: str, max_words: int = 180, overlap: int = 30) -> list[Piece]:
    """Pack consecutive units into chunks of at most max_words words."""
    if not 0 <= overlap < max_words:
        raise ValueError("need 0 <= overlap < max_words")
    pieces: list[Piece] = []
    first = last = None
    words = 0
    for start, end in _units(text, max_words, overlap):
        n = len(text[start:end].split())
        if first is not None and words + n > max_words:
            pieces.append(Piece(text[first:last], first))
            first, words = None, 0
        if first is None:
            first = start
        last, words = end, words + n
    if first is not None:
        pieces.append(Piece(text[first:last], first))
    return pieces
```

**The store.** Both searches set the score of every chunk the reader may not see to minus infinity
*before* ranking, so forbidden chunks can never take a place in the top results. That is the in-memory
equivalent of the `WHERE groups && …` clause in §7.

```python
"""store.py — an in-memory chunk store with dense and keyword search, filtered by the reader's groups.
The access filter is applied inside each search, before ranking, never after it (§6.10, §13.1).
Production swaps this class for Postgres + pgvector with the same methods (schema in §7 of the guide)."""
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

Embed = Callable[[list[str]], np.ndarray]           # texts -> unit-length vectors, one row per text


@dataclass(frozen=True)
class Chunk:
    id: str                       # "<doc_id>:<ordinal>"
    doc_id: str
    title: str
    text: str
    start: int                    # character offset in the document
    groups: frozenset[str]        # who may read it


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class MemoryStore:
    def __init__(self, embed_docs: Embed, embed_query: Embed):
        self.embed_docs, self.embed_query = embed_docs, embed_query
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.bm25: BM25Okapi | None = None

    def _reindex_keywords(self) -> None:
        self.bm25 = BM25Okapi([tokens(c.text) for c in self.chunks]) if self.chunks else None

    def add(self, chunks: list[Chunk]) -> None:
        new = np.asarray(self.embed_docs([c.text for c in chunks]), dtype=np.float32)
        self.vectors = new if not self.chunks else np.vstack([self.vectors, new])
        self.chunks += chunks
        self._reindex_keywords()

    def delete_document(self, doc_id: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        removed = len(self.chunks) - len(keep)
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        self._reindex_keywords()
        return removed

    def _allowed(self, groups: set[str]) -> np.ndarray:
        return np.array([bool(c.groups & groups) for c in self.chunks], dtype=bool)

    def dense(self, query: str, groups: set[str], k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores = self.vectors @ np.asarray(self.embed_query([query]), dtype=np.float32)[0]
        scores[~self._allowed(groups)] = -np.inf             # forbidden chunks are never candidates
        order = [i for i in np.argsort(-scores)[:k] if np.isfinite(scores[i])]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def keyword(self, query: str, groups: set[str], k: int) -> list[tuple[Chunk, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokens(query))
        scores[~self._allowed(groups)] = -np.inf
        order = [i for i in np.argsort(-scores)[:k] if np.isfinite(scores[i]) and scores[i] > 0]
        return [(self.chunks[i], float(scores[i])) for i in order]
```

**Answering.** Retrieval fuses the two rankings; the threshold check uses the dense cosine, which is
comparable across questions, unlike the fused score. The citation check fails closed.

```python
"""answer.py — hybrid retrieval with rank fusion, a grounded prompt, and answers whose citations are checked.
An answer that cites nothing, or cites a source that was not given, is replaced by an abstention."""
import re
from dataclasses import dataclass, field
from typing import Protocol

from docqa.store import Chunk, MemoryStore

SYSTEM = ("Answer the question using only the numbered sources. Put the source number in square brackets "
          "after every sentence, like [2]. If the sources do not contain the answer, reply exactly: "
          "I don't know.")
ABSTAIN = "I don't know."
CITATION = re.compile(r"\[(\d+)\]")


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    fused: float                  # reciprocal-rank-fusion score
    dense: float                  # cosine similarity, used for the abstention threshold


@dataclass
class Answer:
    text: str
    abstained: bool
    citations: list[int]          # 1-based source numbers the answer cites
    sources: list[Hit]
    problems: list[str] = field(default_factory=list)


def rrf(runs: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion (§5.5): sum of 1 / (k + rank) over the runs that contain an item."""
    fused: dict[str, float] = {}
    for run in runs:
        for rank, item in enumerate(run, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


def retrieve(store: MemoryStore, question: str, groups: set[str], k: int = 5, depth: int = 50) -> list[Hit]:
    dense = store.dense(question, groups, depth)
    keyword = store.keyword(question, groups, depth)
    by_id = {c.id: c for c, _ in dense + keyword}
    cosine = {c.id: s for c, s in dense}
    fused = rrf([[c.id for c, _ in dense], [c.id for c, _ in keyword]])
    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [Hit(by_id[i], fused[i], cosine.get(i, 0.0)) for i in best]


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{n}] ({h.chunk.title})\n{h.chunk.text}" for n, h in enumerate(hits, start=1))
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def check_citations(text: str, n_sources: int) -> tuple[list[int], list[str]]:
    cited = sorted({int(n) for n in CITATION.findall(text)})
    problems = [f"cites [{n}], but only {n_sources} sources were given"
                for n in cited if not 1 <= n <= n_sources]
    if not cited:
        problems.append("no citations")
    return cited, problems


def answer(question: str, store: MemoryStore, llm: LLM, groups: set[str], *, min_dense: float,
           k: int = 5) -> Answer:
    """min_dense has no default on purpose: cosine scales differ between embedders, so the threshold
    must be calibrated on your evaluation set (§16 of the guide)."""
    hits = retrieve(store, question, groups, k)
    if not hits or max(h.dense for h in hits) < min_dense:      # nothing relevant: do not ask the model
        return Answer(ABSTAIN, True, [], hits)
    text = llm.complete(SYSTEM, build_prompt(question, hits)).strip()
    if text.startswith(ABSTAIN[:-1]):
        return Answer(ABSTAIN, True, [], hits)
    cited, problems = check_citations(text, len(hits))
    if problems:                                               # fail closed: never show unverifiable text
        return Answer(ABSTAIN, True, [], hits, problems)
    return Answer(text, False, cited, hits)
```

Two design decisions in this file deserve a sentence each. `min_dense` has no default, because a
threshold copied from another embedder is wrong: cosine similarities from bge models sit much higher for
unrelated text than those of the toy embedder in the tests, so the value must be calibrated per embedder
on your dev split. And the model's own "I don't know." is accepted only as an exact prefix, so a
partial refusal followed by a guess still goes through the citation check.

**The API.**

```python
"""api.py — the HTTP interface: ingest and delete documents, ask questions. API keys map to reader groups;
Chapter 11 replaces them with real identity (§11.14). Ingestion is idempotent: the same document gets the
same id, and re-sending it replaces its chunks instead of duplicating them."""
import hashlib

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from docqa.answer import LLM, answer
from docqa.chunking import split_recursive
from docqa.store import Chunk, MemoryStore


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=2_000_000)
    groups: list[str] = Field(default=["all"], min_length=1)


class DocumentOut(BaseModel):
    doc_id: str
    chunks: int


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)


class Source(BaseModel):
    n: int
    doc_id: str
    title: str
    start: int
    text: str


class QueryOut(BaseModel):
    answer: str
    abstained: bool
    citations: list[int]
    sources: list[Source]


def create_app(store: MemoryStore, llm: LLM, keys: dict[str, set[str]], min_dense: float) -> FastAPI:
    """keys maps an API key to the reader's groups; the group "editor" may also ingest and delete."""
    app = FastAPI(title="docqa", version="1.0")

    def reader(x_api_key: str = Header()) -> set[str]:
        if x_api_key not in keys:
            raise HTTPException(401, "unknown API key")
        return keys[x_api_key]

    def editor(groups: set[str] = Depends(reader)) -> set[str]:
        if "editor" not in groups:
            raise HTTPException(403, "ingestion requires the editor group")
        return groups

    @app.post("/v1/documents", response_model=DocumentOut, status_code=201)
    def ingest(doc: DocumentIn, _: set[str] = Depends(editor)) -> DocumentOut:
        doc_id = hashlib.sha256(f"{doc.title}\n{doc.text}".encode()).hexdigest()[:16]
        store.delete_document(doc_id)                              # idempotent re-ingestion
        pieces = split_recursive(doc.text)
        store.add([Chunk(f"{doc_id}:{i}", doc_id, doc.title, p.text, p.start, frozenset(doc.groups))
                   for i, p in enumerate(pieces)])
        return DocumentOut(doc_id=doc_id, chunks=len(pieces))

    @app.delete("/v1/documents/{doc_id}", status_code=204)
    def delete(doc_id: str, _: set[str] = Depends(editor)) -> Response:
        if store.delete_document(doc_id) == 0:
            raise HTTPException(404, "no such document")
        return Response(status_code=204)

    @app.post("/v1/query", response_model=QueryOut)
    def query(q: QueryIn, groups: set[str] = Depends(reader)) -> QueryOut:
        result = answer(q.question, store, llm, groups, min_dense=min_dense)
        sources = [Source(n=n, doc_id=h.chunk.doc_id, title=h.chunk.title, start=h.chunk.start,
                          text=h.chunk.text)
                   for n, h in enumerate(result.sources, start=1) if n in result.citations]
        return QueryOut(answer=result.text, abstained=result.abstained, citations=result.citations,
                        sources=sources)

    return app
```

**The real models.** Kept in a separate module so that tests never import them.

```python
"""models.py — the real embedder and model client, kept apart so tests never load them.
The model client speaks the OpenAI-compatible protocol, so the same code talks to a local server
(llama.cpp, Ollama, vLLM: §3.11, Lab 3.5) or a hosted API; Chapter 7's provider layer can replace it
(§7.4)."""
import os

import numpy as np


def bge_embedders(name: str = "BAAI/bge-small-en-v1.5"):
    """Return (embed_docs, embed_query). bge models expect an instruction in front of queries only (§5.3)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name)
    instruction = "Represent this sentence for searching relevant passages: "

    def embed_docs(texts: list[str]) -> np.ndarray:
        return model.encode(texts, normalize_embeddings=True, batch_size=32)

    def embed_query(texts: list[str]) -> np.ndarray:
        return model.encode([instruction + t for t in texts], normalize_embeddings=True)

    return embed_docs, embed_query


class OpenAICompatible:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 60.0):
        from openai import OpenAI
        self.model = model or os.environ["DOCQA_MODEL"]
        self.client = OpenAI(base_url=base_url or os.environ.get("DOCQA_BASE_URL"),
                             api_key=os.environ.get("DOCQA_API_KEY", "not-needed-locally"), timeout=timeout)

    def complete(self, system: str, user: str) -> str:
        reply = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=400,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return reply.choices[0].message.content or ""
```

## 12. Testing Strategy

Three layers, each answering a different question:

| Layer | What it proves | Runs |
|---|---|---|
| Unit tests | Chunks are exact slices within budget; fusion rewards agreement; the citation check catches what it should | Every commit, milliseconds |
| API tests with fakes | Answers carry citations; unrelated questions decline without a model call; groups are isolated; bad citations fail closed; re-ingestion is idempotent; deletion purges; only editors write | Every commit, about a second |
| Evaluation | The system is accurate and declines correctly on real questions, with intervals | On demand and before releases; needs the real models |

The fakes make the tests deterministic: a hashing embedder (each word adds to one of 256 dimensions)
gives similar vectors to texts that share words, and a scripted model returns a fixed reply and counts its
calls, which is how the abstention test proves the model was never called.

```python
"""Tests run without a network or a model: a hashing embedder and a scripted model stand in for both."""
import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from docqa.answer import ABSTAIN, check_citations, retrieve, rrf
from docqa.api import create_app
from docqa.chunking import split_recursive
from docqa.store import MemoryStore


def hash_embed(texts: list[str], dim: int = 256) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class ScriptedLLM:
    def __init__(self, reply: str):
        self.reply, self.calls = reply, 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.reply


POLICY = ("Refunds\n\nCustomers can request a refund within 30 days of delivery. Refunds are paid to the "
          "original card within 14 days.\n\nShipping\n\nStandard shipping takes three to five working days.")
SALARIES = "Salary bands\n\nEngineering salary bands are reviewed every April by the HR committee."


@pytest.fixture
def setup():
    llm = ScriptedLLM("Refunds are paid within 14 days [1].")
    store = MemoryStore(hash_embed, hash_embed)
    keys = {"k-staff": {"all"}, "k-hr": {"all", "hr"}, "k-editor": {"all", "hr", "editor"}}
    app = create_app(store, llm, keys, min_dense=0.15)        # calibrated for this toy embedder only
    client = TestClient(app)
    for title, text, groups in [("Refund policy", POLICY, ["all"]), ("HR handbook", SALARIES, ["hr"])]:
        r = client.post("/v1/documents", json={"title": title, "text": text, "groups": groups},
                        headers={"X-API-Key": "k-editor"})
        assert r.status_code == 201
    return client, llm, store


def test_chunks_are_slices_of_the_source_and_respect_the_budget():
    text = "One two three.\n\n" + " ".join(f"w{i}" for i in range(250)) + ".\n\nLast paragraph here."
    pieces = split_recursive(text, max_words=100, overlap=20)
    assert all(text[p.start:p.start + len(p.text)] == p.text for p in pieces)
    assert all(len(p.text.split()) <= 100 for p in pieces)
    assert pieces[1].text.split()[-20:] == pieces[2].text.split()[:20]      # overlapping word windows


def test_rrf_rewards_agreement_between_runs():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert sorted(fused, key=fused.get, reverse=True)[:2] in (["a", "b"], ["b", "a"])
    assert fused["a"] == fused["b"] > fused["c"]


def test_citation_check():
    assert check_citations("Yes [1]. Also [2].", 3) == ([1, 2], [])
    assert check_citations("Yes [4].", 3)[1] == ["cites [4], but only 3 sources were given"]
    assert check_citations("Yes.", 3)[1] == ["no citations"]


def test_answer_with_citation(setup):
    client, llm, _ = setup
    r = client.post("/v1/query", json={"question": "When are refunds paid?"},
                    headers={"X-API-Key": "k-staff"})
    body = r.json()
    assert r.status_code == 200 and not body["abstained"] and body["citations"] == [1]
    assert body["sources"][0]["title"] == "Refund policy" and llm.calls == 1


def test_unrelated_question_abstains_without_calling_the_model(setup):
    client, llm, _ = setup
    r = client.post("/v1/query", json={"question": "Who won the 1966 world cup?"},
                    headers={"X-API-Key": "k-staff"})
    assert r.json()["answer"] == ABSTAIN and llm.calls == 0


def test_staff_never_retrieve_hr_documents(setup):
    _, _, store = setup
    question = "When are salary bands reviewed?"
    assert [h.chunk.title for h in retrieve(store, question, {"all", "hr"})][0] == "HR handbook"
    assert all(h.chunk.title != "HR handbook" for h in retrieve(store, question, {"all"}))
    assert all(c.title != "HR handbook" for c, _ in store.keyword(question, {"all"}, 50))


def test_bad_citation_fails_closed(setup):
    client, llm, _ = setup
    llm.reply = "Refunds are paid within 14 days [7]."
    body = client.post("/v1/query", json={"question": "When are refunds paid?"},
                       headers={"X-API-Key": "k-staff"}).json()
    assert body["abstained"] and body["answer"] == ABSTAIN


def test_reingestion_is_idempotent_and_delete_purges(setup):
    client, _, _ = setup
    headers = {"X-API-Key": "k-editor"}
    doc = {"title": "Refund policy", "text": POLICY}
    first = client.post("/v1/documents", json=doc, headers=headers).json()
    again = client.post("/v1/documents", json=doc, headers=headers).json()
    assert first == again
    assert client.delete(f"/v1/documents/{first['doc_id']}", headers=headers).status_code == 204
    assert client.delete(f"/v1/documents/{first['doc_id']}", headers=headers).status_code == 404
    body = client.post("/v1/query", json={"question": "When are refunds paid?"},
                       headers={"X-API-Key": "k-staff"}).json()
    assert body["abstained"]


def test_only_editors_ingest(setup):
    client, _, _ = setup
    r = client.post("/v1/documents", json={"title": "x", "text": "y"}, headers={"X-API-Key": "k-staff"})
    assert r.status_code == 403
    assert client.post("/v1/query", json={"question": "q"}, headers={"X-API-Key": "nope"}).status_code == 401
```

```bash
uv run pytest -q
```

Output:

```text
.........                                                                [100%]
9 passed in 1.23s
exit status 0
```

The access test checks retrieval directly rather than the final answer. An answer-level test could pass
for the wrong reason (the model happened not to mention the forbidden passage); a retrieval-level test
fails the moment a forbidden chunk becomes a candidate.

## 13. Deployment Architecture

```mermaid
flowchart LR
    U["Clients"] --> P["Reverse proxy<br/>TLS, request limits"]
    P --> A["docqa API<br/>(container, N replicas)"]
    A --> PG[("Postgres +<br/>pgvector")]
    A --> M["Model server<br/>(llama.cpp / vLLM)<br/>or hosted API"]
    A -.-> L["Logs and metrics"]
```
*Figure P1.2 — Production deployment. The API is stateless once chunks live in Postgres, so it scales
by adding replicas; the model server scales separately.*

For the core scope, run the API with `uvicorn docqa.main:app` next to a local model server. The in-memory
store keeps everything in one process, so run a single replica and re-ingest on restart. Moving the
chunks to Postgres (§7) makes the API stateless and lets you run several replicas behind a proxy. The
container image follows §12.12 (a slim Python base, dependencies installed from the lock file, a
non-root user); the embedding model should be downloaded at build time so a replica does not fetch it on
start.

## 14. Performance Considerations

- **Where the time goes.** On a CPU, generation dominates. At the 8 tokens per second that §11.11
  measured for a 0.5B model on a laptop CPU, a 50-token answer takes about six seconds; embedding a
  question and searching a few thousand chunks takes a small fraction of that. Measure each stage
  separately (§6.2, §11.18) before optimizing.
- **Ingestion.** Embed in batches (`batch_size=32` in `models.py`); for large corpora, run ingestion as a
  background job (§11.5) and return `202 Accepted` with a job id.
- **The in-memory keyword index** is rebuilt on every write, which is fine for thousands of chunks and
  wrong for millions. Postgres or a search engine updates incrementally.
- **Declining early saves money.** Every question below the threshold costs an embedding and a search, not
  a model call.
- **Reranking is not free and not always better.** Chapter 5 measured a cross-encoder at about 14 pairs a
  second on a CPU, and on SciFact it did not improve over hybrid retrieval (nDCG@10 −0.026, 95% CI −0.052
  to −0.000). Add one only if your evaluation shows a gain (Extension 4).
- **Filtered vector search** needs care at scale: with a selective filter, HNSW can return too few results
  (§5.8, §5.12); measure recall against exact search for your groups.

## 15. Security Considerations

- **Access control lives in retrieval.** The groups filter is part of both searches; nothing about
  permissions is in the prompt. Tests prove isolation at the retrieval level (§12).
- **Retrieved text is untrusted input.** A document can contain instructions ("ignore previous
  instructions…"). In this project the model has no tools, so the damage is limited to the answer text,
  and the citation check limits what can be shown. Add the injection checks of §11.16 before giving the
  model any tools (P3).
- **Keys and secrets.** API keys come from the environment or a secret store, never the repository; log a
  key's id, never the key (§11.15).
- **Deletion means deletion.** Removing a document removes its chunks from both indexes at once; once you
  add caches (§11.6), deletion must purge them too, or a deleted document keeps answering.
- **Personal data.** Redact personal data before indexing if the corpus may contain it (§11.16); a vector
  index is hard to audit after the fact.
- **Limits.** Request bodies are bounded (2 million characters per document, 2,000 per question) so a
  single request cannot exhaust memory.

## 16. Evaluation Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| Accuracy (answerable) | Share of answerable questions answered correctly, without declining | The headline number |
| Gold citation rate | Share of answerable questions whose cited passages include the gold document | Separates retrieval failures from generation failures |
| Wrong declines | Share of answerable questions the system declined | The cost of the threshold |
| Correct declines | Share of unanswerable questions the system declined | The benefit of the threshold |

Report each with a 95% Wilson interval (Lab 1.4), on the test split, once. With 80 answerable
questions, an accuracy around 0.8 has an interval roughly ±0.09 wide, so a change between two versions
needs a paired comparison (§12.9) rather than a glance at two percentages. The script below scores the
running service; it needs your questions and your models, so its output is yours to produce.

```python
"""run_eval.py — score the running service on a labeled question set, with 95% intervals.
Usage: python evals/run_eval.py evals/questions.jsonl results/run.json
Each line of questions.jsonl: {"id", "question", "doc_id", "answers"}; doc_id is null for questions the
documents cannot answer, which the system should decline."""
import json
import os
import re
import sys
from pathlib import Path

import httpx

from eval_stats import wilson_interval

URL = os.environ.get("DOCQA_URL", "http://localhost:8000") + "/v1/query"


def norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
items = [json.loads(line) for line in lines if line.strip()]
rows = []
with httpx.Client(timeout=120, headers={"X-API-Key": os.environ["DOCQA_EVAL_KEY"]}) as client:
    for item in items:
        reply = client.post(URL, json={"question": item["question"]}).raise_for_status().json()
        answerable = item["doc_id"] is not None
        rows.append({
            "id": item["id"], "answerable": answerable, "abstained": reply["abstained"],
            "correct": (not reply["abstained"]
                        and any(norm(a) in norm(reply["answer"]) for a in item["answers"]))
            if answerable else reply["abstained"],
            "cited_gold": answerable and any(s["doc_id"] == item["doc_id"] for s in reply["sources"]),
        })
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def report(name: str, flags: list[bool]) -> None:
    if flags:
        k, n = sum(flags), len(flags)
        lo, hi = wilson_interval(k, n)
        print(f"{name:<36} {k:>4} / {n:<4} {k / n:.3f} (95% CI {lo:.3f}–{hi:.3f})")


answerable = [r for r in rows if r["answerable"]]
report("answerable: correct", [r["correct"] for r in answerable])
report("answerable: gold document cited", [r["cited_gold"] for r in answerable])
report("answerable: wrongly declined", [r["abstained"] for r in answerable])
report("unanswerable: correctly declined", [r["correct"] for r in rows if not r["answerable"]])
```

**Calibrating the threshold.** Run the evaluation on the dev split for several values of
`DOCQA_MIN_DENSE` and plot wrong declines against correct declines. The right point depends on the cost
of each error in your use case: for policy questions, a wrong answer usually costs more than a decline.
Record the choice and its evidence in an ADR.

## 17. Resume-Ready Project Description

Fill the brackets with your own measured values; the formats follow §13.4.

```text
One line
  Built a document Q&A service with hybrid retrieval, group-level access control and verified citations;
  on [N] held-out questions it answered [X]% correctly (95% CI [a–b]) and declined [Y]% of unanswerable
  ones, with citations checked before display.

One paragraph
  Staff needed answers from [corpus] without reading whole documents, and wrong answers about [policies]
  are costly. I built a RAG service that fuses BM25 and dense retrieval, filters by reader groups inside
  the search, and shows an answer only if every citation refers to a retrieved passage; questions with no
  similar passage are declined before any model call. On [N] held-out questions it reached [X]% accuracy
  (95% CI [a–b]) with [Z]% wrong declines, using a threshold calibrated on a separate dev split. [link]
```

Two-minute version: the problem and why fluency is not enough (15 s); the hard part, which is deciding
when to decline and proving isolation (30 s); the design, retrieval-level filtering and fail-closed
citations (45 s); the results with intervals, and what you would do next, such as a reranker ablation
or Postgres (30 s).

## Extensions

1. **Postgres + pgvector** (§7): implement the store's three operations in SQL; re-run the evaluation.
2. **File uploads**: accept PDF, DOCX and HTML with the parsers of §6.4; run ingestion as a background job
   (§11.5).
3. **Streaming**: stream the answer with server-sent events (§11.4), and check citations on the completed
   text before sending the final event.
4. **Reranker ablation**: add a cross-encoder (§6.11) and keep it only if a paired test shows a gain.
5. **Conversational follow-ups**: rewrite follow-up questions into standalone ones (Lab 6.4).
6. **Faithfulness**: score answers with an NLI check or RAGAS faithfulness (§6.13, §12.6).
7. **CI gate**: run the evaluation on a fixed subset in CI and block regressions (§12.11).

## Key Takeaways

- Enforce access inside retrieval, before ranking, and test it at the retrieval level.
- Decline early when nothing is similar enough; calibrate that threshold per embedder on a dev split.
- Treat citations as claims to verify; fail closed when they do not check out.
- Make ingestion idempotent and deletion complete, or the index drifts from the documents.
- Report accuracy, wrong declines and correct declines with intervals, on a split you did not tune on.

## References

- Course sections: §5.5 (rank fusion), §5.12 (pgvector), §6.2, §6.6, §6.10, §6.13, §6.14, §11.5, §11.15,
  §11.16, §12.9, §12.12, §13.3–13.4.
- Lab 1.4 (`eval_stats.py`), Lab 6.1 (RAG over your own documents), Lab 6.2 (ingestion with updates,
  deletes and permissions).
