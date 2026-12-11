# Project P2 — Enterprise Knowledge Assistant

> **Level:** intermediate · **Core scope:** 10–12 hours, roadmap week 13 · **Prerequisites:**
> [P1](P1_Document_QA_RAG.md), [Chapter 5](../05_Embeddings_and_Vector_Databases.md) (§5.5, §5.6, §5.8,
> §5.12), [Chapter 6](../06_Retrieval_Augmented_Generation.md) (§6.10, §6.11), Lab 5.5 · **You ship:** a
> retrieval and answering service on Qdrant that serves many organizations from one collection, where no
> tenant can see another's documents or be affected by them in its rankings, plus an ablation table that
> shows, with paired confidence intervals, what hybrid search and reranking add on your data.

---

## Project at a Glance

> **In plain words.** Several organizations share one search service. Each one searches and asks
> questions about its own documents, and none may see another's documents or notice that they exist. You
> build that service, then answer an engineering question with evidence: on these documents, does
> combining keyword and semantic search help, and is a reranker worth the time it adds to every query?

P1 built a question-answering service for one organization. P2 changes what is hard about it:

| | P1 | P2 |
|---|---|---|
| Store | In memory | Qdrant: in-process for tests, a server in production |
| Isolation | Groups within one organization | Tenants, and groups within each tenant |
| Document ids | A hash of the content | The caller's own ids, so a changed page replaces its old version |
| Retrieval | Hybrid, fixed | Four modes, chosen by an ablation |
| Keyword statistics | One corpus | Scoped to the caller's tenant |
| Evaluation | Answer accuracy | A retrieval ablation with paired intervals, then P1's answer metrics |

**Core scope (the 10–12 hours):** the Qdrant store with tenant and group filters, idempotent upserts and
deletion, per-tenant BM25 statistics, four retrieval modes including a cross-encoder reranker, the
ablation harness checked on a public benchmark and then run on your own labeled queries, the API and the
tests. **Extensions** (after the core): a third retriever, dedicated shards for large tenants, a reranker
score as the decline signal, fine-tuned models, a Postgres variant; see the end of this guide.

**Reading path.** Re-read §5.8 (metadata filtering and its table of multi-tenancy patterns), §5.12 (the
Qdrant listing this store grows from), §5.5–5.6 (fusion and reranking, including Chapter 5's finding that
the reranker did not help on SciFact), §6.10–6.11 (access control and reranking in a RAG pipeline) and
§11.14 (principals and tenant isolation). Lab 5.5 is the starting point for the code.

---

## 1. Problem Statement

A knowledge assistant sold to many customers, or run by a platform team for many business units, keeps
every tenant's documents in one system, because one deployment per tenant costs too much to run and to
upgrade. Sharing the system creates four obligations:

- **No tenant may see another tenant's data**, in results, in answers or in error messages.
- **No tenant's data may affect another tenant's rankings.** This one is easy to miss: keyword search
  weights words by how rare they are, and if rarity is counted over all tenants, one customer's uploads
  change another customer's results.
- **Documents change.** Connectors re-send pages under stable ids; an edited page must replace every
  chunk of its old version, an unchanged page must cost nothing, and a deleted page must disappear.
- **Architecture choices need evidence.** Hybrid search and reranking each add complexity and latency.
  Whether they pay for themselves depends on the documents and the queries, so the project measures them
  on its own data instead of assuming.

## 2. Business Use Case

A software company sells an "ask your company's documents" assistant. Each customer connects a wiki, a
document drive and a ticket system; employees ask questions; answers cite their sources. The same design
serves an internal platform that hosts each department as a tenant.

The value comes from properties a customer can verify and a vendor can defend:

- **Isolation by construction:** the tenant comes from the credential, every search carries the tenant
  filter inside the engine, and tests and a check on every evaluation query prove it.
- **Cost:** one collection serves many tenants, and re-sending an unchanged document embeds nothing.
- **Measured quality:** a table that shows what each retrieval stage adds, with intervals, is something a
  sales engineer can show a customer and an engineer can defend in a design review.
- **Latency budget:** a reranker adds the most time per query of any stage here; the ablation says whether
  it earns it.

## 3. Functional Requirements

| # | Requirement | How this project meets it |
|---|---|---|
| FR1 | Upsert a document under the caller's own id | `PUT /v1/documents/{doc_id}` returns `created`, `updated` or `unchanged` |
| FR2 | Re-sending an unchanged document does no work | A content hash in the payload; when it matches, nothing is embedded or written |
| FR3 | A changed document replaces every old chunk, even when it gets shorter | Point ids derived from (tenant, document, chunk number); a surplus tail is deleted |
| FR4 | Delete a document | `DELETE /v1/documents/{doc_id}` removes its chunks in the caller's tenant only |
| FR5 | No cross-tenant results or ranking effects | The tenant comes from the API key; a tenant filter in every search; BM25 IDF computed over the tenant's chunks |
| FR6 | Groups within a tenant | A groups filter in every search, as in P1 |
| FR7 | Metadata filters that can only narrow | Caller filters are limited to a whitelist and added to the mandatory conditions |
| FR8 | Four retrieval modes for comparison | `POST /v1/search` with `mode`: `bm25`, `dense`, `hybrid`, `hybrid+rerank` |
| FR9 | Grounded answers with checked citations | `POST /v1/ask` with P1's threshold and citation checks; the retrieval mode comes from the ablation |

## 4. Non-Functional Requirements

As in P1, set the targets from your own first measurement (§13.1) and record them in the README.

| Requirement | How you set the target | How you check it |
|---|---|---|
| Isolation | Zero results from another tenant | The tests in §12, and the check on every result list in the ablation run |
| Ranking independence | A tenant's BM25 scores do not change when another tenant writes | `test_bm25_statistics_come_from_the_callers_tenant_only` |
| Retrieval quality | nDCG@10 and Recall@20 per mode, with paired intervals against the no-rerank baseline | `kb/ablation.py` on your test split |
| Latency | p50 and p95 per mode; the reranker adds the most | The ablation's timings, then a load test (§11.3) |
| Freshness | An upsert or deletion affects the next query | Tests query right after each write |
| Fairness between tenants | One tenant's traffic cannot starve another | Per-tenant rate limits and quotas (§11.10) |

## 5. System Architecture

```mermaid
flowchart TB
    K["API key"] --> P["Principal:<br/>tenant, groups, editor"]
    P --> U["Upsert: chunk, embed,<br/>BM25 weights; ids from<br/>tenant + document + chunk"]
    U --> Q[("Qdrant collection:<br/>dense + sparse vectors,<br/>tenant index")]
    P --> S["Scope: tenant + groups<br/>+ whitelisted filters"]
    Q --> S
    S --> D["Dense search<br/>(cosine)"]
    S --> B["BM25 search<br/>(IDF from the tenant)"]
    D --> F["Reciprocal rank fusion"]
    B --> F
    F --> R["Rerank the top 20<br/>(if the ablation says so)"]
    R --> A["P1's grounded answer:<br/>threshold, citations"]
```
*Figure P2.1 — Every path starts from the principal that the API key resolves to. Writes derive point ids
from the tenant, so tenants cannot overwrite each other; reads carry the tenant and group conditions into
both searches, and keyword statistics come from the tenant's own chunks.*

**Writes.** An editor sends a document under its own id. The store hashes the title, text, groups,
metadata and an index version, and compares the hash with the one stored on the document's first chunk. If
they match, it returns `unchanged` without embedding anything. Otherwise it chunks the text (P1's
chunker), puts the title in front of each chunk as a contextual header (§6.5), computes a dense vector and
a BM25 sparse vector for each, and upserts points whose ids are derived from (tenant, document, chunk
number). Re-sending a document therefore overwrites the same points, and if the new version has fewer
chunks, the surplus tail is deleted.

**Reads.** The store builds one filter from the principal: the tenant, the reader's groups and any
whitelisted metadata conditions, all of which must hold. Both searches run with that filter inside Qdrant,
so a forbidden chunk is never a candidate (§6.10). The BM25 search also restricts its IDF statistics to
the tenant's chunks. The two rankings are fused with RRF in the service rather than inside Qdrant,
because the decision to decline (P1) needs each chunk's cosine similarity, which a fused score hides; the
cost is a second request to Qdrant, and the two can run concurrently. In `hybrid+rerank` mode a
cross-encoder re-scores the top 20 fused chunks and the rest keep their fused order.

## 6. Technology Stack

| Component | Choice | Why | Alternative |
|---|---|---|---|
| Vector store | Qdrant; server 1.19 or later in production, local mode in tests | Dense and sparse vectors, payload filters inside the search, a tenant-aware index, per-tenant IDF (§5.12) | pgvector with row-level security (Lab 5.5's design note); Weaviate or Pinecone with native tenants (§5.8) |
| Embeddings | `BAAI/bge-small-en-v1.5`, 384 dimensions | P1's model, measured in §5.3 | A larger bge model, or one fine-tuned on your domain (Lab 5.6) |
| Keyword search | BM25 as a sparse vector: term weights computed in the service, IDF added by Qdrant (`Modifier.IDF`) | One engine for both searches; IDF stays current as documents arrive (§5.12) | Postgres full-text search; OpenSearch |
| Term ids | CRC-32 of each word | No vocabulary to store or synchronize between replicas | A shared vocabulary table |
| Fusion | RRF, k = 60, in the service | No score calibration; keeps the cosine for the decline decision (§5.5) | Qdrant's server-side `RrfQuery` (§5.12), one request instead of two |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` on CPU | The model Chapter 5 measured (§5.6) | A larger or multilingual cross-encoder; a hosted rerank API |
| API, tests, packaging | FastAPI, pytest, uv | As in P1 | — |

## 7. Database Schema

Qdrant has collections rather than tables. One collection holds every tenant's chunks; each point has two
vectors and a payload.

| Field | Type | Index | Purpose |
|---|---|---|---|
| `dense` vector | 384 floats, cosine | HNSW | Semantic search |
| `bm25` sparse vector | term id → weight | Sparse index with IDF modifier | Keyword search |
| `tenant` | keyword | Keyword with `is_tenant=True` | Isolation; Qdrant stores a tenant's points together |
| `groups` | keyword list | Keyword | Access within the tenant |
| `doc_id` | keyword | Keyword | Upserts and deletion |
| `chunk`, `chunks` | integer | Integer on `chunk` | Deleting a surplus tail; the chunk count of the stored version |
| `hash` | keyword | — | Skipping unchanged documents |
| `title`, `text`, `start` | text, integer | — | Display and citations |
| `department`, `doc_type` | keyword | Keyword | Caller filters (the whitelist) |

The point id is a UUID version 5 computed from `["tenant", "doc_id", chunk]` written as JSON, so the
same chunk of the same document always lands on the same point, and two tenants using the same document
id never collide. Serializing the triple as JSON rather than joining it with a separator avoids ambiguity:
tenant `a/b` with document `c` and tenant `a` with document `b/c` get different ids.

Payload indexes do nothing in local mode (the client prints a warning, which the test configuration
silences), but a server uses them to plan filtered searches, and the multitenancy documentation asks
for an index on any field used in the per-tenant IDF filter. This
schema is the "shared index, tenant filter" row of §5.8's table. When one tenant grows much larger than
the rest, or must live in its own region, move it to a dedicated shard or collection (Extension 2).

## 8. API Design

| Method and path | Who | Body | Success | Errors |
|---|---|---|---|---|
| `PUT /v1/documents/{doc_id}` | editors | `{"title", "text", "groups", "meta"}` | `200 {"doc_id", "status", "chunks"}` | 401, 403, 422 (invalid body or unknown metadata field) |
| `DELETE /v1/documents/{doc_id}` | editors | — | `204` | 401, 403, 404 |
| `POST /v1/search` | readers | `{"query", "mode", "filters", "k"}` | `200 {"results": [...]}` | 401, 422 (unknown filter field, or reranking not configured) |
| `POST /v1/ask` | readers | `{"question", "filters"}` | `200 {"answer", "abstained", "citations", "sources"}` | 401, 422 |

`PUT` fits the write because the caller names the resource and repeating the request has the same effect
as sending it once. The tenant appears nowhere in a request: it comes from the `X-API-Key` header's
principal. `/v1/search` exists for debugging and for the ablation; you may restrict it to editors in
production.

A real session with the service, run in-process with the test suite's hashing embedder and a scripted
model (long lines wrapped for the page):

```text
acme-editor   PUT /v1/documents/refunds {"title": "Refund policy"}
              -> 200 {"doc_id": "refunds", "status": "created", "chunks": 1}
acme-editor   PUT /v1/documents/refunds {"title": "Refund policy"}
              -> 200 {"doc_id": "refunds", "status": "unchanged", "chunks": 1}
globex-editor PUT /v1/documents/refunds {"title": "Refund policy"}
              -> 200 {"doc_id": "refunds", "status": "created", "chunks": 1}
acme-editor   PUT /v1/documents/salaries {"title": "Salary bands"}
              -> 200 {"doc_id": "salaries", "status": "created", "chunks": 1}
acme-staff    POST /v1/search {"query": "salary bands", "filters": {"department": "hr"}}
              -> 200 {"results": []}
acme-staff    POST /v1/search {"query": "salary bands", "filters": {"tenant": "globex"}}
              -> 422 {"detail": "cannot filter on ['tenant']"}
acme-staff    POST /v1/ask {"question": "When are refunds paid?"}
              -> 200 {"answer": "Refunds are paid within 14 days [1].", "abstained": false, "citations":
                 [1], "sources": [{"n": 1, "doc_id": "refunds", "title": "Refund policy", "start": 0}]}
```

Three things to notice. The second `PUT` did no work. `globex` created its own `refunds` document under
the same id without touching `acme`'s. And the staff key's search for salary bands returned nothing, not
an error: the HR document exists, but the staff principal's groups do not include `hr`, and the response
must not reveal that it exists.

## 9. Folder Structure

```text
kb/
├── kb/
│   ├── chunking.py        P1's chunker, unchanged
│   ├── sparse.py          BM25 document weights as a sparse vector; CRC-32 term ids
│   ├── store.py           Qdrant store: upsert, delete, tenant and group scope, dense and BM25 search
│   ├── retrieve.py        the four modes, RRF, the reranking stage
│   ├── answer.py          P1's grounded answering, taking hits instead of retrieving them
│   ├── ablation.py        metrics, the run loop and the report
│   ├── eval_stats.py      Lab 1.4, unchanged
│   ├── api.py             FastAPI app: principals, documents, search, ask
│   ├── models.py          bge embedders, the cross-encoder, the OpenAI-compatible client
│   └── main.py            wiring from environment variables
├── tests/test_kb.py       isolation, idempotency, deletion, IDF scope, reranking, metrics, API
├── evals/
│   ├── ablation_scifact.py   the harness on a public benchmark (§16)
│   ├── queries.jsonl         your labeled queries per tenant, dev and test splits
│   └── run_ablation.py       the harness on your data, same report
├── docs/adr/              the retrieval-mode decision, with the ablation table
├── pyproject.toml, uv.lock
└── README.md
```

## 10. Step-by-Step Implementation

The hours are a plan for the core scope, not a measurement.

1. **Labeled queries (2 h).** Pick two corpora you can publish and treat them as two tenants (for
   example, your own notes and an open-licensed documentation set, §13.1). Write 50–100 queries for the
   tenant you will evaluate, each with its relevant document ids, graded 2 or 1 if you can. Split them
   into dev and test before building anything, as in P1.
2. **The store (2 h).** Start from Lab 5.5: the collection with both vectors, the payload indexes, the
   upsert with derived ids and the content hash, deletion, and `scope()`.
3. **Per-tenant statistics (0.5 h).** Add the IDF corpus filter and the test that proves another tenant's
   writes leave your scores unchanged.
4. **Retrieval modes (1.5 h).** `search()` with BM25, dense, RRF and the reranking stage; the reranker
   behind a protocol so tests use a fake.
5. **The ablation harness (1.5 h, plus about an hour of runtime on a CPU; ours took 56 minutes).**
   `kb/ablation.py`, then `evals/ablation_scifact.py` to check the harness on a benchmark whose behaviour
   Chapter 5 already measured (§16).
6. **API and tests (2 h).** The four endpoints and the suite in §12.
7. **Your ablation (1 h).** Run the harness on your dev split, choose the mode for `/v1/ask`, then report
   the test split once. Write the choice and the table into an ADR.
8. **Document (1 h).** README with the ablation table, the isolation guarantees and how they are tested,
   and the portfolio audit of §13.3.

## 11. Important Code Examples

**BM25 as a sparse vector.** BM25's score for a document is a sum over query words of IDF × a saturated
term frequency. The second factor depends only on the document, so it is computed once at ingestion and
stored as the sparse vector's values; Qdrant multiplies in the IDF at query time (§5.12). The average
document length in the normalization is fixed from a sample of your corpus, because recomputing it as the
collection grows would mean re-encoding every chunk.

```python
"""sparse.py — BM25 as a sparse vector (§5.12): the document part is computed here, and Qdrant adds the IDF
at query time (Modifier.IDF). Term ids are CRC-32 hashes of the words, so there is no vocabulary to store,
grow or keep in step between replicas."""
import re
import zlib
from collections import Counter

from qdrant_client import models

K1, B = 1.2, 0.75


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def term_id(word: str) -> int:
    return zlib.crc32(word.encode())              # stable across processes, unlike Python's hash()


def document_vector(text: str, avg_len: float) -> models.SparseVector:
    """Saturated, length-normalized term frequency: the part of BM25 that depends only on the document.
    avg_len is fixed from a sample of your corpus; recomputing it would mean re-encoding every chunk."""
    tokens = words(text)
    norm = K1 * (1 - B + B * len(tokens) / avg_len)
    counts = Counter(term_id(w) for w in tokens)
    ids = sorted(counts)
    return models.SparseVector(indices=ids, values=[counts[i] * (K1 + 1) / (counts[i] + norm) for i in ids])


def query_vector(text: str) -> models.SparseVector:
    ids = sorted({term_id(w) for w in words(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))
```

**The store.** Three details carry the isolation and idempotency guarantees: `point_id` includes the
tenant; `scope()` always starts from the principal's tenant and groups and accepts only whitelisted
fields; and `keyword()` passes the tenant as the IDF corpus. The constructor refuses a whitelist that
names a reserved field, since `**meta` would otherwise let a caller overwrite `tenant` in the payload.

```python
"""store.py — a multi-tenant chunk store on Qdrant. Each chunk has a dense vector and a BM25 sparse vector;
every search is restricted to the caller's tenant and groups inside the engine; ingestion is idempotent
because point ids are derived from (tenant, document, chunk number). The same code runs against a Qdrant
server (QdrantClient(url=...)) and in-process (QdrantClient(":memory:")) for tests."""
import hashlib
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from kb.chunking import split_recursive
from kb.sparse import document_vector, query_vector

Embed = Callable[[list[str]], np.ndarray]          # texts -> unit-length vectors, one row per text
NAMESPACE = uuid.UUID("6f1c0a3e-2b4d-4c8e-9a51-0d7e3f2b9c11")     # any fixed UUID: ids must never change
RESERVED = {"tenant", "groups", "doc_id", "chunk", "chunks", "hash", "title", "text", "start"}


@dataclass(frozen=True)
class Principal:
    """Who is asking. Derived from the API key, never from the request body (Lab 5.5)."""
    tenant: str
    groups: frozenset[str]
    editor: bool = False


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    start: int                    # character offset in the document, for citations

    @property
    def context(self) -> str:     # what is embedded, indexed and reranked: a contextual header (§6.5)
        return f"{self.title}\n{self.text}"


class QdrantStore:
    def __init__(self, client: QdrantClient, embed_docs: Embed, embed_query: Embed, dim: int, *,
                 collection: str = "chunks", filterable: tuple[str, ...] = ("department", "doc_type"),
                 avg_len: float = 150.0, tenant_idf: bool = True, index_version: str = "v1"):
        """filterable: the only metadata fields a caller may filter on. index_version: change it when the
        embedder or the chunking changes, so that re-ingesting a document re-embeds it."""
        if reserved := set(filterable) & RESERVED:
            raise ValueError(f"{sorted(reserved)} cannot be caller-supplied metadata")
        self.client, self.collection, self.filterable = client, collection, filterable
        self.embed_docs, self.embed_query = embed_docs, embed_query
        self.avg_len, self.tenant_idf, self.index_version = avg_len, tenant_idf, index_version
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
            client.create_payload_index(collection, "tenant", models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD, is_tenant=True))      # co-locates a tenant's points
            for field in ("groups", "doc_id", *filterable):
                client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)
            client.create_payload_index(collection, "chunk", models.PayloadSchemaType.INTEGER)

    # ---- writes -------------------------------------------------------------------------------------
    @staticmethod
    def point_id(tenant: str, doc_id: str, chunk: int) -> str:
        return str(uuid.uuid5(NAMESPACE, json.dumps([tenant, doc_id, chunk])))   # JSON: no ambiguous joins

    def upsert(self, tenant: str, doc_id: str, title: str, text: str, groups: set[str],
               meta: dict[str, str]) -> tuple[str, int]:
        """Returns ("created" | "updated" | "unchanged", number of chunks)."""
        if unknown := set(meta) - set(self.filterable):
            raise ValueError(f"unknown metadata fields: {sorted(unknown)}")
        digest = hashlib.sha256(json.dumps(
            [title, text, sorted(groups), meta, self.index_version], sort_keys=True).encode()).hexdigest()
        old = self.client.retrieve(self.collection, [self.point_id(tenant, doc_id, 0)],
                                   with_payload=["hash", "chunks"])
        if old and old[0].payload["hash"] == digest:
            return "unchanged", old[0].payload["chunks"]                  # nothing embedded, nothing written
        pieces = split_recursive(text)
        contexts = [Chunk("", doc_id, title, p.text, p.start).context for p in pieces]
        dense = self.embed_docs(contexts)
        self.client.upsert(self.collection, [models.PointStruct(
            id=self.point_id(tenant, doc_id, i),
            vector={"dense": dense[i].tolist(), "bm25": document_vector(contexts[i], self.avg_len)},
            payload={"tenant": tenant, "doc_id": doc_id, "chunk": i, "chunks": len(pieces), "hash": digest,
                     "title": title, "text": p.text, "start": p.start, "groups": sorted(groups), **meta})
            for i, p in enumerate(pieces)])
        if old and old[0].payload["chunks"] > len(pieces):                # a shorter version leaves no tail
            self._delete(tenant, doc_id, first_chunk=len(pieces))
        return ("updated" if old else "created"), len(pieces)

    def delete(self, tenant: str, doc_id: str) -> int:
        return self._delete(tenant, doc_id, first_chunk=0)

    def _delete(self, tenant: str, doc_id: str, first_chunk: int) -> int:
        selector = models.Filter(must=[
            _equals("tenant", tenant), _equals("doc_id", doc_id),
            models.FieldCondition(key="chunk", range=models.Range(gte=first_chunk))])
        n = self.client.count(self.collection, count_filter=selector, exact=True).count
        if n:
            self.client.delete(self.collection, models.FilterSelector(filter=selector))
        return n

    def count(self, tenant: str, doc_id: str | None = None) -> int:
        must = [_equals("tenant", tenant)] + ([_equals("doc_id", doc_id)] if doc_id else [])
        return self.client.count(self.collection, count_filter=models.Filter(must=must), exact=True).count

    # ---- reads --------------------------------------------------------------------------------------
    def scope(self, who: Principal, filters: dict[str, str]) -> models.Filter:
        """The tenant and group conditions are always present; caller filters can only narrow further."""
        if unknown := set(filters) - set(self.filterable):
            raise ValueError(f"cannot filter on {sorted(unknown)}")
        return models.Filter(must=[
            _equals("tenant", who.tenant),
            models.FieldCondition(key="groups", match=models.MatchAny(any=sorted(who.groups))),
            *(_equals(field, value) for field, value in sorted(filters.items()))])

    def dense(self, who: Principal, query: str, k: int,
              filters: dict[str, str]) -> list[tuple[Chunk, float]]:
        vector = self.embed_query([query])[0].tolist()
        result = self.client.query_points(self.collection, query=vector, using="dense", limit=k,
                                          query_filter=self.scope(who, filters), with_payload=True)
        return [(_chunk(p), p.score) for p in result.points]

    def keyword(self, who: Principal, query: str, k: int,
                filters: dict[str, str]) -> list[tuple[Chunk, float]]:
        vector = query_vector(query)
        if not vector.indices:
            return []
        # IDF from the tenant's own chunks: by default Qdrant counts every point in the shard, so other
        # tenants' documents would change this tenant's rankings (and hint at what those documents contain).
        params = models.SearchParams(idf=models.IdfCorpusParams(
            corpus=models.Filter(must=[_equals("tenant", who.tenant)]))) if self.tenant_idf else None
        result = self.client.query_points(self.collection, query=vector, using="bm25", limit=k,
                                          query_filter=self.scope(who, filters), search_params=params,
                                          with_payload=True)
        return [(_chunk(p), p.score) for p in result.points]


def _equals(field: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


def _chunk(point: models.ScoredPoint) -> Chunk:
    p = point.payload
    return Chunk(f"{p['doc_id']}:{p['chunk']}", p["doc_id"], p["title"], p["text"], p["start"])
```

Why the IDF scope matters: by default Qdrant computes IDF "over all data in the shard being queried",
and since version 1.19 the `idf` search parameter can narrow those statistics to a filter (see the
References). A quick check in local mode, with one tenant holding two short notes and another adding
twenty documents that use the query word: the first tenant's BM25 score for that word fell from 0.693 to
0.067 when the statistics were shared, and stayed at 0.693 when they were scoped. Shared statistics also
leak a little information, since a tenant can probe how common a word is in other tenants' documents.

**Retrieval modes.**

```python
"""retrieve.py — the four retrieval modes the ablation compares, behind the one function the API also calls.
Fusion runs here rather than inside Qdrant, because the decision to decline needs each chunk's cosine
similarity, which a fused score hides (§5.12 shows the one-request server-side version)."""
from dataclasses import dataclass, replace
from typing import Protocol

from kb.store import Chunk, Principal, QdrantStore

MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float                  # from the stage that ordered it: BM25, cosine, RRF or the reranker
    dense: float                  # cosine similarity if the dense search found the chunk, else 0.0


def rrf(runs: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion (§5.5): sum of 1 / (k + rank) over the runs that contain an item."""
    fused: dict[str, float] = {}
    for run in runs:
        for rank, item in enumerate(run, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


def search(store: QdrantStore, who: Principal, query: str, mode: str = "hybrid", *, k: int = 10,
           depth: int = 50, filters: dict[str, str] | None = None, reranker: Reranker | None = None,
           rerank_depth: int = 20) -> list[Hit]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "hybrid+rerank" and reranker is None:
        raise ValueError("hybrid+rerank needs a reranker")
    filters = filters or {}
    dense = store.dense(who, query, depth, filters) if mode != "bm25" else []
    keyword = store.keyword(who, query, depth, filters) if mode != "dense" else []
    if mode == "dense":
        hits = [Hit(c, s, s) for c, s in dense]
    elif mode == "bm25":
        hits = [Hit(c, s, 0.0) for c, s in keyword]
    else:
        chunks = {c.id: c for c, _ in dense + keyword}
        cosine = {c.id: s for c, s in dense}
        fused = rrf([[c.id for c, _ in dense], [c.id for c, _ in keyword]])
        order = sorted(fused, key=fused.get, reverse=True)
        hits = [Hit(chunks[i], fused[i], cosine.get(i, 0.0)) for i in order]
    if mode == "hybrid+rerank":                       # re-score the head; the tail keeps its fused order
        head, tail = hits[:rerank_depth], hits[rerank_depth:]
        scores = reranker.score(query, [h.chunk.context for h in head])
        head = [replace(h, score=float(s)) for h, s in sorted(zip(head, scores), key=lambda p: -p[1])]
        hits = head + tail
    return hits[:k]
```

**The ablation.** A system is any function from a query to ranked chunks, so the harness can compare
modes, stores, models or settings without changing. Relevance is judged per document, so each chunk
ranking is collapsed to documents first, each at the rank of its best chunk.

```python
"""ablation.py — compare retrieval systems on labeled queries: nDCG@10 and recall per query, latency, and a
paired bootstrap of each system against a baseline (Lab 1.4), with the queries each one helped and hurt."""
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from kb.eval_stats import bootstrap_ci, paired_bootstrap_diff
from kb.retrieve import Hit

System = Callable[[str], list[Hit]]               # query text -> ranked chunks


def documents(hits: list[Hit]) -> list[str]:
    """Collapse a chunk ranking into a document ranking: each document at the rank of its best chunk."""
    return list(dict.fromkeys(h.chunk.doc_id for h in hits))


def ndcg_at_k(ranking: list[str], relevant: dict[str, int], k: int = 10) -> float:
    dcg = sum(relevant.get(doc, 0) / math.log2(rank + 2) for rank, doc in enumerate(ranking[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return dcg / sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))


def recall_at_k(ranking: list[str], relevant: dict[str, int], k: int) -> float:
    return sum(doc in relevant for doc in ranking[:k]) / len(relevant)


@dataclass
class Result:
    ndcg: np.ndarray              # one value per query, in a fixed query order
    recall: np.ndarray
    seconds: np.ndarray


def run(systems: dict[str, System], queries: dict[str, str], qrels: dict[str, dict[str, int]], *,
        k: int = 10, recall_k: int = 20) -> dict[str, Result]:
    results = {}
    for name, system in systems.items():
        ndcg, recall, seconds = [], [], []
        for qid, text in queries.items():
            start = time.perf_counter()
            ranking = documents(system(text))
            seconds.append(time.perf_counter() - start)
            ndcg.append(ndcg_at_k(ranking, qrels[qid], k))
            recall.append(recall_at_k(ranking, qrels[qid], recall_k))
        results[name] = Result(np.array(ndcg), np.array(recall), np.array(seconds))
    return results


def report(results: dict[str, Result], baseline: str, k: int = 10, recall_k: int = 20) -> str:
    base = results[baseline].ndcg
    lines = [f"{'system':<18}{f'nDCG@{k} (95% CI)':<22}{f'R@{recall_k}':>6}  {'change vs ' + baseline:<26}"
             f"{'better':>7}{'worse':>6}{'p50 ms':>8}"]
    for name, r in results.items():
        mean, lo, hi = bootstrap_ci(r.ndcg)
        if name == baseline:
            change = "(baseline)"
        else:
            diff, dlo, dhi, _ = paired_bootstrap_diff(base, r.ndcg)
            change = f"{diff:+.3f} ({dlo:+.3f} to {dhi:+.3f})"
        interval = f"{mean:.3f} ({lo:.3f}-{hi:.3f})"
        lines.append(f"{name:<18}{interval:<22}{r.recall.mean():>6.3f}  {change:<26}"
                     f"{int((r.ndcg > base).sum()):>7}{int((r.ndcg < base).sum()):>6}"
                     f"{1000 * np.median(r.seconds):>8.0f}")
    return "\n".join(lines)
```

**The API.**

```python
"""api.py — the HTTP interface. An API key identifies a principal (tenant, groups, editor or not); the
tenant always comes from the key, never from the request. Documents carry the caller's own ids, so a
connector can re-send a changed page under the same id and the old version is replaced."""
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Response
from pydantic import BaseModel, Field

from kb.answer import LLM, answer
from kb.retrieve import Reranker, search
from kb.store import Principal, QdrantStore

DocId = Path(pattern=r"^[\w.:-]{1,200}$")


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=2_000_000)
    groups: list[str] = Field(min_length=1, max_length=50)
    meta: dict[str, str] = {}


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    mode: Literal["bm25", "dense", "hybrid", "hybrid+rerank"] = "hybrid"
    filters: dict[str, str] = {}
    k: int = Field(default=10, ge=1, le=50)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    filters: dict[str, str] = {}


def create_app(store: QdrantStore, llm: LLM, keys: dict[str, Principal], *, min_dense: float,
               ask_mode: str = "hybrid", reranker: Reranker | None = None) -> FastAPI:
    """ask_mode is the retrieval mode /v1/ask uses: choose it from your ablation, not by default."""
    app = FastAPI(title="kb", version="1.0")

    def principal(x_api_key: str = Header()) -> Principal:
        if x_api_key not in keys:
            raise HTTPException(401, "unknown API key")
        return keys[x_api_key]

    def editor(who: Principal = Depends(principal)) -> Principal:
        if not who.editor:
            raise HTTPException(403, "writing documents requires an editor key")
        return who

    @app.put("/v1/documents/{doc_id}")
    def put_document(doc: DocumentIn, doc_id: str = DocId, who: Principal = Depends(editor)) -> dict:
        try:
            status, chunks = store.upsert(who.tenant, doc_id, doc.title, doc.text, set(doc.groups), doc.meta)
        except ValueError as e:
            raise HTTPException(422, str(e))
        return {"doc_id": doc_id, "status": status, "chunks": chunks}

    @app.delete("/v1/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str = DocId, who: Principal = Depends(editor)) -> Response:
        if store.delete(who.tenant, doc_id) == 0:
            raise HTTPException(404, "no such document")
        return Response(status_code=204)

    @app.post("/v1/search")
    def search_chunks(q: SearchIn, who: Principal = Depends(principal)) -> dict:
        try:
            hits = search(store, who, q.query, q.mode, k=q.k, filters=q.filters, reranker=reranker)
        except ValueError as e:
            raise HTTPException(422, str(e))
        return {"results": [{"doc_id": h.chunk.doc_id, "title": h.chunk.title, "start": h.chunk.start,
                             "text": h.chunk.text, "score": round(h.score, 4)} for h in hits]}

    @app.post("/v1/ask")
    def ask(q: AskIn, who: Principal = Depends(principal)) -> dict:
        try:
            hits = search(store, who, q.question, ask_mode, k=5, filters=q.filters, reranker=reranker)
        except ValueError as e:
            raise HTTPException(422, str(e))
        result = answer(q.question, hits, llm, min_dense=min_dense)
        return {"answer": result.text, "abstained": result.abstained, "citations": result.citations,
                "sources": [{"n": n, "doc_id": h.chunk.doc_id, "title": h.chunk.title,
                             "start": h.chunk.start}
                            for n, h in enumerate(result.sources, start=1) if n in result.citations]}

    return app
```

`answer.py` is P1's with one change, so it is not repeated: `answer()` receives the hits from `search()`
instead of calling retrieval itself. `models.py` adds a `CrossEncoderReranker` whose `score()` calls
`CrossEncoder.predict` on (query, passage) pairs, next to P1's embedder and model client.

## 12. Testing Strategy

| Layer | What it proves | Runs |
|---|---|---|
| Store and retrieval tests | Tenant and group isolation in all four modes; filters only narrow; unchanged documents are not embedded again; a shorter version leaves no old chunks; deletion stays inside one tenant; BM25 scores ignore other tenants; reranking reorders only the head | Every commit, a few seconds |
| Metric tests | nDCG, recall and the collapse from chunks to documents give known values on hand-built rankings | Every commit |
| API tests | Answers cite sources and unrelated questions decline without a model call; only editors write; the tenant cannot be set through metadata or filters | Every commit |
| Ablation | The modes compared on labeled queries, with intervals | On demand and before changing the retrieval mode; needs the real models |

Qdrant's local mode (`QdrantClient(":memory:")`) runs the same client calls in-process, so these tests
exercise the real filter, sparse-vector and IDF code paths without a server. Run the suite once against a
real server too, in CI with a Qdrant container, because local mode ignores payload indexes and may differ
from the server in other details.

```python
"""Tests run in-process: Qdrant's local mode, a hashing embedder and fake models; no network, no server."""
import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from kb.ablation import documents, ndcg_at_k, recall_at_k, report, run
from kb.answer import ABSTAIN
from kb.api import create_app
from kb.retrieve import MODES, Hit, search
from kb.store import Chunk, Principal, QdrantStore


def hash_embed(texts: list[str], dim: int = 256) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class CountingEmbedder:
    def __init__(self):
        self.texts = 0

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.texts += len(texts)
        return hash_embed(texts)


class ScriptedLLM:
    def __init__(self, reply: str):
        self.reply, self.calls = reply, 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.reply


class ReverseReranker:
    """Gives higher scores to later passages, so reranking visibly reverses the head."""
    def __init__(self):
        self.calls: list[int] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append(len(texts))
        return [float(i) for i in range(len(texts))]


POLICY = ("Refunds\n\nCustomers can request a refund within 30 days of delivery. Refunds are paid to the "
          "original card within 14 days.\n\nShipping\n\nStandard shipping takes three to five working days.")
SALARIES = "Salary bands\n\nEngineering salary bands are reviewed every April by the HR committee."
STAFF_A = Principal("acme", frozenset({"all"}))
HR_A = Principal("acme", frozenset({"all", "hr"}))
STAFF_B = Principal("globex", frozenset({"all"}))


@pytest.fixture
def store():
    s = QdrantStore(QdrantClient(":memory:"), CountingEmbedder(), hash_embed, dim=256)
    for tenant in ("acme", "globex"):                      # the same document id in two tenants
        s.upsert(tenant, "refunds", f"{tenant} refund policy", POLICY, {"all"}, {"department": "finance"})
    s.upsert("acme", "salaries", "HR handbook", SALARIES, {"hr"}, {"department": "hr"})
    return s


@pytest.fixture
def api(store):
    llm = ScriptedLLM("Refunds are paid within 14 days [1].")
    keys = {"k-staff": STAFF_A, "k-globex": STAFF_B,
            "k-editor": Principal("acme", frozenset({"all"}), editor=True)}
    return TestClient(create_app(store, llm, keys, min_dense=0.15)), llm   # threshold for this toy embedder


@pytest.mark.parametrize("mode", MODES)
def test_tenant_and_groups_hold_in_every_mode(store, mode):
    def titles(who: Principal, query: str) -> set[str]:
        return {h.chunk.title for h in search(store, who, query, mode, reranker=ReverseReranker())}

    assert titles(STAFF_B, "refund policy salary bands") == {"globex refund policy"}
    assert titles(STAFF_A, "When are salary bands reviewed?") <= {"acme refund policy"}
    assert "HR handbook" in titles(HR_A, "When are salary bands reviewed?")


def test_caller_filters_narrow_but_cannot_reach_reserved_fields(store):
    hits = search(store, HR_A, "policy handbook", "hybrid", filters={"department": "hr"})
    assert {h.chunk.doc_id for h in hits} == {"salaries"}
    with pytest.raises(ValueError):
        search(store, STAFF_A, "refunds", filters={"tenant": "globex"})
    with pytest.raises(ValueError):
        store.upsert("acme", "x", "X", "text", {"all"}, {"tenant": "globex"})
    with pytest.raises(ValueError):
        QdrantStore(QdrantClient(":memory:"), hash_embed, hash_embed, dim=256, filterable=("groups",))


def test_unchanged_document_is_not_embedded_again(store):
    before = store.embed_docs.texts
    assert store.upsert("acme", "refunds", "acme refund policy", POLICY, {"all"},
                        {"department": "finance"}) == ("unchanged", 1)
    assert store.embed_docs.texts == before
    assert store.upsert("acme", "refunds", "acme refund policy", POLICY, {"all", "partners"},
                        {"department": "finance"}) == ("updated", 1)           # new readers: new version


def test_shorter_version_replaces_every_old_chunk(store):
    long = "\n\n".join(f"Section {i}. " + " ".join(f"w{i}x{j}" for j in range(150)) for i in range(4))
    assert store.upsert("acme", "manual", "Manual", long, {"all"}, {}) == ("created", 4)
    short = "Section 0 only, now short."
    assert store.upsert("acme", "manual", "Manual", short, {"all"}, {}) == ("updated", 1)
    assert store.count("acme", "manual") == 1
    assert search(store, STAFF_A, "w3x7", "bm25") == []


def test_delete_removes_every_chunk_in_one_tenant_only(store):
    assert store.delete("acme", "refunds") == 1
    assert store.delete("acme", "refunds") == 0
    assert store.count("globex", "refunds") == 1
    assert all(h.chunk.doc_id != "refunds" for h in search(store, STAFF_A, "refund", "hybrid"))


def test_bm25_statistics_come_from_the_callers_tenant_only():
    client = QdrantClient(":memory:")
    scoped = QdrantStore(client, hash_embed, hash_embed, dim=256)
    shared = QdrantStore(client, hash_embed, hash_embed, dim=256, tenant_idf=False)   # same collection
    scoped.upsert("acme", "a1", "Note", "The audit is due in May.", {"all"}, {})
    scoped.upsert("acme", "a2", "Note", "Lunch is at noon.", {"all"}, {})
    before = scoped.keyword(STAFF_A, "audit", 5, {})[0][1]
    for i in range(20):                                    # another tenant uses the word everywhere
        scoped.upsert("globex", f"g{i}", "Audit", f"Audit log entry {i}.", {"all"}, {})
    assert scoped.keyword(STAFF_A, "audit", 5, {})[0][1] == pytest.approx(before)
    assert shared.keyword(STAFF_A, "audit", 5, {})[0][1] < before / 2


def test_reranker_reorders_the_head_and_keeps_the_tail(store):
    for i in range(30):
        store.upsert("acme", f"memo{i}", f"Memo {i}", f"Refund memo number {i}.", {"all"}, {})
    fused = search(store, STAFF_A, "refund memo", "hybrid", k=40)
    reranker = ReverseReranker()
    reranked = search(store, STAFF_A, "refund memo", "hybrid+rerank", k=40, reranker=reranker)
    assert reranker.calls == [20] and len(fused) == 31
    assert [h.chunk.id for h in reranked[:20]] == [h.chunk.id for h in fused[:20]][::-1]
    assert [h.chunk.id for h in reranked[20:]] == [h.chunk.id for h in fused[20:]]


def test_ranking_metrics_and_report():
    def hit(doc: str, n: int) -> Hit:
        return Hit(Chunk(f"{doc}:{n}", doc, "t", "x", 0), 0.0, 0.0)

    assert ndcg_at_k(["d1", "d2"], {"d1": 1}) == 1.0
    assert ndcg_at_k(["d2", "d1"], {"d1": 1}) == pytest.approx(1 / np.log2(3))
    assert recall_at_k(["d2", "d3"], {"d1": 1, "d3": 1}, k=2) == 0.5
    assert documents([hit("d2", 0), hit("d1", 3), hit("d2", 1)]) == ["d2", "d1"]
    systems = {"first": lambda q: [hit("d1", 0), hit("d2", 0)],
               "second": lambda q: [hit("d2", 0), hit("d1", 0)]}
    text = report(run(systems, {"q1": "x"}, {"q1": {"d1": 1}}), baseline="first")
    assert "(baseline)" in text and "-0.369" in text


def test_ask_cites_sources_and_declines_without_calling_the_model(api):
    client, llm = api
    body = client.post("/v1/ask", json={"question": "When are refunds paid?"},
                       headers={"X-API-Key": "k-staff"}).json()
    assert not body["abstained"] and body["sources"][0]["doc_id"] == "refunds" and llm.calls == 1
    body = client.post("/v1/ask", json={"question": "Who won the 1966 world cup?"},
                       headers={"X-API-Key": "k-staff"}).json()
    assert body["answer"] == ABSTAIN and llm.calls == 1


def test_writes_need_an_editor_key_and_stay_in_its_tenant(api, store):
    client, _ = api
    editor, staff = {"X-API-Key": "k-editor"}, {"X-API-Key": "k-staff"}
    doc = {"title": "Travel", "text": "Book trains, not flights, for trips under four hours.",
           "groups": ["all"]}
    assert client.put("/v1/documents/travel", json=doc, headers=staff).status_code == 403
    assert client.put("/v1/documents/travel", json=doc, headers={"X-API-Key": "nope"}).status_code == 401
    assert client.put("/v1/documents/travel", json=doc, headers=editor).json()["status"] == "created"
    assert client.put("/v1/documents/travel", json=doc, headers=editor).json()["status"] == "unchanged"
    assert store.count("acme", "travel") == 1 and store.count("globex", "travel") == 0
    sneaky = {**doc, "meta": {"tenant": "globex"}}
    assert client.put("/v1/documents/travel", json=sneaky, headers=editor).status_code == 422
    assert client.post("/v1/search", json={"query": "trains", "filters": {"tenant": "globex"}},
                       headers=staff).status_code == 422
    assert client.post("/v1/search", json={"query": "trains", "mode": "hybrid+rerank"},
                       headers=staff).status_code == 422                     # no reranker configured
    assert client.delete("/v1/documents/travel", headers=editor).status_code == 204
    assert client.delete("/v1/documents/travel", headers=editor).status_code == 404
```

```bash
uv run pytest -q
```

Output:

```text
.............                                                            [100%]
13 passed in 3.45s
exit status 0
```

**Do the tests catch what they claim to?** A passing suite proves little if it would also pass with the
protection removed. Breaking the code on purpose (mutation testing) is the quickest check. We made four
such changes, one at a time. Removing the tenant condition from `scope()` failed six tests. Removing the
IDF scope, the deletion of a surplus tail and the unchanged-document check each failed the test written
for it. Do the same for every security property you claim in your README.

## 13. Deployment Architecture

```mermaid
flowchart TB
    U["Tenants' users and connectors"] --> P["Reverse proxy:<br/>TLS, per-tenant rate limits"]
    P --> A["kb API replicas<br/>(embedder + reranker on CPU)"]
    A --> Q[("Qdrant cluster:<br/>shards replicated across nodes")]
    A --> M["Model server or<br/>hosted model API"]
    A -.-> O["Logs and metrics,<br/>labeled by tenant"]
```
*Figure P2.2 — Production deployment. The API is stateless; Qdrant holds every tenant's points in one
collection, and the per-tenant limits at the proxy stop one tenant's traffic from slowing the others.*

The API replicas hold the embedding model and, if the ablation chose it, the cross-encoder; both load at
start and run on CPU, so scale replicas by query rate, and move the reranker to its own GPU service only
if its latency matters and the ablation shows a gain. Qdrant runs as a cluster with replication. Point
the store at it with `KB_QDRANT_URL`, and use version 1.19 or later so the per-tenant IDF parameter is
honoured. For large tenants, Qdrant's user-defined sharding (the `shard_key_selector` argument in the
client) can give a tenant its own shard, which also scopes its statistics. Label every log line and metric
with the tenant id (never document text), so that a slow or failing tenant can be found (§11.18).

## 14. Performance Considerations

- **The reranker dominates query time on a CPU.** Chapter 5 measured this cross-encoder at about 14
  pairs per second; the ablation in §16 shows its cost per query on chunks of this project's size. Cut
  the reranking depth, use a GPU, or drop the stage if the ablation shows no gain.
- **Unchanged documents are free.** Connectors often re-send everything nightly; the hash check turns
  that into one point lookup per document, with no embedding.
- **Embed in batches.** `upsert` embeds one document's chunks per call; for a bulk import, batch across
  documents and run the import as a background job (§11.5). Our first SciFact run embedded one document
  per call and was still ingesting after 20 minutes when we stopped it; embedding all 9,745 chunks in
  batches took 22 minutes on the same CPU.
- **Filtered HNSW.** A selective tenant filter can make graph search return too few results (§5.8
  measured recall falling to 0.486 in one setting); the tenant index helps Qdrant plan around it. Compare
  each large tenant's top 10 with exact search (`SearchParams(exact=True)`) on a fixed query set, as Lab
  5.5's recall canary does.
- **Two searches, one round trip each.** Client-side fusion costs a second request; run the two
  concurrently, or fuse inside Qdrant (§5.12) if you decline on a reranker score instead of the cosine.

## 15. Security Considerations

- **The tenant comes only from the credential.** No request field can set it, and the tests try both
  routes a caller might use: metadata on a write and a filter on a read.
- **Filters can only narrow.** Mandatory conditions come first; caller filters are added to them and are
  limited to a whitelist that excludes every reserved field.
- **Scoped statistics close a side channel between tenants.** Within a tenant, IDF still counts documents
  the reader may not open, so a reader could in principle learn that a rare word appears somewhere in the
  tenant. If that matters, add the reader's groups to the IDF corpus filter, at the cost of statistics
  that differ from reader to reader.
- **Responses do not reveal what exists.** A forbidden document yields an empty result, never a 403 that
  confirms it is there; deletion returns 404 for a document in another tenant.
- **Deletion must reach every copy.** Caches (§11.6), logs containing text and backups need the same
  tenant- and document-level deletion, or a data-protection request is only partly honoured.
- **Noisy neighbours.** Per-tenant rate limits and quotas (§11.10) protect availability, which is part of
  isolation.
- **Retrieved text is untrusted input** (§11.16): the same rule as P1, and the reason P3 adds checks
  before giving the model tools.

## 16. Evaluation Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| nDCG@10 | Graded relevance of the top 10 documents, discounted by rank, divided by the ideal | The quality of what the answering step will see |
| Recall@20 | Share of relevant documents in the top 20 | The ceiling for a reranker that re-scores the top 20 |
| Change vs baseline | Mean paired difference in nDCG@10 against `hybrid`, with a 95% bootstrap interval | Whether a stage helps, on the same queries |
| Better / worse | Queries where the system beats or trails the baseline | A small mean can hide many wins and losses |
| p50 latency | Median time per query, end to end | The price of each stage |

`hybrid` is the baseline because it is the system without reranking: every other row answers "what does
this change relative to it?" Answer-level metrics come next, with P1's `run_eval.py` against `/v1/ask` in
the chosen mode.

**Check the harness before you trust it.** A bug in an evaluation harness produces confident wrong
numbers. So before running it on your own queries, run it on a public benchmark whose behaviour you
already know. `evals/ablation_scifact.py` loads SciFact (the 300 test claims Chapter 5 used) as one
tenant and the Wikipedia paragraphs of SQuAD v2's validation set as a second tenant in the same
collection, ingests both through the store, and runs five systems for the SciFact tenant: the four modes,
plus BM25 with statistics shared across tenants. Every result list is checked for chunks from the other
tenant.

```python
"""ablation_scifact.py — run the ablation on a public benchmark before trusting it on your own questions.
Two tenants share one collection: SciFact (abstracts with 300 judged claims) and the Wikipedia paragraphs
of SQuAD v2's validation set, a neighbour whose words change BM25 statistics that are shared."""
import time

import numpy as np
from datasets import load_dataset
from qdrant_client import QdrantClient

from kb.ablation import report, run
from kb.chunking import split_recursive
from kb.models import CrossEncoderReranker, bge_embedders
from kb.retrieve import search
from kb.sparse import words
from kb.store import Principal, QdrantStore

corpus = load_dataset("mteb/scifact", "corpus")["corpus"]
claims = {str(r["_id"]): r["text"] for r in load_dataset("mteb/scifact", "queries")["queries"]}
qrels: dict[str, dict[str, int]] = {}
for r in load_dataset("mteb/scifact", "default")["test"]:
    qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
queries = {qid: claims[qid] for qid in qrels}
squad = load_dataset("rajpurkar/squad_v2", split="validation")
paragraphs = list(dict.fromkeys(zip(squad["title"], squad["context"])))       # unique, in order

documents = ([("sci", str(r["_id"]), r["title"], r["text"]) for r in corpus]
             + [("wiki", f"w{i}", title, text) for i, (title, text) in enumerate(paragraphs)])
contexts = [f"{title}\n{p.text}" for _, _, title, text in documents for p in split_recursive(text)]
avg_len = sum(len(words(t)) for t in contexts[:1000]) / 1000       # BM25's average length, from a sample

embed_docs, embed_query = bge_embedders()
start = time.perf_counter()
vectors = dict(zip(contexts, embed_docs(contexts)))   # a bulk import embeds in large batches, once
print(f"embedding {len(contexts):,} chunks in batches: {time.perf_counter() - start:.0f} s")
client = QdrantClient(":memory:")
store = QdrantStore(client, lambda texts: np.stack([vectors[t] for t in texts]), embed_query, dim=384,
                    avg_len=avg_len)
shared = QdrantStore(client, store.embed_docs, embed_query, dim=384, avg_len=avg_len,
                     tenant_idf=False)                                  # the same points
start = time.perf_counter()
for tenant, doc_id, title, text in documents:
    store.upsert(tenant, doc_id, title, text, {"all"}, {})
print(f"tenant sci:  {len(corpus):,} abstracts -> {store.count('sci'):,} chunks")
print(f"tenant wiki: {len(paragraphs):,} paragraphs -> {store.count('wiki'):,} chunks")
print(f"BM25 average chunk length from a sample: {avg_len:.0f} words; "
      f"upserts: {time.perf_counter() - start:.0f} s")

sci = Principal("sci", frozenset({"all"}))
sci_ids = {str(r["_id"]) for r in corpus}
reranker = CrossEncoderReranker()


def system(target: QdrantStore, mode: str):
    def ranked(query: str):
        hits = search(target, sci, query, mode, k=100, depth=100, reranker=reranker)
        assert all(h.chunk.doc_id in sci_ids for h in hits), "another tenant's chunk was returned"
        return hits
    return ranked


systems = {"bm25, shared IDF": system(shared, "bm25"), "bm25": system(store, "bm25"),
           "dense": system(store, "dense"), "hybrid": system(store, "hybrid"),
           "hybrid+rerank": system(store, "hybrid+rerank")}
results = run(systems, queries, qrels, k=10, recall_k=20)
print(f"\n{len(queries)} queries; chunk rankings collapsed to documents;\n"
      f"every result list checked for other tenants' chunks: none found\n")
print(report(results, baseline="hybrid"))
```

Output from our run, on a laptop CPU that was also running another job, so treat the latencies as rough:

```text
embedding 9,745 chunks in batches: 1304 s
tenant sci:  5,183 abstracts -> 8,383 chunks
tenant wiki: 1,204 paragraphs -> 1,362 chunks
BM25 average chunk length from a sample: 145 words; upserts: 17 s

300 queries; chunk rankings collapsed to documents;
every result list checked for other tenants' chunks: none found

system            nDCG@10 (95% CI)        R@20  change vs hybrid           better worse  p50 ms
bm25, shared IDF  0.659 (0.613-0.705)    0.826  -0.054 (-0.081 to -0.028)      25    81     728
bm25              0.662 (0.616-0.708)    0.826  -0.051 (-0.078 to -0.025)      25    78    1000
dense             0.713 (0.669-0.756)    0.870  -0.001 (-0.026 to +0.025)      40    50     481
hybrid            0.714 (0.671-0.756)    0.884  (baseline)                      0     0    1373
hybrid+rerank     0.712 (0.669-0.754)    0.884  -0.001 (-0.028 to +0.024)      45    57    2987
```

Four results deserve a close reading:

- **Where the systems match Chapter 5's, the numbers match.** Dense retrieval scored 0.713
  (0.669–0.756), exactly Chapter 5's `bge-small-en-v1.5` result (§5.3), although here each abstract is
  split into chunks (8,383 chunks for 5,183 abstracts), embedded with its title as a header and collapsed
  back to its document. BM25 scored 0.662, against 0.687 in Chapter 5, and §5.4 explains the gap: that
  0.687 used stop-word removal and stemming, while §5.4's run with all tokens and no stemming scored 0.660
  (0.615–0.705). `kb/sparse.py` tokenizes with plain lowercased `\w+`, so the difference is stemming, not
  a bug. This agreement is what checking the harness means.
- **Hybrid search did not beat dense retrieval here**: 0.714 against 0.713, and the paired change for
  `dense` is −0.001 (−0.026 to +0.025). In §5.5, fusing BM25 with BGE gained 0.016, with the stemmed BM25;
  a weaker keyword run gives fusion less to add. Before you drop BM25 on your own data, remember what it
  finds that a dense model misses (product codes, names, error messages) and measure on your queries.
- **Reranking changed nothing measurable**: −0.001 (−0.028 to +0.024), 45 queries better and 57 worse,
  for about 1.6 seconds more per query at the median. In §5.5 the same cross-encoder lowered the fused
  ranking by 0.026 (−0.052 to −0.000) on SciFact. Neither run supports reranking scientific claims with a
  model trained on web search queries; on your own documents, the ablation decides.
- **Per-tenant BM25 statistics cost almost nothing in quality, as expected here.** Scoped statistics
  scored 0.662 and shared ones 0.659. The SciFact tenant holds 86% of the collection's chunks, so the
  shared statistics are nearly its own. Shared statistics hurt small tenants, whose words look common
  because a large neighbour uses them; this harness has no relevance labels for the Wikipedia tenant, so
  it cannot show that effect, and your own multi-tenant evaluation should. The other reason to scope them
  is isolation: with shared statistics, one tenant's documents change another tenant's scores. In local
  mode the scoping also cost time (1,000 ms against 728 ms at the median); local mode scores every point
  exactly (§5.12), so measure latency on a Qdrant server before deciding.

The whole run took 56 minutes on our laptop's CPU, 22 of them embedding the 9,745 chunks.

## 17. Resume-Ready Project Description

Fill the brackets with your own measured values; the formats follow §13.4.

```text
One line
  Built a multi-tenant knowledge assistant on Qdrant with tenant-scoped hybrid search and an ablation
  harness; on [N] labeled queries, [hybrid | reranking] changed nDCG@10 by [+X] (95% CI [a to b]) over
  [baseline], so [kept | dropped] the reranker and saved [T] ms per query.

One paragraph
  [Company/tenants] needed answers from their own documents without any tenant seeing, or influencing,
  another's. I built a retrieval service on Qdrant that takes the tenant only from the credential,
  filters every search by tenant and group inside the engine, scopes BM25 statistics per tenant, and
  re-ingests changed documents idempotently. An ablation over [N] labeled queries compared BM25, dense,
  hybrid and reranked retrieval with paired bootstrap intervals: [result], which decided the production
  mode. Isolation is covered by tests checked by deliberately breaking the code. [link]
```

Two-minute version: the multi-tenant problem, including the statistics leak most designs miss (20 s);
the design, tenant from the credential, filters inside the engine, ids derived from the tenant (40 s);
the ablation and the decision it drove, with the interval (40 s); what you would do next, such as a
third retriever or dedicated shards for large tenants (20 s).

## Extensions

1. **A third retriever.** Add a learned sparse model (SPLADE, §5.4) as a second sparse vector and fuse
   three rankings. On SciFact, Chapter 5 found three-way fusion the only system reliably better than
   dense retrieval alone (nDCG@10 0.743, +0.030, 95% CI +0.008 to +0.052).
2. **Dedicated shards for large tenants** with Qdrant's user-defined sharding; compare latency and recall
   for a large tenant before and after.
3. **Decline on the reranker's score.** A cross-encoder reads the question and the passage together, so
   its score may be a better signal for declining than a cosine similarity. Calibrate a threshold on dev
   and compare wrong and correct declines with P1's cosine threshold.
4. **Fine-tune the embedder or the reranker** on your domain with mined hard negatives (Lab 5.6), and
   add the result as a row in the ablation.
5. **Postgres variant.** Implement the store's methods on pgvector with row-level security per tenant
   (Lab 5.5's design note) and run the same tests.
6. **A retrieval CI gate.** Run the ablation on a fixed query subset in CI and block a change that lowers
   nDCG@10 beyond a threshold you justify (§12.11).
7. **Group-scoped statistics.** Add the reader's groups to the IDF corpus filter and measure the cost.

## Key Takeaways

- Take the tenant only from the verified credential, and put the tenant and group conditions inside every
  search.
- Shared keyword statistics let tenants affect each other's rankings; scope IDF to the tenant.
- Derive point ids from the tenant, the document and the chunk, and store a content hash: re-sending is
  then free when nothing changed and complete when something did.
- Decide on hybrid search and reranking with a paired ablation on your own queries, and check the harness
  on a public benchmark first.
- Prove each security property with a test, and prove the test by breaking the code it protects.

## References

- Course sections: §5.4–5.6, §5.8, §5.12, §6.5, §6.10, §6.11, §11.3, §11.5, §11.6, §11.10, §11.14,
  §11.16, §11.18, §12.11, §13.1, §13.3–13.4; Lab 1.4, Lab 5.5, Lab 5.6; P1.
- Qdrant documentation, *Multitenancy* (tenant index, per-tenant scoring statistics):
  https://qdrant.tech/documentation/manage-data/multitenancy/
- Qdrant documentation, *Sparse Vector Search* (the IDF modifier and its scope):
  https://qdrant.tech/documentation/search/text-search/sparse-vector-search/
- Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (SciFact), EMNLP 2020:
  https://arxiv.org/abs/2004.14974
- Rajpurkar, Jia and Liang, *Know What You Don't Know: Unanswerable Questions for SQuAD* (SQuAD 2.0), ACL
  2018: https://arxiv.org/abs/1806.03822
