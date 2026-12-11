# SD01 — Enterprise RAG Platform

> **Difficulty:** Medium · **Time:** 45 minutes · **Chapters:** 5, 6, 11, 12 · **Roadmap:** week 11, again
> in week 26 · **Capstone:** variant A, the policy and guidance assistant (§13.1)
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026.

## The Prompt

"Design an assistant that answers employees' questions about company policies and procedures. The
documents live in several systems: a wiki, shared drives and a ticketing knowledge base. Answers must cite
their sources, and an employee must never see content from a document they cannot open."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| How many users, how active? | 20,000 employees; 5,000 ask on a typical day, about 6 questions each |
| How large is the corpus, how fast does it change? | 500,000 documents, about 10 chunks each; 2% change per day |
| How fast must permission changes apply? | Within 15 minutes; removed access must never be served after that |
| Latency? | First words within 2 s, full answer within 8 s at the 95th percentile |
| What when the answer is not in the documents? | Say so and point to the right team; never guess |
| Conversational follow-ups? | Yes, within a session |
| Actions? | None in version 1: answers only |
| Model hosting? | A hosted API is allowed; documents may be sent to it under the company's agreement |

State these aloud and write them in a corner of the board: every later number depends on them.

## 2. Requirements

**Functional.** Answer questions in natural language with citations to the exact passages; handle
follow-up questions; abstain when the documents do not contain the answer; respect each source's access
lists; let users open the cited document; collect feedback.

**Non-functional.** Permission correctness is absolute: a leak is an incident, not a quality defect.
Freshness: changed documents searchable within an hour, permission changes within 15 minutes. Availability
99.9% during working hours. Latency as above. Cost within a budget per employee.

## 3. Estimates

- **Traffic.** 5,000 users × 6 = 30,000 questions a day. Over a 10-hour working day that is 0.83 per
  second; with a peak factor of 3, about 2.5 per second. At 8 s per answer, Little's law gives about 20
  requests in flight at peak: a small service.
- **Tokens per question.** A 1,500-token static prefix (instructions and examples), 6 passages of 400
  tokens, 300 tokens of history and question: 4,200 input tokens, and about 300 output tokens.
- **Model cost.** At Sonnet 5.5's prices, 4,200 × \$2/M + 300 × \$10/M = \$0.0114 per question. Caching
  the static prefix at 95% hits brings it to about \$0.0087. At 660,000 questions a month (22 working
  days), that is about \$7,500 a month uncached and \$5,800 cached: well under a dollar per employee.
- **Index.** 5 million chunks × 1,024 dimensions × 4 bytes ≈ 20 GB of vectors in float32, 10 GB in
  float16, plus the approximate-nearest-neighbor index overhead and a keyword index. One vector-database
  cluster with replicas holds it.
- **Ingestion.** 2% of documents a day is 10,000 documents and about 100,000 chunks to re-embed. The
  initial load is about 2 billion tokens; at an assumed 500 chunks per second on one GPU with an open
  embedding model, 5 million chunks take under three hours.

The numbers say this is a quality and correctness problem, not a scale problem: the hard parts are
permissions, freshness and answer quality.

## 4. Baseline Architecture

```mermaid
flowchart LR
    subgraph ING["Ingestion (asynchronous)"]
        S["Sources<br/>wiki, drives, KB"] --> C["Connectors<br/>changes + access lists"]
        C --> Q["Queue"] --> P["Parse, normalize,<br/>deduplicate"]
        P --> K["Chunk by structure,<br/>enrich metadata"] --> E["Embed"]
    end
    E --> IX[("Index: vectors, keywords,<br/>access lists per chunk")]
    U["Employee"] --> GW["Gateway<br/>SSO, rate limits"] --> API["Assistant API"]
    API --> RW["Rewrite follow-up<br/>into a full question"]
    RW --> R["Hybrid retrieval,<br/>filtered by permission"]
    R --> IX
    R --> RR["Rerank,<br/>keep top 6"] --> G["LLM: grounded answer<br/>with citations, streamed"]
    G --> V["Check citations,<br/>abstain if unsupported"] --> U
    API -.-> T[("Traces, usage,<br/>feedback")]
```

*Figure SD1.1 — Baseline: an asynchronous ingestion pipeline that carries access lists to every chunk,
and a query path that filters by permission before ranking, reranks, generates with citations and
checks them before the answer is shown.*

Walk through the request path: the gateway authenticates with single sign-on and applies rate limits; the
API resolves the user's groups; a short model call rewrites a follow-up ("what about contractors?") into a
standalone question; hybrid retrieval (BM25 and dense vectors, fused with reciprocal rank fusion) searches
only chunks the user may read; a cross-encoder reranks the top 50 to 6; the model answers from the
numbered passages, citing them, and streams; the citations are checked before the answer completes.

## 5. Deep Dives

### Permission-aware retrieval

Store each chunk's access list as metadata: the user and group IDs allowed to read its document, copied
from the source system. At query time, expand the user's group memberships from the identity provider
(cached for a few minutes), and pass them as a filter to the search, so that ranking only ever sees
permitted chunks (§6.10). Filtering after ranking is wrong twice: it can return an empty or short list
when the top results are all forbidden, and anything derived from the unfiltered list, such as counts,
snippets or cached answers, can leak. Deny by default: a chunk with no access list is invisible.

Permission changes do not change content, so they update metadata only, without re-embedding: the
connector's change feed rewrites the access lists of the document's chunks. To guarantee the 15-minute
bound, also run a periodic full reconciliation of access lists against each source. Caches that hold
answers or retrieval results are keyed by the user's permission set, never shared across it (§11.6).

### Ingestion and freshness

Connectors read change feeds or poll for modified documents, and hash each document's content to skip
unchanged ones. Deletions are first-class: a deleted document's chunks are removed from every index and
cache. Parsing keeps structure (headings, lists, tables), because structure-aware chunking beat fixed
windows in §6.6 (recall@1 0.772 against 0.686), and each chunk carries its document title, section path
and last-modified date. Store the embedding model's name with every vector: an index queried with a
different model returns plausible results with no error, and in §6.7 recall@5 fell from 0.900 to 0.615.
Changing the embedding model means building a second index and switching an alias after evaluation.

### Retrieval quality

Hybrid retrieval is the safe default: keyword search finds policy codes and exact names that dense
retrieval misses, and dense retrieval finds paraphrases. In §6.8 hybrid search added 7.2 points of
recall@3 over dense search alone. A reranker over the top 50 then decides what the model sees; in §6.11
reranking raised answer accuracy from 0.530 to 0.595. Put the strongest passages at the start and end of
the context, because the middle gets less attention (§6.12), and prefer six good passages to twenty
mediocre ones.

### Grounded answers, citations and abstention

The prompt numbers the passages and instructs the model to answer only from them, cite passage numbers
after each claim, and say plainly when they do not contain the answer. Code then checks that every cited
number exists and points to a passage the user may read, and renders citations as links to the source
documents. When the reranker's best score is below a threshold tuned on the golden set, skip generation
and answer that nothing relevant was found, with a pointer to the owning team. A sampled faithfulness
check (an NLI model or a validated judge) runs asynchronously to measure unsupported claims (§6.13,
§12.8).

## 6. Evaluation

- **Golden set.** 500 questions written with subject-matter experts, each with its gold passages and
  access group, sliced by policy area, document source, question type (single passage, several passages,
  follow-up) and 15% questions the corpus cannot answer.
- **Retrieval metrics.** Recall@50 before reranking and recall@6 after it, per slice.
- **Answer metrics.** Correctness against reference answers, faithfulness to the cited passages, citation
  precision, and abstention on the unanswerable slice.
- **Permission tests.** For each access group, questions whose answers exist only in documents that group
  cannot read: the required result is an abstention, every time. These run in CI and block a release on
  any failure.
- **Release gate.** A paired comparison with production on the same items, non-inferiority on correctness,
  and per-slice rules (§12.9).
- **Online.** Thumbs up or down, citation clicks, reformulated questions, and a judged sample of traces
  each week; questions with no good retrieval become new golden items.

## 7. Operations

| Failure | Mitigation |
|---|---|
| Model provider slow or down | Timeouts, one retry layer with jitter, a breaker, a fallback model; tell users when degraded |
| Access-list sync fails | Alert; keep serving with the last known lists for the 15-minute window, then stop serving the affected source (fail closed) |
| Index lags behind sources | Freshness metric per source (age of the newest change indexed), with an alert |
| Instructions planted in a document | Treat retrieved text as data; the assistant has no tools, so injected text can at most distort an answer, which citations expose |
| Personal data in documents | Respect source permissions; redact in logs; short retention for prompts and answers |
| Cost spike | Budget per day with alerts; cached prefix; a smaller model for query rewriting |

Observability: one record per model call (request and trace IDs, user group hash, prompt version, model,
tokens by type, cost, latency, finish reason) and a trace per question that shows retrieved and reranked
chunk IDs, so that a bad answer can be replayed.

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Where permissions apply | Filter inside the search | Separate index per department | One index is simpler; per-department indexes help only when groups rarely overlap |
| Knowledge | RAG over current documents | Fine-tuning on the wiki | Facts change and need citations and access control; fine-tuning gives none of these (§8.15) |
| Context size | 6 reranked passages | Whole documents in a long context | In §6.21 long context cost about 50 times RAG's input per question without caching |
| Model | Hosted mid-size model, smaller model for rewriting | One large model for every step | Rewriting is easy; spend on the answer |
| Agentic retrieval | Not in version 1 | An agent that searches repeatedly | Add it only if the golden set shows multi-document questions failing (§6.18) |

## 9. Follow-up Questions

- *A user is removed from a group. How quickly do they lose access, and how do you prove it?* (Within the
  cache lifetime of group memberships plus the access-list update, under 15 minutes by design; a
  permission test with that user's identity runs after every sync.)
- *Two documents contradict each other. What does the answer say?* (Show both with citations and their
  dates, prefer the newer or more authoritative source by a rule in metadata, and flag the conflict to the
  content owners.)
- *Questions need information from five documents.* (Measure it in the golden set first; then try query
  decomposition or multi-hop retrieval and compare against the baseline on that slice, §6.16.)
- *Employees ask in several languages.* (A multilingual embedding model and reranker, evaluated per
  language, and answers in the question's language.)
- *How would you add actions, such as filing a request?* (A tool behind an approval step, with the request
  drafted by the model and sent only after the employee confirms, §9.13.)
- *How do you know the assistant is getting better over time?* (The golden set grows from real failures;
  each release is compared with production on it, and online metrics are tracked per prompt version.)

## 10. What a Strong Answer Includes

- Permission filtering inside retrieval, deny by default, with a test that proves no leak.
- Ingestion as a pipeline with change detection, deletions and an embedding-model version on every vector.
- Hybrid retrieval and reranking justified by measured gains, not by fashion.
- Citations checked in code, and abstention as a designed outcome.
- An evaluation plan with an unanswerable slice and permission tests in the release gate.
- Cost per question computed, and the observation that this is a correctness problem, not a scale problem.

**Go deeper:** §6.2–§6.14, §6.21–§6.23, §11.6, §12.3, §12.9 · [File
05](../05_Prompting_Embeddings_and_RAG.md), Q53–Q65 · Project P2 and the capstone, variant A.
