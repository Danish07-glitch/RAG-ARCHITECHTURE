# SD02 — AI-Powered Search Engine

> **Difficulty:** Hard · **Time:** 45–60 minutes · **Chapters:** 5, 6, 11, 12 · **Roadmap:** week 13,
> again in week 26
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026.

## The Prompt

"Design the search for a large developer site: documentation, tutorials and a community question-and-
answer forum. Users type queries and get ranked results; for some queries, an AI-written overview with
citations appears above the results."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| Corpus size and growth? | 20 million pages, about 8 passages each; 100,000 new or edited pages a day |
| Query volume? | 50 million searches a day, peaking at three times the average |
| Latency? | Results page within 300 ms at the 95th percentile; the overview may stream in afterwards |
| Which queries get an overview? | Informational ones ("how do I…", "why does…"), not navigational ones ("pandas read_csv") |
| Personalization? | Not in version 1; filters for product, version and language |
| Languages? | English first; others later |
| Signals available? | Click logs, votes and accepted answers on the forum |

## 2. Requirements

**Functional.** Ranked results with titles and snippets; filters; spelling correction; an overview for
informational queries, citing the results it draws on; feedback on overviews.

**Non-functional.** Results p95 under 300 ms at about 1,700 queries per second at peak; new pages
searchable within 15 minutes; the overview's cost bounded per day; overviews never shown without
citations; 99.95% availability for results (search is the site's front door), lower for overviews, which
can be skipped.

## 3. Estimates

- **Traffic.** 50 million ÷ 86,400 ≈ 580 queries per second on average, about 1,740 at peak.
- **Vectors.** 20 million pages × 8 passages = 160 million passages. At 768 dimensions: 492 GB in float32,
  246 GB in float16, 123 GB with 8-bit scalar quantization, 15 GB as binary codes. In §5.3, 8-bit
  quantization left nDCG@10 unchanged while binary codes cost 0.087, so 8-bit codes in memory, with full
  vectors on SSD for rescoring, is the starting point.
- **Overview cost if generated for every query.** With about 3,000 input and 200 output tokens, Haiku 5.5
  costs 3,000 × \$0.10/M + 200 × \$0.50/M = \$0.0004 a query, or \$20,000 a day; Sonnet 5.5, \$0.008 a
  query, or \$400,000 a day. Neither is acceptable for every query.
- **Overview cost with eligibility and caching.** If 20% of queries are informational and half of those
  are served from a cache of overviews for repeated queries, 5 million overviews are generated a day:
  about \$2,000 a day with Haiku 5.5. Search traffic is heavily skewed toward popular queries, which is
  what makes the cache effective; measure the real hit rate from the query logs.

The estimates set two constraints: the results path must be fast and model-free, and generation must be
rationed.

## 4. Baseline Architecture

```mermaid
flowchart LR
    U["User"] --> QU["Query understanding<br/>spelling, intent, filters"]
    QU --> BM["Keyword search<br/>(sharded inverted index)"]
    QU --> AN["Vector search<br/>(sharded ANN, 8-bit codes)"]
    BM --> F["Fuse (RRF)<br/>top 200"]
    AN --> F
    F --> RK["Rerank top 50<br/>learned ranker + cross-encoder"] --> SERP["Results page"]
    RK --> OV{"Informational<br/>and confident?"}
    OV -- "yes" --> OC[("Overview cache")]
    OC -- "miss" --> LLM["Small LLM: overview<br/>from top 5, cited"]
    LLM --> SERP
    IN["Indexer<br/>new and edited pages"] --> BM
    IN --> AN
```

*Figure SD2.1 — The results path uses no generative model and fits in 300 ms; the overview is a separate,
rationed and cached call that streams into the page after the results.*

The results path: query understanding (spelling correction, an intent classifier, filters extracted from
the query) runs in tens of milliseconds; keyword and vector search run in parallel across shards;
reciprocal rank fusion merges them; a learned ranker reorders the top 200 using features, and a small
cross-encoder reorders the top 50. The overview path starts only when the intent classifier says
"informational" and the top results look relevant, and reads from a cache before calling the model.

## 5. Deep Dives

### The latency budget and the tail

Allocate the 300 ms: about 20 ms for query understanding, 60 ms for retrieval, 80 ms for reranking, and
the rest for features, rendering and the network. Fan-out makes the tail the main problem. A query that
waits for 20 shards is slow whenever any shard is slow: if each shard exceeds its own 99th percentile 1%
of the time, the query does so 1 − 0.99²⁰ ≈ 18% of the time. Remedies: replicas with hedged requests (send
a second request to another replica after the 95th-percentile time), a deadline after which slow shards
are skipped, fewer and larger shards, and caching results for popular queries.

### Index at scale

Shard by document, so each shard holds complete documents and updates touch one shard. Keep 8-bit vector
codes and an HNSW graph in memory and full-precision vectors on SSD for rescoring a short list; in §5.9
rescoring raised product-quantized recall from about 73% to 97.3%. New and edited pages flow through a
queue into an indexing service that writes to both indexes; deletions apply at once. Every vector carries
the embedding model's version, and a model change means a new index built alongside the old one and
switched after evaluation.

### Ranking

Start with hybrid retrieval and reciprocal rank fusion: in §5.5, fusing BM25 and dense retrieval raised
recall@100 to 96.8%. Then a learned ranker (gradient-boosted trees) combines the retrieval scores with
signals the text cannot carry: freshness, page quality, forum votes, accepted answers and click-through.
Click logs are biased by position, since users click the top results whatever they are, so train on clicks
corrected for position bias or on graded relevance labels. LLM judgments, validated against a
human-labeled sample, are a cheap way to label thousands of query–passage pairs, and can also be distilled
into the cross-encoder (§8.9).

### The overview

Generate only when the query is informational and the reranker's top scores pass a threshold; otherwise
show results alone. Feed the top five passages, require a citation for every sentence, and reject an
overview whose citations do not point to passages in the input. Cache overviews by normalized query,
filters and index version, and expire them when a cited page changes. Use a small model and stream: the
overview arrives after the results, so it never delays them. Track how often overviews are shown, clicked
through and voted down per query type.

## 6. Evaluation

- **Offline relevance.** A judged set of several thousand real queries, sampled across head, torso and
  tail, with graded relevance for the top results; nDCG@10 and recall@100 per query type, filter and
  product area. Judged labels come from people for a core set and from a validated LLM judge for scale
  (§12.5).
- **Online.** Click-through on the first results, abandonment, reformulation rate and time to a successful
  click. For ranking changes, interleaving (mixing two rankers' results in one list and counting which
  one's results get clicked) detects differences with far less traffic than an A/B test.
- **Overviews.** Faithfulness and citation precision on a sample, judged and audited by people; the share
  of overviews voted down; the effect on clicks to the cited pages.
- **Latency.** p50, p95 and p99 per stage, from traces, as release criteria alongside quality.

## 7. Operations

| Failure | Mitigation |
|---|---|
| A shard is slow or down | Hedged requests, deadlines, partial results marked as such |
| Index falls behind | Lag metric per shard; prioritize edits of popular pages |
| Model provider slow or down | Skip the overview; results are unaffected |
| An overview cites spam or wrong pages | Quality signals gate eligibility; feedback demotes; a blocklist for sources |
| Overview cost spikes | A daily budget with a circuit breaker that turns overviews off for low-value queries first |
| Search spam and scraping | Rate limits per client, bot detection, cached results for abusive patterns |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Results path | No generative model | LLM reranking of every query | 1,700 queries a second within 300 ms rules it out; distill LLM judgments into a cross-encoder instead |
| Vector storage | 8-bit codes in memory, full vectors on SSD | Float32 in memory | 4 times less memory at no measured quality cost (§5.3) |
| Overview | Rationed, cached, small model | Every query, large model | \$400,000 a day against about \$2,000 |
| Shards | Fewer, larger, replicated | Many small shards | Tail latency grows with fan-out |
| Ranking signals | Hybrid retrieval plus a learned ranker | Dense retrieval only | Exact names, versions and error codes need keyword matching; behavior signals need a ranker |

## 9. Follow-up Questions

- *How do you handle a query like "TypeError: 'NoneType' object is not subscriptable"?* (Keyword search
  carries it: exact error strings match forum titles; keep punctuation-aware tokenization for code and
  error messages.)
- *The overview contradicts the top result.* (Both cite pages; prefer documentation over forum answers by
  a source-quality rule, and show the overview only when sources agree or say they differ.)
- *How would you personalize?* (Features for the user's product and language in the learned ranker,
  evaluated by interleaving; never let personalization hide the authoritative answer.)
- *A new product version ships. How do results stay current?* (Version metadata, a version filter
  defaulting to the latest, and freshness as a ranking feature.)
- *How do you add question answering in a chat?* (That is SD01's design on top of the same indexes, with
  conversation rewriting and a larger context budget.)

## 10. What a Strong Answer Includes

- Separating the fast, model-free results path from the rationed generation path.
- Arithmetic that shows why generation cannot run on every query.
- Tail latency under fan-out, and concrete remedies.
- Hybrid retrieval plus a learned ranker, with position-biased clicks handled.
- Offline nDCG with judged queries, and interleaving online.

**Go deeper:** §5.3–§5.13, §6.8, §6.11, §11.6, §12.5, §12.17 · [File
05](../05_Prompting_Embeddings_and_RAG.md), Q43–Q52 · Project P2.
