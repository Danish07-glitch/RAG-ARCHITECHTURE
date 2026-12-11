# Interview Preparation 05 — Prompting, Embeddings and RAG

> **Questions Q31–Q65** · Chapters 4, 5 and 6 · Roadmap weeks 7–10 · Difficulty: *(Easy)*, *(Medium)*,
> *(Hard)*
>
> These are representative questions of the kind asked in GenAI engineering interviews. None is
> attributed to a company. The numbers in the answers come from the course's own runs, mostly with
> Qwen2.5-0.5B on a laptop CPU, with the section that produced them. Quote them as evidence of a method
> and its conditions, not as general facts about all models.

**How to use this file.** Answer each question aloud in 60 to 90 seconds before reading the model answer.
Then answer the follow-up. When an answer cites a measurement, practise saying it with its conditions ("on
200 SQuAD questions with a 0.5B model…"): interviewers trust numbers that come with their limits. **Go
deeper** points to the section and chapter question with the full explanation.

---

## Prompting (Q31–Q42)

**Q31. What makes a production prompt different from a playground prompt?** *(Easy)*

A production prompt is code. It lives in version control with a name and a version, it is rendered from a
template with typed inputs, and it is tested against an evaluation set built from real inputs before every
change. It states the task, the constraints, the output format and what to do when the input is out of
scope, because production traffic will contain everything the playground examples did not. And it is
logged with every call, so that a bad answer can be traced to the exact prompt version that produced it.

- *Follow-up:* What do you log with every call? (Prompt name and version, model and parameters, input and
  output tokens, latency and the trace id; the full text where policy allows.)
- **Go deeper:** §4.1, §4.7, §4.10 · [Chapter 4](../04_Prompt_Engineering.md), Q1 and Q12.

**Q32. How do you structure a long system prompt?** *(Easy)*

In labelled sections that the model, and the next engineer, can find: role and context, the task, rules
and constraints, the output format, and examples. Markdown headings or XML-style tags both work;
consistency matters more than the choice. Put stable content first and variable content last, so that
prefix caching can reuse the stable part. State rules positively and specifically ("answer in at most
three sentences") rather than as vague adjectives ("be concise"), and give the reason for unusual rules,
which helps the model generalize them.

- *Follow-up:* What goes in the user message instead? (The per-request input: the question, retrieved
  passages, the document to process.)
- **Go deeper:** §4.2 · [Chapter 4](../04_Prompt_Engineering.md), Q2.

**Q33. What did zero-shot and few-shot prompting achieve in the course's experiment?** *(Medium)*

On TREC question types with Qwen2.5-0.5B (500 test questions), zero-shot scored 56.0%, six examples 61.8%,
and label definitions plus six examples 65.6%, the best prompt. Eighteen examples scored 61.4%, no better
than six, at 2.5 times the prompt length. The choice of examples mattered as much as their number:
different draws of six examples spread development accuracy over 14 points. The lesson is to treat
examples as data, chosen for coverage of the label boundaries and validated on held-out items.

- *Follow-up:* What beat every prompt? (A LoRA fine-tune on 60 examples: 85.2%, §8.10.)
- **Go deeper:** §4.3, §4.9 · [Chapter 4](../04_Prompt_Engineering.md), Q3.

**Q34. Why can the prompt that wins on your development set lose on fresh data?** *(Medium)*

Because choosing the best of many candidates on a small set selects for noise as well as quality. In §4.9,
the best of several candidate prompts on 150 development items scored 62.6% on the 500 test questions,
while the median candidate, 6 points behind it on development, scored 66.0%. On 150 items, an accuracy
carries an interval of about ±8 points, wider than the differences being chosen between. Use larger
development sets, keep the test set for one final check, and prefer simpler prompts when candidates are
within noise of each other.

- *Follow-up:* Does automatic prompt optimization have the same problem? (Yes, more so: it evaluates many
  more candidates on the same set.)
- **Go deeper:** §4.9, §4.10 · [Chapter 4](../04_Prompt_Engineering.md), Q14.

**Q35. When does chain-of-thought prompting help?** *(Medium)*

When the task needs several dependent steps, such as arithmetic word problems, multi-hop questions or
planning, because each intermediate token gives the model more computation and a written state to build
on. In §4.4, asking the 0.5B model to reason step by step raised accuracy on GSM8K arithmetic word
problems from 4% to 29%. It rarely helps single-step tasks such as classification, and it costs output
tokens and latency. With reasoning models, which think before answering by design, do not ask for
step-by-step reasoning; set the effort level instead.

- *Follow-up:* Is the written reasoning a faithful explanation of the answer? (Not necessarily; treat it
  as a computation aid, not an audit trail.)
- **Go deeper:** §4.4 · [Chapter 4](../04_Prompt_Engineering.md), Q5.

**Q36. What changes when you prompt a reasoning model?** *(Medium)*

Give it the goal, the constraints and the success criteria, not a procedure: it plans better than a
prescribed sequence of steps usually does. Control cost and depth with the provider's effort or thinking
settings, and budget for many more output tokens and longer latency. Few-shot examples matter less and can
over-constrain it. Do not parse or depend on its hidden reasoning, and when a provider requires reasoning
blocks to be passed back between tool calls, pass them back unchanged.

- *Follow-up:* When is a reasoning model the wrong choice? (High-volume, latency-sensitive, single-step
  tasks such as classification or extraction.)
- **Go deeper:** §4.4, §9.5 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q18.

**Q37. JSON mode, structured outputs and constrained decoding: what does each guarantee?** *(Medium)*

JSON mode guarantees syntactically valid JSON, not your schema. Structured outputs (a schema the provider
enforces) and constrained decoding (a grammar that masks invalid tokens at each step) guarantee that the
output parses against the schema. None guarantees that the values are right. In §4.5, schema validity was
100% while some field values were wrong, so a validity dashboard would have hidden the problem. Measure
correctness field by field against labelled examples, separately from validity.

- *Follow-up:* What failure is specific to constrained decoding? (Forcing tokens the model did not want
  can push it off its distribution, for example into strings that never close or values chosen only
  because they were allowed.)
- **Go deeper:** §4.5 · [Chapter 4](../04_Prompt_Engineering.md), Q6 and Q7.

**Q38. A model's output fails validation. What should the service do?** *(Medium)*

Treat it as an upstream error, not the user's fault. Retry once or twice with the validation error in the
prompt, within the request's time budget; that fixes most formatting slips. If it still fails, return a
clear error (a 502-style "the model returned an invalid response") or a safe fallback, never the invalid
output, and log the raw output with the prompt version for analysis. If failures are frequent, fix the
cause: a stricter schema, constrained decoding, or a prompt that shows the format.

- *Follow-up:* Why not retry until it passes? (Unbounded retries multiply cost and latency and can turn a
  provider incident into an outage.)
- **Go deeper:** §4.5, §11.13 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q13.

**Q39. What makes a good tool description for function calling?** *(Medium)*

It says what the tool does, when to use it and when not to, what each argument means with its format and
allowed values, and what the tool returns. The model chooses tools by reading these descriptions, so they
are prompts. In §9.3, replacing good descriptions with terse ones cut correct tool choice from 0.508 to
0.267 with the 0.5B model. Constrain arguments with enums and required fields, and take identity and
permissions from the session, never from model-supplied arguments.

- *Follow-up:* What happens as the tool list grows? (Selection degrades and every call carries more
  tokens; in §9.3, 16 extra tools cut correct choice to 0.375.)
- **Go deeper:** §4.6, §9.3 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q3.

**Q40. Why can a better prompt not solve prompt injection?** *(Hard)*

Because the model cannot reliably tell instructions from data: both are tokens in one context. In §4.8,
the two best prompt designs still let 8 of 30 attacks through, and delimiters with a warning did not help.
Defend in the architecture instead: give the model only the permissions the current user has, derive
identity and recipients from the session, require approval for consequential actions, and never combine
private data, untrusted content and an outbound channel without removing one leg. Prompt-level defenses
and classifiers then reduce the rate; they do not set the limit.

- *Follow-up:* What is the "lethal trifecta"? (Private data, untrusted content and a way to send data out;
  together they make data theft possible.)
- **Go deeper:** §4.8, §9.16, §11.16 · [Chapter 4](../04_Prompt_Engineering.md), Q10.

**Q41. How many evaluation examples do you need to compare two prompts?** *(Medium)*

Start from the interval you need. The 95% interval of an accuracy near 50% is about ±10 points at 100
items and about ±5 at 400, roughly $\pm 1.96\sqrt{p(1-p)/n}$. To detect a 3-point difference between two
independent scores you would need thousands of items. A paired comparison on the same items needs far
fewer, because both prompts share the variation in item difficulty: count the items each prompt fixed and
broke, and test with McNemar. Report the interval, not just the winner.

- *Follow-up:* What else do you check besides the total? (The flips: items the new prompt broke are the
  regressions users will notice.)
- **Go deeper:** §1.3, §4.10, §12.4 · [Chapter 4](../04_Prompt_Engineering.md), Q4.

**Q42. When is it worth retrieving few-shot examples per request?** *(Medium)*

When the input space is broad and the right examples differ by input: many label boundaries, many output
formats, domain-specific phrasing. Embed a pool of labelled examples and retrieve the most similar ones
for each input, so that the prompt shows the cases closest to the one at hand. The costs are an extra
retrieval step, a prompt that changes per request (which breaks prefix caching after the point where the
examples start), and a pool that must be curated like training data. Compare it with a fixed set of
diverse examples on the same evaluation before adopting it.

- *Follow-up:* At what point does fine-tuning become the better option? (When the task is stable and high
  volume, or when the examples needed no longer fit a reasonable prompt, §8.15.)
- **Go deeper:** §4.3, §8.15.

---

## Embeddings and Vector Databases (Q43–Q52)

**Q43. How is a text embedding model trained, in one minute?** *(Medium)*

Contrastively. The model encodes pairs that should match, such as a query and its relevant passage, and is
trained to score each pair higher than the non-matching pairs in the batch (in-batch negatives), with an
InfoNCE loss. Hard negatives, passages that look relevant but are not, carry most of the signal; in §5.1's
example, a hard negative scored 0.68 against the correct answer's 0.74, close enough to teach something.
Strong models are pretrained on large weakly paired corpora and then fine-tuned on curated pairs with
mined hard negatives.

- *Follow-up:* Why does batch size matter? (More in-batch negatives make the task harder and the
  representation sharper.)
- **Go deeper:** §5.1 · [Chapter 5](../05_Embeddings_and_Vector_Databases.md), Q1.

**Q44. How do you choose an embedding model?** *(Medium)*

Use public leaderboards such as MTEB to make a shortlist, then measure on a sample of your own queries and
documents, with recall@k and nDCG against labelled relevance. Weigh quality against cost: in §5.3,
bge-small beat MiniLM by about 0.07 nDCG@10 on SciFact but embedded about 3.4 times fewer abstracts per
second, and a static embedding model was about 50 times faster than MiniLM for another 0.05 less. Also
check the maximum input length, the languages, the dimension (storage) and the license.

- *Follow-up:* Does the query instruction of models such as BGE matter? (Not measurably on SciFact: 0.713
  with it, 0.720 without, an interval including zero; test both on your data.)
- **Go deeper:** §5.3 · [Chapter 5](../05_Embeddings_and_Vector_Databases.md), Q3.

**Q45. Why can you not reuse a similarity threshold after switching embedding models?** *(Medium)*

Because each model has its own score distribution. One model's 0.6 may mean "strongly related" and
another's "unrelated": in §5.2, a sentence about the stock market, unrelated to the query, scored 0.035
with MiniLM and 0.542 with BGE. Thresholds for relevance gates, deduplication or semantic caching must be
recalibrated on labelled pairs for each model, and rankings, not raw scores, are what transfer. Store the
model name and version with every vector, so that no code mixes scores, or vectors, from two models.

- *Follow-up:* What happens if you query an index with vectors from a different model? (No error, and
  quietly bad results: recall@5 fell from 0.900 to 0.615 in §6.7.)
- **Go deeper:** §5.2, §6.7.

**Q46. BM25 or dense retrieval: when does each win?** *(Easy)*

BM25 wins when queries share exact terms with the documents: identifiers, product codes, names, rare
technical words. Dense retrieval wins on paraphrase, where the query and the answer use different words.
Which one is better depends on the data: on SQuAD, whose questions reuse the passages' words, BM25 led
(recall@1 0.812 against 0.715, §6.8); on SciFact, dense led (nDCG@10 0.713 against 0.660 for untuned BM25,
§5.3–5.4). That is why hybrid search is the safe default.

- *Follow-up:* What does BM25 add over TF-IDF? (Term-frequency saturation and document-length
  normalization, controlled by $k_1$ and $b$.)
- **Go deeper:** §5.4, §6.8 · [Chapter 5](../05_Embeddings_and_Vector_Databases.md), Q4.

**Q47. Explain reciprocal rank fusion.** *(Easy)*

Each retriever returns a ranked list. RRF gives each document the sum, over the lists, of
$1/(k + \text{rank})$, usually with $k = 60$, and sorts by that sum. It uses ranks only, so scores from
different systems need no normalization and no weights. In §5.5, fusing BM25 and BGE raised recall@100 to
96.8%, and adding SPLADE as a third retriever gave nDCG@10 0.743 against 0.713 for BGE alone, the only
reliable gain in that table.

- *Follow-up:* When would you blend scores instead? (When you can tune the weight on labelled data and
  normalize scores reliably; the untuned blend did no better than RRF in §5.5.)
- **Go deeper:** §5.5 · [Chapter 5](../05_Embeddings_and_Vector_Databases.md), Q5.

**Q48. When does a cross-encoder reranker help, and when can it hurt?** *(Medium)*

A cross-encoder reads the query and each candidate together, so it judges relevance more precisely than
comparing two separate embeddings, at the cost of one model call per candidate. On SQuAD it raised
recall@1 from 0.815 to 0.899 (§6.8), and in the RAG pipeline reranking 20 candidates down to 3 raised
answer accuracy from 0.530 to 0.595 (§6.11). On SciFact, the same kind of reranker improved no first stage
reliably and cost the fused ranking 0.026 nDCG@10 (§5.6): its training data did not match scientific
claims. Measure on your domain before adding the latency.

- *Follow-up:* How many candidates should you rerank? (Enough to contain the relevant documents, often 20
  to 100, within the latency budget.)
- **Go deeper:** §5.6, §6.11 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q6.

**Q49. Explain HNSW in one minute.** *(Medium)*

HNSW builds a layered graph over the vectors: each vector links to about $M$ near neighbours, and upper
layers hold fewer vectors with longer links. A search starts at the top, greedily moves toward the query,
and descends layer by layer, keeping a beam of `ef` candidates on the bottom layer. Larger `ef` means
higher recall and more work. In §5.9, HNSW with $M = 16$ and `ef` = 64 found 99.1% of the true top 10 in
0.215 ms, 44 times faster than exact search, and the graph added 14 MB to 154 MB of vectors.

- *Follow-up:* What does HNSW handle badly? (Deletions, which leave holes in the graph, and very selective
  filters, which can disconnect the search.)
- **Go deeper:** §5.9, §5.10 · [Chapter 5](../05_Embeddings_and_Vector_Databases.md), Q8.

**Q50. Pre-filtering or post-filtering for metadata filters?** *(Hard)*

Post-filtering, searching first and filtering the top $k$ afterwards, returns about $k$ × selectivity
results: in §5.8, a top-10 search kept 5.1 results under a filter matching half the documents and 1.0
under a 10% filter. Pre-filtering applies the filter during the search, which keeps the result count but
can make graph search slow or incomplete when the filter is very selective. Vector databases implement
filterable indexes that combine both, and fall back to exact search over the matching set when it is
small. For tenants and permissions, the filter is a security boundary: it must always be applied, from the
authenticated identity.

- *Follow-up:* What is the simplest fix for post-filtering? (Over-fetch: fetching 100 rescued the 50%
  filter in §5.8, but fails once the filter is more selective than the over-fetch.)
- **Go deeper:** §5.8 · [Chapter 5](../05_Embeddings_and_Vector_Databases.md), Q10.

**Q51. How do you cut the memory of a vector index?** *(Medium)*

Store fewer bytes per vector: float16 halves it; int8 scalar quantization quarters it with little loss;
binary quantization shrinks vectors 32 times but cost 0.087 nDCG@10 in §5.3; product quantization
compresses further and scrambles the fine ordering. Use fewer dimensions, with Matryoshka-trained models
that tolerate truncation. Then recover quality by rescoring the top candidates with the full-precision
vectors kept on disk. Measure recall at each step against an exact search.

- *Follow-up:* Why does rescoring work so well? (Compressed search usually keeps the right documents in
  the candidate set; only their order is noisy.)
- **Go deeper:** §5.3, §5.11 · [Chapter 5](../05_Embeddings_and_Vector_Databases.md), Q15 and Q18.

**Q52. How do you handle updates and deletions in a vector index?** *(Medium)*

Give every chunk a stable id derived from its document and position, and store a content hash, so that
re-ingesting a document upserts changed chunks and deletes vanished ones instead of duplicating them.
Graph indexes mark deletions with tombstones and degrade as they accumulate, so schedule compaction or
rebuilds. Record the embedding model and the chunker version with every vector, and re-embed in the
background into a new collection when either changes, switching an alias once it is evaluated.

- *Follow-up:* How do you know the index matches the source of truth? (Reconcile ids and hashes on a
  schedule and alert on drift.)
- **Go deeper:** §5.12, §6.3, §6.7 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q3 and Q12.

---

## RAG Architecture and Ingestion (Q53–Q57)

**Q53. Which ingestion stages fail silently, and how do you catch them?** *(Medium)*

Parsing: in §6.4, running headers and "Page N of 7" lines broke four of twelve paragraphs in a PDF's
extracted text, with no error. Chunking: boundaries that split answers. Embedding: a model mismatch
between indexing and querying raised no error and dropped recall@5 from 0.900 to 0.615 (§6.7). Catch them
with tests on golden documents (expected text and chunk counts), with the model name stored and checked on
every vector, and with a small retrieval smoke test of known questions after every ingestion run.

- *Follow-up:* What makes an ingestion pipeline safe to re-run? (Idempotent upserts keyed by stable chunk
  ids and content hashes.)
- **Go deeper:** §6.3, §6.4, §6.7.

**Q54. How should chunk boundaries be chosen?** *(Medium)*

At natural boundaries first. On 1,000 SQuAD questions in §6.6, recall@1 was 0.686 for fixed 128-token
windows, 0.772 for a recursive paragraph-and-sentence splitter and 0.799 for whole paragraphs. Fixed
windows split 2.6% of the answers; a 32-token overlap removed those splits and raised recall@1 to 0.732,
at the cost of 32% more chunks. Choose the chunk size from the documents and the questions, and keep the
heading path with each chunk so that a retrieved fragment still says what it is about.

- *Follow-up:* Did semantic chunking help? (Not on SciFact: semantic breakpoints scored 0.028 nDCG@10
  below recursive splitting, at extra cost, §5.7.)
- **Go deeper:** §5.7, §6.6 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q4.

**Q55. What metadata do you store with each chunk, and why?** *(Easy)*

Document id and version, source URL or path, the section's heading path, position in the document,
timestamps, the tenant and access-control lists, language, the content hash, and the names and versions of
the chunker and the embedding model. Each field serves a purpose: citations and links, filtering and
permissions, freshness, idempotent updates, and safe re-embedding. Permissions in particular must be on
the chunk, because retrieval returns chunks, not documents.

- *Follow-up:* Why store the heading path? (It can be prepended to the chunk at embedding time and shown
  in citations, so short chunks keep their context.)
- **Go deeper:** §6.5, §6.10.

**Q56. How do you handle tables and scanned PDFs in a RAG system?** *(Medium)*

Detect them first: a text layer with no text means a scan, and a layout-aware parser marks tables. Run OCR
or a vision-language model on scans and figures. Keep each table intact with its header, converted to
Markdown or HTML, and, for large tables, also index a short description of what it contains. Evaluate
extraction on a sample of your real documents, since parsers differ most on exactly these cases.

- *Follow-up:* When would you use a vision model instead of OCR? (Charts, complex layouts and handwriting,
  where reading order and visual structure matter, §10.4.)
- **Go deeper:** §6.4, §10.4.

**Q57. How do you test an ingestion pipeline?** *(Medium)*

Unit tests on small golden documents of each format: the extracted text, no running headers or footers,
the expected chunks with their metadata. An idempotency test: ingesting the same document twice changes
nothing. A model-consistency check: every vector carries the expected embedding model and dimension. A
retrieval smoke test after each run: a handful of known questions must retrieve their known chunks. And
counts tracked over time, so that a parser upgrade that silently drops pages shows up as a drop.

- *Follow-up:* Where do these run? (Unit and idempotency tests in CI; the smoke test as a gate in the
  ingestion job before the new index goes live.)
- **Go deeper:** §6.3, §12.9.

---

## Retrieval, Generation and RAG Evaluation (Q58–Q65)

**Q58. When do query rewriting, multi-query and HyDE help?** *(Medium)*

When there is a gap between how users ask and how documents are written, or when the question depends on
the conversation. On SQuAD, whose questions reuse the passages' words, neither helped, and HyDE dropped
recall@1 from 0.740 to 0.650 (§6.9). For follow-up questions, transformation was essential: the bare
follow-up found its story 38% of the time, prepending the last three questions raised that to 77%, and an
LLM rewrite to 57%. Inspect what the transformation produces before trusting it.

- *Follow-up:* Why might a simple concatenation beat an LLM rewrite? (It cannot drop information, and a
  small model's rewrite sometimes did.)
- **Go deeper:** §6.9 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q7.

**Q59. How many passages should go into the prompt, and in what order?** *(Medium)*

Fewer, better passages usually beat more. In §6.11, reranking 20 candidates down to 3 raised accuracy from
0.530 to 0.595 (p = 0.021) at the same prompt length, while top 5 instead of top 3 added 3.5 points that
were not significant, for 63% more tokens. Order matters too: with ten paragraphs, moving the gold one
from first to fifth cost 18 points (0.607 to 0.427), while last place scored like first, the U-shape of
"lost in the middle" (§6.12). Put the best passages at the start and end.

- *Follow-up:* What does sentence-level compression buy? (Similar accuracy, 0.580 against 0.565, at about
  a quarter of the tokens, §6.11.)
- **Go deeper:** §6.11, §6.12 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q13.

**Q60. How do you make a RAG model cite its sources reliably?** *(Medium)*

Number the passages in the prompt, require a citation after every claim, and check every citation in code:
it must refer to a passage that was actually given, and the cited passage should support the claim.
Withhold or flag sentences without a valid citation, as P8's citation gate does. Watch the instruction
itself: in §6.13, with "like [2]" as an example in the prompt, 183 of 200 replies cited [2]. Evaluate
citation precision (cited passages support the claim) and recall (claims have citations) on a golden set.

- *Follow-up:* Why verify in code rather than trust the model? (A citation the model invents looks exactly
  like a real one to the user.)
- **Go deeper:** §6.13 · [Project P8](../Projects/P8_Enterprise_AI_Assistant.md).

**Q61. How do you get a RAG system to say "I don't know"?** *(Medium)*

Decide before generation, with a signal you can measure. In §6.13, a relevance gate that declines when the
reranker's best score is below a threshold declined 97 of 100 off-corpus questions, while the instruction
"say you don't know" did almost nothing for the 0.5B model. Calibrate the threshold on labelled in-scope
and out-of-scope questions, and track both errors: wrong refusals cost as much trust as wrong answers.
Larger models follow abstention instructions better, but measure yours.

- *Follow-up:* What is the cost of a gate that is too strict? (Correct answers withheld; report coverage
  alongside accuracy.)
- **Go deeper:** §6.13, §6.19 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q9.

**Q62. Your RAG system answers 53% of questions correctly. Where do you start?** *(Medium)*

Bound the problem with three measurements on the same questions: closed book (no retrieval), your RAG
system, and an oracle that gets only the right passage. In §6.2 those were 0.100, 0.530 and 0.690 on 200
SQuAD questions. Then classify every wrong answer by whether the right passage was in the prompt: 75 of 94
wrong answers had it, so the next gains lay in generation and context assembly, not in the retriever. That
one table decides where to spend the next week.

- *Follow-up:* What does the oracle score tell you? (The ceiling of the generator with perfect retrieval;
  if it is low, better retrieval alone cannot fix the system.)
- **Go deeper:** §6.2, §6.23 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q11.

**Q63. Which metrics do you track for a RAG system?** *(Medium)*

Retrieval: recall@k (is the needed passage among those retrieved?) and a ranking measure such as MRR or
nDCG. Generation: answer correctness against references, faithfulness or groundedness (is every claim
supported by the passages?), citation precision, and the abstention rate. End to end: latency percentiles,
tokens and cost per question. LLM judges can score faithfulness and correctness at scale, but only after
you validate them against human labels on your data, and with confidence intervals on every number.

- *Follow-up:* Why track retrieval and generation separately? (Because the fix differs; see Q62.)
- **Go deeper:** §6.14, §12.4–12.6 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q10.

**Q64. When is multi-hop retrieval, or a graph, worth its cost?** *(Hard)*

When answers need facts from two or more documents that one query will not find together. In §6.16, one
search found at least one gold paragraph for 97.5% of HotpotQA questions, but both for only 62%: the
second hop is what goes missing. A second search conditioned on the first passages raised "both found" to
73%. Cheap graph links helped more: following title mentions found both paragraphs for 80% of bridge
questions and raised accuracy from 0.242 to 0.308 (p = 0.043), with no LLM call at indexing time (§6.17).
But expansion hurt comparison questions, so route by question type.

- *Follow-up:* What should you measure first? (The ceiling with only the gold paragraphs: 43% here, 28%
  with eight distractors added.)
- **Go deeper:** §6.16, §6.17 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q14.

**Q65. How do you route queries across several indexes?** *(Medium)*

Measure the options end to end. In §6.20, on two distinct collections, routing by each index's best
retrieval score picked the right index for 197 of 200 queries and reached a hit rate of 0.835, against
0.850 for a perfect router. Centroid routing was cheaper and cruder (0.825), and a 0.5B LLM router was the
worst (0.730). Fanning out to both and fusing with RRF never misroutes, but scored 0.800 because the wrong
index's best documents took top places. A small trained classifier is often the best production router
(§8.9).

- *Follow-up:* When would you still use an LLM router? (When routes depend on reasoning about the request
  that similarity cannot capture, and the latency is acceptable.)
- **Go deeper:** §6.20, §8.9.

---

## Self-Check

| If you struggled with | Study | Then drill |
|---|---|---|
| Q31–Q36 (prompt design and reasoning) | §4.1–4.4, §4.9 | Chapter 4, Q1–Q5, Q14 |
| Q37–Q40 (structure, tools, injection) | §4.5, §4.6, §4.8, §9.3 | Chapter 4, Q6–Q10 |
| Q41–Q42 (evaluating prompts) | §4.10, §1.3 | Chapter 4, Q4, Q13 |
| Q43–Q47 (embeddings and hybrid search) | §5.1–5.5 | Chapter 5, Q1–Q5 |
| Q48–Q52 (reranking and indexes) | §5.6, §5.8–5.11 | Chapter 5, Q6, Q8–Q10, Q15 |
| Q53–Q57 (ingestion) | §6.3–6.7 | Chapter 6, Q3, Q4, Q12 |
| Q58–Q65 (retrieval, generation, evaluation) | §6.8–6.20 | Chapter 6, Q5–Q11, Q13–Q15 |
