# Chapter 5 — Embeddings and Vector Databases: Retrieval That Works

> **Level 5 of 12** · Estimated time: 1–1.5 weeks (12–15 hours, plus two to three hours of runtime) ·
> Prerequisites: Chapter 2 (transformers, sentence embeddings), Chapter 3 (tokenization), Chapter 4
> (paired comparisons and confidence intervals)
> **What you will build:** a retrieval benchmark on SciFact that compares BM25 written from scratch,
> three embedding models, learned sparse retrieval, hybrid fusion and cross-encoder reranking, all with
> confidence intervals; a fine-tuned embedding model; a chunking study; an approximate-nearest-neighbor
> benchmark on 100,000 vectors, with an inverted file, product quantization and a navigable graph written
> from scratch; a filtered-search experiment; and the same corpus loaded into Chroma and Qdrant, with
> listings for pgvector, Pinecone and Weaviate to run when you have a server or an account.

---

## Chapter at a Glance

Every retrieval-augmented system, from a support bot to an agent with long-term memory, starts with the
same question: given a query, which few pieces of text, out of millions, should the model see? If
retrieval misses the relevant passage, no prompt and no model can recover it. In production, many
answers that look like hallucinations turn out, on inspection, to be retrieval failures.

This chapter treats retrieval as an engineering discipline with three layers:

- **Representation.** How embedding models turn text into vectors, what their similarity scores mean, and
  where they fail (negation, rare terms, long inputs). Lexical retrieval (BM25) and learned sparse
  retrieval cover many of those failures, so production systems combine them.
- **Relevance.** Hybrid search, reranking and chunking decide what reaches the model. Each one is a
  decision you can measure. This chapter measures each one on a public benchmark, and compares systems
  on the same queries with paired confidence intervals, as in Chapter 4.
- **Infrastructure.** Approximate nearest-neighbor indexes (HNSW, IVF, product quantization) trade recall
  for speed and memory. Vector databases wrap those indexes with storage, filtering, updates and
  operations. You will see how six of them are built and when each is the right choice.

The experiments run on a laptop CPU. The retrieval benchmark is SciFact (5,183 abstracts and 300 test
claims), the vector-index benchmark uses 100,000 Wikipedia paragraphs, and every model is small enough to
download in minutes. The absolute numbers are specific to these datasets; the methods and the trade-offs
carry over to any corpus.

**Learning objectives.** By the end of this chapter you will be able to:

1. Explain how embedding models are trained with contrastive learning, in-batch negatives and hard
   negatives, and how encoder, decoder-based and static embedding models differ.
2. Choose similarity metrics correctly, and explain why similarity scores are not comparable across models.
3. Run embedding generation in production: query and document roles, truncation, batching, caching,
   versioning, quantization and Matryoshka truncation, and decide when to fine-tune.
4. Implement BM25, and explain when dense, sparse and learned sparse retrieval each win.
5. Build hybrid retrieval with rank fusion, add cross-encoder reranking, and decide with paired statistics
   whether each stage pays for itself.
6. Design a chunking strategy for a corpus and measure it.
7. Implement metadata filtering correctly, including multi-tenant and access-control filters.
8. Explain how HNSW, IVF, product quantization and disk-based indexes work, and tune them on recall,
   latency, memory and build time.
9. Describe the architecture and trade-offs of PostgreSQL with pgvector, FAISS, Qdrant, Pinecone, Weaviate
   and Chroma.
10. Choose and size a vector store for a given workload.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| How embedding models are trained (contrastive learning, negatives) | **CORE** | High |
| Similarity metrics, normalization, score scales | **CORE** | High |
| Embeddings in production: roles, truncation, caching, versioning | **CORE** | High |
| Quantization and Matryoshka embeddings | **ADVANCED** | Medium |
| BM25, dense and learned sparse retrieval | **CORE** | High |
| Hybrid search and rank fusion | **CORE** | High |
| Reranking: cross-encoders, late interaction, LLM rerankers | **CORE** | High |
| Chunking strategies | **CORE** | High |
| Metadata filtering and multi-tenancy | **CORE** | High |
| ANN indexes: HNSW, IVF, PQ | **CORE** | High |
| Disk-based and filtered ANN (DiskANN, ACORN) | **ADVANCED** | Medium |
| Vector database architecture and selection | **CORE** | High |
| Fine-tuning embedding models | **ADVANCED** | Medium |
| Theoretical limits of single-vector retrieval | **RESEARCH** | Low |

---

## 5.1 How Embedding Models Are Built

### From token vectors to one vector per text

Chapter 2 built word vectors (one vector per word, regardless of context) and then contextual token
vectors from a transformer, where the vector for "bank" depends on the sentence around it. Retrieval
needs something different: **one vector per text**, such that texts with related meanings land close
together. The obvious shortcut, averaging a pretrained model's token vectors, works poorly. Reimers and
Gurevych (2019) found that averaged BERT token vectors, and BERT's `[CLS]` vector, scored *worse* than
averaged GloVe word vectors on semantic similarity benchmarks. A model pretrained to predict masked tokens
has no reason to place similar sentences near each other.

The fix is to train for the property you want. An **embedding model** (a *bi-encoder*) is a transformer
followed by a pooling step that turns token vectors into one vector, usually followed by normalization
to unit length:

- **Mean pooling** averages the token vectors, ignoring padding. Sentence-BERT models such as
  `all-MiniLM-L6-v2` use it.
- **CLS pooling** takes the vector of the first token. BGE models use it.
- **Last-token pooling** takes the vector of the final token. Decoder-only models need it, because with
  causal attention only the last position has seen the whole text. Qwen3-Embedding uses the hidden
  state at the end-of-sequence token (Zhang et al., 2025).

What makes the pooled vector useful is the training objective.

### Contrastive learning

Training data for embedding models consists of pairs that should be close: a question and its answer, a
title and its article, a claim and the abstract that supports it. The objective is **contrastive**:
pull each query toward its positive document and push it away from other documents. Encode a batch of
N pairs, compute the N × N matrix of cosine similarities between every query and every document, and
treat each row as an N-way classification problem whose correct answer is on the diagonal:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp\left(s(q_i, d_i)/\tau\right)}{\sum_{j=1}^{N} \exp\left(s(q_i, d_j)/\tau\right)}
$$

This is the **InfoNCE** loss (van den Oord et al., 2018), also known as multiple-negatives ranking loss
(Henderson et al., 2017). Here $s$ is cosine similarity and $\tau$ is a temperature. Sentence
Transformers parametrizes it as a *scale* of $1/\tau$, with a default of 20 (so $\tau = 0.05$). The other
documents in the batch serve as negatives for free; these are **in-batch negatives**.

```mermaid
flowchart TB
    subgraph R1["Encode with shared weights"]
        direction LR
        Q["N queries"] --> E["Encoder, pooling,<br/>normalization"]
        D["N matching<br/>documents"] --> E
    end
    subgraph R2["Score and learn"]
        direction LR
        S["N x N cosine matrix:<br/>diagonal = positives,<br/>the rest = negatives"] --> L["Cross-entropy on each<br/>row, logits scaled<br/>by 1 / temperature"]
        L --> G["Gradient pulls each query<br/>to its document, pushes it<br/>from the others"]
    end
    R1 --> R2
```

*Figure 5.1 — Contrastive training with in-batch negatives. Every other document in the batch is a
negative for each query, so larger batches provide more negatives at no labeling cost.*

Reading the figure from top to bottom:

- **Encode.** Queries and documents go through the same encoder (shared weights). Some models prepend
  different instructions to queries and documents, but the network is one network.
- **Score.** The similarity matrix contains N positives on the diagonal and N(N − 1) negatives off it.
  A batch of 256 pairs gives each query 255 negatives without anyone labeling them.
- **Learn.** Cross-entropy per row turns similarities into a softmax over the batch. The gradient is
  largest for negatives the model currently scores close to the positive, because those carry most of the
  softmax probability. Easy negatives contribute almost nothing.

The listing below computes the loss by hand on a batch of four question–answer pairs, then adds a **hard
negative**: a document about the same topic as query 0 that does not answer it.

```python
"""infonce.py — the contrastive loss behind embedding models, computed by hand on a batch of real pairs."""
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

pairs = [("How do statins work?",
          "Statins block HMG-CoA reductase, an enzyme the liver uses to make cholesterol."),
         ("What causes ocean tides?",
          "Tides are caused by the gravitational pull of the Moon and the Sun."),
         ("Is coffee bad for the heart?",
          "Moderate coffee drinking is not linked to higher cardiovascular risk."),
         ("How do vaccines create immunity?",
          "Vaccines expose the immune system to an antigen so it forms memory cells.")]
# on topic, but answers none of the questions:
hard_negative = "Statins are among the most prescribed drugs, taken by millions of adults."

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
queries = model.encode([q for q, _ in pairs], convert_to_tensor=True)         # unit vectors
docs = model.encode([d for _, d in pairs] + [hard_negative], convert_to_tensor=True)
target = torch.arange(len(pairs))                                            # query i's answer is document i

cosine = queries @ docs[:len(pairs)].T                                       # in-batch negatives only
print("cosine similarity, queries x documents:\n", cosine.numpy().round(2))
for scale in (1.0, 20.0, 50.0):                                              # scale = 1 / temperature
    loss = F.cross_entropy(scale * cosine, target)
    p = (scale * cosine).softmax(1).diagonal()
    print(f"scale {scale:>4.0f}: loss {loss.item():.3g}, "
          f"probability of the right document {p.numpy().round(4)}")

with_hard = queries @ docs.T                                                 # plus the hard negative
print(f"query 0 vs its answer {with_hard[0, 0]:.2f}, vs the hard negative {with_hard[0, -1]:.2f}; "
      f"loss at scale 20 rises from {F.cross_entropy(20 * cosine, target).item():.3g} "
      f"to {F.cross_entropy(20 * with_hard, target).item():.3g}")
```

Output from our run:

```text
cosine similarity, queries x documents:
 [[ 0.74  0.03  0.07  0.11]
 [ 0.06  0.81 -0.12  0.09]
 [ 0.16 -0.07  0.65 -0.01]
 [ 0.14  0.15 -0.09  0.71]]
scale    1: loss 0.924, probability of the right document [0.3942 0.4254 0.3824 0.3864]
scale   20: loss 2.31e-05, probability of the right document [1.     1.     0.9999 1.    ]
scale   50: loss 0, probability of the right document [1. 1. 1. 1.]
query 0 vs its answer 0.74, vs the hard negative 0.68; loss at scale 20 rises from 2.31e-05 to 0.0757
```

Three lessons are in these numbers:

- **The diagonal dominates, so random negatives are easy.** Every query is far more similar to its own
  answer (0.65 to 0.81) than to the other documents (−0.12 to 0.16). At scale 20 the loss is 0.00002:
  this batch would teach the model almost nothing.
- **Temperature controls how hard the model must work.** At scale 1, the same perfect ranking still
  gives a loss of 0.92, because a cosine gap of 0.6 becomes only a probability of 0.38 to 0.43 for the
  right document. A low temperature (high scale) sharpens the softmax so the loss focuses on near misses.
  Too high a scale and the loss is zero for anything already ranked correctly, as at scale 50, where it
  rounds to exactly 0.
- **Hard negatives carry the signal.** The hard negative scores 0.68 against the correct answer's 0.74,
  and the loss rises from 0.00002 to 0.076, more than 3,000 times higher. Training on near misses is what
  teaches a model the difference between "about statins" and "answers how statins work".

### Negatives, data and training recipes

Most of what separates a strong embedding model from a weak one is the choice of training pairs and
negatives:

- **Batch size.** More in-batch negatives make the task harder and the model better, so recipes use
  batches of thousands. *GradCache* (Gao et al., 2021) splits a large batch into mini-batches for the
  backward pass so the memory cost is that of the mini-batch; Sentence Transformers exposes it as
  `CachedMultipleNegativesRankingLoss`, which §5.3 uses.
- **Hard negative mining.** Dense Passage Retrieval (Karpukhin et al., 2020) added BM25 results that do
  not contain the answer as negatives. Later recipes mine negatives with an earlier version of the model
  itself.
- **False negatives.** A "negative" that is actually relevant teaches the model the wrong thing. Mined
  negatives are often filtered with a cross-encoder (§5.6), and batch samplers avoid putting duplicate
  texts in the same batch.
- **Two-stage training.** Models such as E5 (Wang et al., 2022), GTE (Li et al., 2023) and BGE (Xiao
  et al., 2023) first train contrastively on hundreds of millions of weakly related pairs mined from the
  web (title–body, question–answer, citation pairs), then fine-tune on smaller labeled datasets with hard
  negatives. Some recipes add distillation from a cross-encoder's scores, or synthetic training data
  generated by an LLM (Wang et al., 2024).

### Model families

| Family | Examples | How it works | Strengths | Costs |
|--------|----------|--------------|-----------|-------|
| Encoder bi-encoders | all-MiniLM-L6-v2, BGE, E5, GTE | BERT-style encoder, mean or CLS pooling | Fast enough for CPU, mature tooling | Short inputs (256–512 tokens is common); below LLM-based embedders on hard tasks |
| Decoder-based (LLM) embedders | E5-Mistral, Qwen3-Embedding (0.6B–8B) | LLM backbone, last-token pooling, instructions | Top benchmark quality, long inputs, many languages, task instructions | Billions of parameters instead of tens of millions; larger vectors |
| Static embeddings | static-retrieval-mrl-en-v1, Model2Vec | A learned vector per token, averaged; no attention | 50–170× faster than small transformers on our CPU (§5.3) | Lower quality; no word order, so no negation |
| Learned sparse | SPLADE | Vocabulary-sized vector with a few hundred non-zero weights | Exact term matching plus expansion; uses inverted indexes | Larger index than BM25 (§5.4) |
| Multi-vector | ColBERT | One vector per token; late interaction | Strong out of domain | One stored vector per token, so a much larger index (§5.6) |

Hosted APIs (OpenAI, Cohere, Voyage, Google and others) sell the same kinds of models behind an endpoint.
They remove the serving burden, but your corpus and queries leave your network, and changing provider
means re-embedding everything (§5.3).

### Benchmarks: MTEB and its limits

The **Massive Text Embedding Benchmark** (MTEB; Muennighoff et al., 2022) scores models on many tasks:
retrieval, reranking, classification, clustering, semantic similarity and more. Its retrieval tasks come
largely from BEIR (Thakur et al., 2021), including the SciFact dataset this chapter uses. Read the
leaderboard with three caveats:

1. **The overall average mixes tasks.** A model that excels at classification can rank high overall and
   be mediocre at retrieval. Look at the retrieval columns, and at datasets similar to yours.
2. **Training data overlaps with benchmarks.** Many models are trained on the training splits of the
   benchmark datasets, and some on data that resembles the test sets. Treat small leaderboard gaps as
   noise.
3. **Your data is not the benchmark.** Domain, language, document length and query style change rankings.
   The only reliable number comes from your own queries with relevance judgments, which is what §5.14's
   first lab builds.

An evaluation harness should also be validated: §5.3 reproduces the SciFact score that the
`bge-small-en-v1.5` model card reports (nDCG@10 of 71.3), which confirms that the metric code is right
before anything is compared with it.

### A limit of single-vector retrieval

Weller et al. (2025) used results on the sign-rank of matrices to show that the embedding dimension
limits which top-k result sets single-vector retrieval can produce. For a given dimension d, some
combinations of relevant documents cannot be returned by any query vector. They built a simple dataset
(LIMIT) of queries such as "who likes apples?" over short profiles, where each query's relevant set is an
arbitrary combination of documents, and state-of-the-art embedding models performed poorly on it. The
practical reading: queries whose answer is a combination of attributes ("A and B but not C") strain any
single-vector model. The bound does not apply to cross-encoders or multi-vector models, and very
high-dimensional sparse representations loosen it. On LIMIT, BM25 did very well, which the authors
attribute to its higher dimensionality, and a multi-vector model beat the single-vector ones while still
falling far short of solving the task. That is one more reason production retrieval is a pipeline rather
than one embedding lookup.

> [!IMPORTANT]
> **Interview focus:** "How are embedding models trained, and why do hard negatives matter?" Describe a
> bi-encoder (transformer, pooling, normalization) trained with a contrastive InfoNCE loss over in-batch
> negatives, with the temperature as a knob. Explain that random in-batch negatives become easy quickly, so
> the gradient comes from hard negatives (mined with BM25 or the model itself), that false negatives must
> be filtered, and that large batches (GradCache) add negatives cheaply. Mention the two-stage recipe
> (weakly supervised pre-training, then supervised fine-tuning) and that MTEB averages hide domain
> differences, so you evaluate on your own data.

---

## 5.2 Similarity Metrics

### Three ways to compare two vectors

Retrieval ranks documents by a similarity (or distance) between the query vector $q$ and each document
vector $d$. Three functions cover nearly every system:

$$
\text{dot}(q, d) = q \cdot d, \qquad
\cos(q, d) = \frac{q \cdot d}{\lVert q \rVert \, \lVert d \rVert}, \qquad
\text{L2}(q, d) = \lVert q - d \rVert
$$

The dot product grows with both the angle between the vectors and their lengths. Cosine similarity keeps
only the angle. Euclidean (L2) distance is a distance, so smaller is better, and it mixes angle and length.
They are linked by one identity:

$$
\lVert q - d \rVert^2 = \lVert q \rVert^2 + \lVert d \rVert^2 - 2\, q \cdot d
$$

When every vector has unit length, the identity becomes $\lVert q - d \rVert^2 = 2 - 2\cos(q, d)$ and the
dot product *equals* cosine similarity. All three then produce the same ranking. This is why most
embedding models normalize their output and most systems store unit vectors and search by inner product:
it is the cheapest of the three to compute, with no square roots or divisions.

### Measuring it: three models, five sentences

The listing scores one query against five documents with all three functions, for two normalized models
and one that is not normalized. The documents include a paraphrase, its negation, a one-word document, a
long on-topic sentence and an unrelated sentence.

```python
"""similarity.py — cosine, dot product and Euclidean distance on real embeddings, normalized or not."""
import numpy as np
from sentence_transformers import SentenceTransformer

query = "Statins lower cholesterol."
docs = ["Statin therapy reduces LDL cholesterol levels.",
        "Statin therapy does not reduce LDL cholesterol levels.",              # the negation
        "Statins.",                                                          # one word
        "High cholesterol raises the risk of heart disease, and statins are among the most widely "
        "prescribed drugs for lowering it in adults.",                        # long, on topic
        "The stock market fell sharply after the interest rate announcement."]  # unrelated

for name in ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5",
             "sentence-transformers/static-retrieval-mrl-en-v1"):
    model = SentenceTransformer(name, device="cpu")
    q, D = model.encode(query), model.encode(docs)
    cosine = D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))
    dot = D @ q
    euclidean = np.linalg.norm(D - q, axis=1)
    print(f"{name.split('/')[1]}: vector lengths {np.linalg.norm(q):.2f} (query), "
          + " ".join(f"{n:.2f}" for n in np.linalg.norm(D, axis=1)))
    for c, p, e, text in zip(cosine, dot, euclidean, docs):
        print(f"  cosine {c:6.3f}   dot {p:7.3f}   euclidean {e:6.3f}   {text[:52]}")
    by_cosine = np.argsort(-cosine)
    agree = (by_cosine == np.argsort(-dot)).all() and (by_cosine == np.argsort(euclidean)).all()
    print(f"  the three metrics rank the documents identically: {agree}")
```

Output from our run:

```text
all-MiniLM-L6-v2: vector lengths 1.00 (query), 1.00 1.00 1.00 1.00 1.00
  cosine  0.893   dot   0.893   euclidean  0.462   Statin therapy reduces LDL cholesterol levels.
  cosine  0.832   dot   0.832   euclidean  0.580   Statin therapy does not reduce LDL cholesterol level
  cosine  0.762   dot   0.762   euclidean  0.691   Statins.
  cosine  0.851   dot   0.851   euclidean  0.547   High cholesterol raises the risk of heart disease, a
  cosine  0.035   dot   0.035   euclidean  1.389   The stock market fell sharply after the interest rat
  the three metrics rank the documents identically: True
bge-small-en-v1.5: vector lengths 1.00 (query), 1.00 1.00 1.00 1.00 1.00
  cosine  0.928   dot   0.928   euclidean  0.380   Statin therapy reduces LDL cholesterol levels.
  cosine  0.870   dot   0.870   euclidean  0.510   Statin therapy does not reduce LDL cholesterol level
  cosine  0.863   dot   0.863   euclidean  0.524   Statins.
  cosine  0.860   dot   0.860   euclidean  0.528   High cholesterol raises the risk of heart disease, a
  cosine  0.542   dot   0.542   euclidean  0.957   The stock market fell sharply after the interest rat
  the three metrics rank the documents identically: True
static-retrieval-mrl-en-v1: vector lengths 166.73 (query), 147.05 122.72 268.52 70.96 105.11
  cosine  0.686   dot 16817.369   euclidean 125.642   Statin therapy reduces LDL cholesterol levels.
  cosine  0.685   dot 14012.830   euclidean 121.788   Statin therapy does not reduce LDL cholesterol level
  cosine  0.840   dot 37614.352   euclidean 157.069   Statins.
  cosine  0.669   dot 7918.945   euclidean 130.365   High cholesterol raises the risk of heart disease, a
  cosine -0.028   dot -496.898   euclidean 199.596   The stock market fell sharply after the interest rat
  the three metrics rank the documents identically: False
```

What the numbers show:

- **With unit vectors the metrics agree, exactly as the identity predicts.** For MiniLM, a cosine of
  0.893 gives a Euclidean distance of $\sqrt{2 - 2 \times 0.893} = 0.462$, which is what the listing
  printed. Choosing between them is a matter of speed, not quality.
- **Without normalization they disagree.** The static model's vectors range in length from 71 to 269,
  because averaging many token vectors shrinks the result: the long sentence has the shortest vector and
  the one-word document the longest. The dot product therefore puts "Statins." first by a factor of more
  than two, and Euclidean distance, which mixes direction and length, ranks the *negated* sentence first.
  The model was trained for cosine similarity (its `similarity_fn_name` is `cosine`), so cosine is the
  right choice for it. Use the function the model was trained with.
- **Negation barely moves the score.** "Statin therapy does not reduce LDL cholesterol levels" scores
  0.832 with MiniLM and 0.870 with BGE, above the on-topic one-word document for both models and above
  the long on-topic sentence for BGE. For the static model, which averages token vectors and ignores word
  order, the claim and its negation score 0.686 and 0.685. Embeddings encode *topic* far more strongly
  than *truth*. Section 5.6 shows that a reranker reading query and document together ranks the negation
  lower but still judges it relevant, and why that is correct.
- **Scores are not comparable across models.** The unrelated sentence about the stock market scores 0.035
  with MiniLM and 0.542 with BGE. A threshold of 0.5 means "related" for one model and "unrelated" for
  the other. The training temperature largely sets how spread out a model's scores are: BGE's model card
  explains that its models were trained with a temperature of 0.01, so their scores fall mostly between
  about 0.6 and 1 (the card says version 1.5, used here, alleviates this), and that only the relative
  order of scores matters. With the static model, even the paraphrase scores only 0.69.

### Choosing and using a metric

1. **Use the metric the model was trained with.** Model cards say which, and Sentence Transformers
   records it as `model.similarity_fn_name`. Dense retrieval models almost always use cosine; SPLADE uses
   the dot product (§5.4).
2. **Normalize once, at write time.** Store unit vectors and search by inner product. Some databases do
   this for you: Qdrant normalizes vectors on insert when a collection uses cosine distance.
3. **Learn each system's operator.** pgvector, for example, uses `<->` for L2 distance, `<#>` for the
   *negative* inner product (so that ascending order is best-first) and `<=>` for cosine distance,
   which is 1 minus cosine similarity. Chroma and Pinecone also return distances or scores whose direction
   depends on the metric. Read the documentation once and write a test.
4. **Do not hard-code similarity thresholds.** Thresholds depend on the model, so they break when the
   model changes. Prefer a top-k cutoff followed by a reranker, or calibrate a threshold on labeled pairs
   for each model version and store it with the version.

The unnormalized dot product, or *maximum inner product search* (MIPS), is not a distance (a vector is not
necessarily its own nearest neighbor), and some index structures assume a true metric. A standard trick
appends one extra dimension to every vector so that inner products become Euclidean distances (Bachrach
et al., 2014). With normalized vectors the problem does not arise.

### Common mistakes

- **Mixing vector spaces.** Vectors from two models, or two versions of one model, are not comparable even
  when they have the same dimension. An index that holds both returns nonsense for half its rows.
- **Building an L2 index for a cosine model without normalizing.** Rankings then depend on vector length,
  as the static model above showed.
- **Copying a threshold from a blog post.** A score of 0.8 means different things for different models.
- **Treating similarity as agreement.** A retrieved passage can contradict the query, as SciFact's claim
  pairs show in §5.12. Downstream components must check what the evidence says.

> [!IMPORTANT]
> **Interview focus:** "Cosine, dot product or Euclidean distance: which would you use?" Use what the
> model was trained with, usually cosine. Normalize vectors once and then search with inner product,
> because on unit vectors all three metrics give identical rankings ($\lVert q - d \rVert^2 = 2 - 2\cos$)
> and inner product is the cheapest. The dot product only differs from cosine when vectors are not
> normalized, and then it favors long vectors. Add that scores are not comparable across models, that
> thresholds must be calibrated per model version, and that high similarity does not mean the document
> agrees with the query (negation).

---

## 5.3 Generating Embeddings in Practice

### The path from text to vector

```mermaid
flowchart LR
    A["Text and its role:<br/>query or document"] --> B["Add the role's<br/>prompt, if the<br/>model uses one"]
    B --> C["Tokenize; drop<br/>every token past<br/>max_seq_length"]
    C --> D["Transformer,<br/>pooling,<br/>normalization"]
```

*Figure 5.2 — What happens when you call an embedding model. Two of the four steps change the input
silently: the role prompt and the truncation.*

Each step has a production consequence:

- **Role.** Retrieval is usually *asymmetric*: short queries are matched against long documents. Many
  models are trained with a different prefix for each side: E5 expects `query: ` and `passage: `, BGE
  recommends an instruction in front of short queries, and Qwen3-Embedding takes a task instruction with
  each query. Sentence Transformers applies a model's configured prompts through `encode_query` and
  `encode_document`, but only if the model's configuration declares them. `bge-small-en-v1.5` does not,
  so its recommended query instruction must be passed explicitly.
- **Prompt.** The prompt is part of the input. Changing it changes every vector, so it belongs in the
  index's version metadata together with the model name.
- **Truncation.** Every model has a maximum input length, and the tokenizer simply drops what does not
  fit. `all-MiniLM-L6-v2` reads 256 tokens and `bge-small-en-v1.5` reads 512. In SciFact, 72% of the
  abstracts are longer than 256 tokens (the mean is 338) and 9% are longer than 512, so MiniLM never sees
  the end of most of them. Nothing fails; the vectors simply describe less of the text. Section 5.7
  measures what that costs.
- **Pooling and normalization** were covered in §5.1. Check whether the model normalizes its output
  (`all-MiniLM-L6-v2` and BGE do; the static model used here does not) before choosing an index metric
  (§5.2).

### Caching and versioning

Embedding a corpus is the slowest step in building an index, so compute each vector once. The helper
module below loads SciFact, implements the two metrics this chapter reports, and caches embeddings on disk
under a key that covers everything that determines a vector: the model, the role, the prompt and the
exact texts.

```python
"""scifact.py — the SciFact benchmark, nDCG@10 and Recall@100, and an embedding cache keyed by content."""
import hashlib
import math
from pathlib import Path

import numpy as np
from datasets import load_dataset

CACHE = Path("cache")


def load_scifact():
    """Corpus ids and texts, the 300 test queries {qid: text} and their judgments {qid: {doc_id: grade}}."""
    corpus = load_dataset("mteb/scifact", "corpus")["corpus"]
    queries = {str(r["_id"]): r["text"] for r in load_dataset("mteb/scifact", "queries")["queries"]}
    qrels = {}
    for r in load_dataset("mteb/scifact", "default")["test"]:
        qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    doc_ids = [str(r["_id"]) for r in corpus]
    docs = [f"{r['title']} {r['text']}".strip() for r in corpus]      # title + abstract, as MTEB does
    return doc_ids, docs, {qid: queries[qid] for qid in qrels}, qrels


def ndcg_at_k(ranking, relevant, k=10):
    """DCG of the ranking divided by the DCG of a perfect ranking, with linear gains (trec_eval, MTEB)."""
    dcg = sum(relevant.get(doc, 0) / math.log2(rank + 2) for rank, doc in enumerate(ranking[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return dcg / sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))


def recall_at_k(ranking, relevant, k=100):
    return sum(doc in relevant for doc in ranking[:k]) / len(relevant)


def evaluate(scores, doc_ids, qids, qrels):
    """Per-query nDCG@10 and Recall@100 from a (queries x documents) score matrix."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :100]
    rankings = [[doc_ids[j] for j in row] for row in top]
    return (np.array([ndcg_at_k(r, qrels[q]) for r, q in zip(rankings, qids)]),
            np.array([recall_at_k(r, qrels[q]) for r, q in zip(rankings, qids)]))


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def embed(model_name, texts, kind="document", prompt=None):
    """Embed texts once; the cache key covers the model, the role, the prompt and every text."""
    key = hashlib.sha256(repr((model_name, kind, prompt, texts)).encode()).hexdigest()[:16]
    path = CACHE / f"{model_name.split('/')[-1]}-{kind}-{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer          # load the model only on a cache miss
    model = SentenceTransformer(model_name, device="cpu")
    encode = model.encode_query if kind == "query" else model.encode_document
    vectors = encode(texts, prompt=prompt, batch_size=32, convert_to_numpy=True)
    CACHE.mkdir(exist_ok=True)
    np.save(path, vectors)
    return vectors
```

Notes on the module:

- **`load_scifact`** joins each abstract's title and text the way MTEB does, so that scores are comparable
  with published ones, and keeps only the 300 test claims that have relevance judgments.
- **`ndcg_at_k`** is *normalized discounted cumulative gain*: each relevant document found at rank $r$
  contributes $1/\log_2(r + 1)$, and the sum is divided by the best achievable sum, so 1.0 means a perfect
  ranking. It rewards putting relevant documents near the top, which is what matters when only the top
  few reach an LLM. **`recall_at_k`** asks a different question: did the relevant documents make it into
  the top 100 at all? It bounds what a reranker (§5.6) can fix.
- **`evaluate`** returns *per-query* scores rather than averages, so two systems can be compared on the
  same queries with the paired bootstrap from Chapter 4.
- **`embed`** loads the model only when the cache misses. Any change to the model name, role, prompt or
  any text produces a new key, so a stale vector is never reused by accident.

In production the same idea becomes a schema: store each vector with its chunk's content hash, the
model name and revision, the prompt template, the dimension and whether it is normalized. Then the
system can re-embed only the chunks whose content changed, and can refuse to compare vectors from
different models.

### Measuring it: three embedding models on SciFact

SciFact (Wadden et al., 2020) pairs scientific claims with the abstracts that support or refute them.
Its queries are claims rather than questions, such as "Statins decrease blood cholesterol.", which makes
it a good test of whether a model matches meaning rather than question words. The listing compares a
small Sentence-BERT model, a stronger BGE model with and without its query instruction, and a static
model. It also measures what happens when vectors are cut short, which §5.3's next subsection explains.

```python
"""dense_eval.py — three embedding models on SciFact: quality, speed, query prompts and shorter vectors."""
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from eval_stats import bootstrap_ci, paired_bootstrap_diff
from scifact import embed, evaluate, load_scifact, normalize

doc_ids, docs, queries, qrels = load_scifact()
qids, qtexts = list(queries), list(queries.values())
MINILM, BGE, STATIC = ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5",
                       "sentence-transformers/static-retrieval-mrl-en-v1")
BGE_PROMPT = "Represent this sentence for searching relevant passages: "    # from the BGE model card


def score(label, Q, D, dims=None):
    Q, D = (Q[:, :dims], D[:, :dims]) if dims else (Q, D)                  # keep the first `dims` numbers
    ndcg, recall = evaluate(normalize(Q) @ normalize(D).T, doc_ids, qids, qrels)
    mean, lo, hi = bootstrap_ci(ndcg)
    print(f"  {label:<34} nDCG@10 {mean:.3f} ({lo:.3f}-{hi:.3f})   Recall@100 {recall.mean():.3f}")
    return ndcg


for name in (MINILM, BGE, STATIC):
    model = SentenceTransformer(name, device="cpu")
    start = time.perf_counter()
    model.encode_document(docs[:256], batch_size=32)
    print(f"{name}: {256 / (time.perf_counter() - start):,.0f} abstracts/s on this CPU, "
          f"{model.get_sentence_embedding_dimension()} dimensions")

D_minilm, D_bge, D_static = (embed(m, docs) for m in (MINILM, BGE, STATIC))
print("\nRetrieval quality, 300 test queries (95% bootstrap CI):")
minilm = score("all-MiniLM-L6-v2", embed(MINILM, qtexts, "query"), D_minilm)
bge_plain = score("bge-small-en-v1.5, no prompt", embed(BGE, qtexts, "query"), D_bge)
bge = score("bge-small-en-v1.5, query prompt", embed(BGE, qtexts, "query", BGE_PROMPT), D_bge)
static = score("static-retrieval-mrl-en-v1", embed(STATIC, qtexts, "query"), D_static)
diff, lo, hi, _ = paired_bootstrap_diff(bge_plain, bge)
print(f"  query prompt effect on bge: {diff:+.3f} nDCG@10 (95% CI {lo:+.3f} to {hi:+.3f})")

print("\nTruncated vectors (first d dimensions, renormalized):")
Q_static, Q_minilm = embed(STATIC, qtexts, "query"), embed(MINILM, qtexts, "query")
for d in (1024, 512, 256, 128, 64):
    score(f"static-retrieval-mrl, d={d}", Q_static, D_static, d)
for d in (384, 192, 96, 48):
    score(f"all-MiniLM-L6-v2, d={d}", Q_minilm, D_minilm, d)
```

Output from our run (speeds are for one six-core laptop CPU and will differ on your machine):

```text
sentence-transformers/all-MiniLM-L6-v2: 27 abstracts/s on this CPU, 384 dimensions
BAAI/bge-small-en-v1.5: 8 abstracts/s on this CPU, 384 dimensions
sentence-transformers/static-retrieval-mrl-en-v1: 1,369 abstracts/s on this CPU, 1024 dimensions

Retrieval quality, 300 test queries (95% bootstrap CI):
  all-MiniLM-L6-v2                   nDCG@10 0.645 (0.599-0.690)   Recall@100 0.925
  bge-small-en-v1.5, no prompt       nDCG@10 0.720 (0.677-0.762)   Recall@100 0.953
  bge-small-en-v1.5, query prompt    nDCG@10 0.713 (0.669-0.756)   Recall@100 0.942
  static-retrieval-mrl-en-v1         nDCG@10 0.593 (0.546-0.641)   Recall@100 0.905
  query prompt effect on bge: -0.007 nDCG@10 (95% CI -0.021 to +0.006)

Truncated vectors (first d dimensions, renormalized):
  static-retrieval-mrl, d=1024       nDCG@10 0.593 (0.546-0.641)   Recall@100 0.905
  static-retrieval-mrl, d=512        nDCG@10 0.575 (0.527-0.622)   Recall@100 0.899
  static-retrieval-mrl, d=256        nDCG@10 0.564 (0.516-0.613)   Recall@100 0.890
  static-retrieval-mrl, d=128        nDCG@10 0.535 (0.485-0.584)   Recall@100 0.855
  static-retrieval-mrl, d=64         nDCG@10 0.459 (0.411-0.507)   Recall@100 0.810
  all-MiniLM-L6-v2, d=384            nDCG@10 0.645 (0.599-0.690)   Recall@100 0.925
  all-MiniLM-L6-v2, d=192            nDCG@10 0.614 (0.568-0.659)   Recall@100 0.910
  all-MiniLM-L6-v2, d=96             nDCG@10 0.553 (0.505-0.602)   Recall@100 0.879
  all-MiniLM-L6-v2, d=48             nDCG@10 0.440 (0.392-0.490)   Recall@100 0.787
```

Reading the results:

- **The validation check passes.** `bge-small-en-v1.5` with its query instruction scores 0.713, and its
  model card reports 71.3 on MTEB's SciFact. The harness computes the same metric as the benchmark, so
  the other numbers can be trusted.
- **The query instruction made no measurable difference here.** Without it, BGE scored 0.720; the paired
  difference is −0.007 with a confidence interval from −0.021 to +0.006, which includes zero. BGE's model
  card says version 1.5 was trained to work well without the instruction and recommends choosing
  whichever setting performs better on your own task. That is the right policy for any prompt choice.
  This chapter keeps the instruction, as the card recommends for short queries; both choices are
  defensible.
- **Quality costs compute.** BGE beats MiniLM by about 0.07 nDCG but embeds about 3.4 times fewer
  abstracts per second, partly because it has twice as many layers and partly because it reads up to 512
  tokens instead of 256. The static model loses another 0.05 against MiniLM but is about 50 times faster:
  it embedded the whole corpus in under four seconds, where BGE needs about eleven minutes on this CPU.
- **Recall@100 is high for every model** (0.905 to 0.953). Even the weakest model usually places the
  relevant abstract somewhere in the top 100, so most of the remaining gap is in the *order* of the top
  candidates. Improving that order is the job of fusion and reranking (§5.5–5.6).

These are CPU numbers with batches of 32. On a GPU, transformer models run many times faster, and on
CPUs, exporting the model to ONNX or OpenVINO (both supported as Sentence Transformers
backends) typically speeds it up. Measure on your own hardware before choosing.

### Shorter vectors: Matryoshka embeddings

Memory and search cost grow with the number of dimensions, so it is tempting to keep only the first few.
For an ordinary model that throws information away, because the model spread information across all
dimensions. **Matryoshka Representation Learning** (Kusupati et al., 2022) changes the training objective:
the loss is applied to several nested prefixes of the vector at once (for example the first 64, 128, …,
1,024 dimensions), so the earliest dimensions learn to carry the most information. Any prefix is then a
usable, smaller embedding. `static-retrieval-mrl-en-v1` was trained this way; `all-MiniLM-L6-v2` was not.

The second half of the output measures exactly this. Expressed as a share of each model's full-length
nDCG@10:

| Vector size (share of full length) | Matryoshka model | Ordinary model |
|------------------------------------|------------------|----------------|
| 1/2 (512 of 1,024; 192 of 384) | 97% | 95% |
| 1/4 (256; 96) | 95% | 86% |
| 1/8 (128; 48) | 90% | 68% |
| 1/16 (64; —) | 77% | — |

At half length the difference is small; at a quarter or an eighth it is large. A Matryoshka model lets you
choose the trade-off at indexing time, or use short vectors for a fast first pass and full vectors to
re-score the top candidates. OpenAI's `text-embedding-3` models expose the same idea through a
`dimensions` parameter.

### Quantization: fewer bits per dimension

Instead of fewer dimensions, you can store fewer bits per dimension. **Scalar quantization** maps each
dimension's range of values onto 256 levels, one byte instead of four. **Binary quantization** keeps only
the sign of each dimension, one bit instead of 32, and ranks documents by how many signs they share with
the query (the Hamming distance). The listing measures both on the BGE vectors.

```python
"""quantize_eval.py — float32, 8-bit and 1-bit embeddings on SciFact: memory per vector against quality."""
import numpy as np

from eval_stats import bootstrap_ci, paired_bootstrap_diff
from scifact import embed, evaluate, load_scifact

doc_ids, docs, queries, qrels = load_scifact()
qids = list(queries)
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
D, Q = embed(BGE, docs), embed(BGE, list(queries.values()), "query", BGE_PROMPT)    # unit vectors

low, step = D.min(0), (D.max(0) - D.min(0)) / 255                     # per-dimension range, from the corpus
D8 = np.round((D - low) / step).astype(np.uint8)                         # 1 byte per dimension
D8_decoded = D8 * step + low                                             # what the engine computes with
D1, Q1 = np.where(D > 0, 1.0, -1.0), np.where(Q > 0, 1.0, -1.0)           # keep only the sign: 1 bit each


def rescore(coarse, fine, depth=40):
    """Re-rank each query's top `depth` by a finer score; everything else stays below them."""
    out = coarse - coarse.max(1, keepdims=True) - 1e6
    rows, top = np.arange(len(coarse))[:, None], np.argsort(-coarse, axis=1)[:, :depth]
    out[rows, top] = fine[rows, top]
    return out


runs = {"float32": (Q @ D.T, D.shape[1] * 4),
        "8-bit (scalar quantization)": (Q @ D8_decoded.T, D8.shape[1]),
        "binary (Hamming ranking)": (Q1 @ D1.T, np.packbits(D > 0, axis=1).shape[1]),
        "binary, top 40 rescored": (rescore(Q1 @ D1.T, Q @ D1.T), np.packbits(D > 0, axis=1).shape[1])}
base = evaluate(runs["float32"][0], doc_ids, qids, qrels)[0]
print(f"{'vectors':<28}{'bytes':>5}   {'nDCG@10 (95% CI)':<19}   R@100   change vs float32 (95% CI)")
for label, (scores, nbytes) in runs.items():
    ndcg, recall = evaluate(scores, doc_ids, qids, qrels)
    mean, lo, hi = bootstrap_ci(ndcg)
    diff, dlo, dhi, _ = paired_bootstrap_diff(base, ndcg)
    print(f"{label:<28}{nbytes:>5}   {mean:.3f} ({lo:.3f}-{hi:.3f})   {recall.mean():.3f}   "
          f"{diff:+.3f} ({dlo:+.3f} to {dhi:+.3f})")
```

Output from our run:

```text
vectors                     bytes   nDCG@10 (95% CI)      R@100   change vs float32 (95% CI)
float32                      1536   0.713 (0.669-0.756)   0.942   +0.000 (+0.000 to +0.000)
8-bit (scalar quantization)   384   0.713 (0.669-0.755)   0.942   -0.000 (-0.001 to +0.000)
binary (Hamming ranking)       48   0.626 (0.579-0.674)   0.890   -0.087 (-0.115 to -0.059)
binary, top 40 rescored        48   0.660 (0.614-0.705)   0.890   -0.053 (-0.076 to -0.031)
```

- **8-bit scalar quantization is free here.** Vectors shrink four times and nDCG@10 does not change
  (the difference is −0.000, with a confidence interval of −0.001 to +0.000).
- **Binary quantization costs quality.** Vectors shrink 32 times, to 48 bytes, and nDCG@10 drops by 0.087.
  Recall@100 drops from 0.942 to 0.890.
- **Rescoring recovers part of the loss.** Ranking the binary shortlist of 40 again with the float query
  against the same 1-bit document vectors, so the stored index stays at 48 bytes per vector, cuts the
  loss to 0.053. This is the rescoring step described by Shakir et al. (2024), who retained about 96% of
  float32 quality on MTEB's retrieval tasks with a 1,024-dimensional model; we kept 93%. They also
  describe a layout that keeps the binary vectors in memory and rescores the shortlist with 8-bit vectors
  read from disk. How much quality survives varies by model, so measure on your own data before relying
  on binary vectors.

One pitfall cost us real time. Our first version of this listing used Sentence Transformers'
`quantize_embeddings` to produce int8 codes and multiplied the codes directly, query codes times document
codes. nDCG@10 fell to 0.659, a loss of 0.054 that had nothing to do with precision. Scalar quantization
is an *affine* map: the code is $\text{round}((x - \text{low}) / \text{step})$, with a different offset
`low` for each dimension, and the dot product of two offset codes is not proportional to the dot product
of the vectors. Engines either decode the codes (`code × step + low`, as the listing does) or correct the
product with stored per-vector terms. If you implement quantization yourself, test the ranking against
full precision.

### When to fine-tune an embedding model

General-purpose models are trained on web data. If your domain has its own vocabulary (law, medicine,
internal product names, code) a model adapted to it can retrieve noticeably better. The listing fine-tunes
`all-MiniLM-L6-v2` on SciFact's *training* claims, which are disjoint from the 300 test claims, using the
contrastive loss from §5.1. `CachedMultipleNegativesRankingLoss` gives each step 31 in-batch negatives
while holding activations for only 8 pairs at a time. The `NO_DUPLICATES` batch sampler keeps a claim
with several relevant abstracts from appearing twice in one batch, where each copy's relevant abstract
would be scored as a negative for the other copy.

```python
"""finetune_embedder.py — adapt all-MiniLM-L6-v2 to SciFact with in-batch negatives; test on new claims."""
from datasets import Dataset, load_dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.training_args import BatchSamplers

from eval_stats import bootstrap_ci, paired_bootstrap_diff
from scifact import embed, evaluate, load_scifact, normalize

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
doc_ids, docs, queries, qrels = load_scifact()                     # the 300 test claims: never trained on
text_of = dict(zip(doc_ids, docs))
claims = {str(r["_id"]): r["text"] for r in load_dataset("mteb/scifact", "queries")["queries"]}
train = load_dataset("mteb/scifact", "default")["train"]
pairs = Dataset.from_dict({"anchor": [claims[str(r["query-id"])] for r in train],
                           "positive": [text_of[str(r["corpus-id"])] for r in train]})
print(f"{len(pairs)} training pairs from {len(set(train['query-id']))} training claims")

model = SentenceTransformer(MINILM, device="cpu")
loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)    # batches of 32, memory of 8
args = SentenceTransformerTrainingArguments(
    output_dir="ft-minilm", num_train_epochs=2, per_device_train_batch_size=32, learning_rate=2e-5,
    warmup_steps=6, batch_sampler=BatchSamplers.NO_DUPLICATES,      # no repeated text inside a batch
    save_strategy="no", logging_steps=10, report_to="none", seed=0)
SentenceTransformerTrainer(model=model, args=args, train_dataset=pairs, loss=loss).train()

qids, qtexts = list(queries), list(queries.values())
before = evaluate(embed(MINILM, qtexts, "query") @ embed(MINILM, docs).T, doc_ids, qids, qrels)[0]
after = evaluate(normalize(model.encode_query(qtexts)) @ normalize(model.encode_document(docs)).T,
                 doc_ids, qids, qrels)[0]
for label, ndcg in (("before fine-tuning", before), ("after fine-tuning", after)):
    mean, lo, hi = bootstrap_ci(ndcg)
    print(f"{label:<20} nDCG@10 {mean:.3f} ({lo:.3f}-{hi:.3f})")
diff, lo, hi, p_none = paired_bootstrap_diff(before, after)
print(f"change {diff:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); P(no improvement) = {p_none:.3f}")
```

Output from our run (training log lines trimmed):

```text
919 training pairs from 809 training claims
{'loss': '0.2872', 'grad_norm': '6.093', 'learning_rate': '1.885e-05', 'epoch': '0.3448'}
{'loss': '0.2499', 'grad_norm': '4.476', 'learning_rate': '1.5e-05', 'epoch': '0.6897'}
{'loss': '0.3387', 'grad_norm': '4.93', 'learning_rate': '1.115e-05', 'epoch': '1.034'}
{'loss': '0.1858', 'grad_norm': '4.376', 'learning_rate': '7.308e-06', 'epoch': '1.379'}
{'loss': '0.1786', 'grad_norm': '4.545', 'learning_rate': '3.462e-06', 'epoch': '1.724'}
{'train_runtime': '735.8', 'train_samples_per_second': '2.498', 'train_steps_per_second': '0.079', 'train_loss': '0.2337', 'epoch': '2'}
before fine-tuning   nDCG@10 0.645 (0.599-0.690)
after fine-tuning    nDCG@10 0.666 (0.622-0.710)
change +0.021 (95% CI +0.008 to +0.035); P(no improvement) = 0.001
```

- **A reliable, modest gain.** On 300 claims never seen in training, nDCG@10 rose from 0.645 to 0.666.
  The paired difference is +0.021 (95% CI +0.008 to +0.035), and in only 0.1% of bootstrap resamples was
  there no improvement.
- **It was cheap.** Two epochs over 919 pairs took 58 steps and about 12 minutes on our CPU.
- **A better base model was worth more.** The fine-tuned MiniLM still trails bge-small used off the shelf
  (0.713) and even BM25 (0.687). On this task, choosing a stronger model gained three times as much as
  adapting a weak one with 919 pairs; fine-tuning bge-small itself would be the next experiment.
- **The training loss says little.** It starts low because the base model already ranks most positives
  first among 32 candidates, and the logged averages over 10 steps are noisy. The held-out evaluation, not
  the loss curve, decides whether fine-tuning helped. Lab 5.6 tests whether harder negatives than the
  in-batch ones help further.

Before fine-tuning, try the cheaper fixes in this chapter: hybrid search with BM25 (§5.5), a reranker
(§5.6) and better chunking (§5.7). When those are not enough, fine-tuning needs three things. The first
is training pairs from your domain; if you have no labeled queries, an LLM can generate queries for your
documents (InPars, Bonifacio et al., 2022; Promptagator, Dai et al., 2022), and those pairs should be
filtered for quality. The second is an evaluation set kept apart from the training data. The third is a
re-embedding plan, because a fine-tuned model is a new vector space.

### Changing models without downtime

Changing the embedding model, or its prompt, or its maximum length, invalidates every stored vector. Plan
for it from the start:

1. **Build the new index beside the old one.** Embed the corpus with the new model into a separate
   collection or table, from the stored source text (which is why you keep the text, not only vectors).
2. **Dual-write.** While the backfill runs, write new and changed documents to both indexes.
3. **Evaluate before switching.** Run the offline evaluation set against both, then send a copy of live
   queries (shadow traffic) to the new index and compare results and latency.
4. **Switch with an alias** (many vector databases support collection aliases, and in PostgreSQL a view
   or a configuration flag does the same), and keep the old index until the rollback window closes.

Hosted embedding APIs make this a scheduled event rather than a choice: when a provider retires a model,
every vector made with it must be regenerated. Keep that cost, proportional to the total number of tokens
in the corpus, in your capacity plan.

### Common mistakes

- **Embedding queries with the document prompt**, or omitting a prompt the model was trained with.
- **Ignoring truncation.** A 2,000-token chunk embedded by a 256-token model is represented by its first
  256 tokens only.
- **Not pinning the model revision.** A model repository can change; pin the revision (commit hash) you
  evaluated, exactly as you pin package versions.
- **Re-embedding everything on every deployment** instead of caching by content hash.
- **Comparing quantized codes without decoding them**, as described above.

> [!IMPORTANT]
> **Interview focus:** "You need to switch your production RAG system to a better embedding model. How?"
> Vectors from different models are incompatible, so this is a full re-index. Build a new index from the
> stored source text, dual-write during the backfill, compare the two on an offline evaluation set and on
> shadow traffic, switch with an alias, and keep the old index for rollback. Mention version metadata on
> every vector (model, revision, prompt, dimension, normalization), caching by content hash, and the
> cost, which is proportional to the corpus's token count. Bonus: Matryoshka or quantized vectors can cut
> memory, but measure the quality cost first.

---

## 5.4 Dense, Sparse and Learned Sparse Retrieval

### Three representations of one sentence

A *dense* vector has a few hundred dimensions, all non-zero, and no single dimension means anything on
its own. A *sparse* vector has one dimension per vocabulary term, and all but a handful are zero. The
two lead to different indexes and different failure modes.

```mermaid
flowchart TB
    S["Statins reduce the risk<br/>of heart attacks."] --> D["Dense: bge-small<br/>384 numbers, none zero:<br/>−0.007, 0.010, −0.026,<br/>0.040, …"]
    S --> B["Sparse: BM25 analyzer<br/>5 of 26,142 terms,<br/>weighted by IDF:<br/>statin 5.40, attack 4.98,<br/>heart 3.22, risk 2.02,<br/>reduc 1.85"]
    S --> L["Learned sparse: SPLADE<br/>53 of 50,265 tokens:<br/>STAT 1.63, stat 1.58,<br/>cardiac 1.52, ins 1.51,<br/>Heart 1.39, …,<br/>reduction 0.82, …"]
```

*Figure 5.3 — One sentence, three representations. The values come from our runs: bge-small's first four
dimensions, the BM25 analyzer's terms with their IDF on SciFact, and the strongest SPLADE weights.*

- **Dense.** All 384 numbers are non-zero, and none means anything by itself: the meaning is spread over
  all of them. Similarity is a dot product over every dimension, and searching millions of such vectors
  quickly needs an approximate nearest-neighbour index (§5.9).
- **Sparse.** The analyzer keeps five terms out of SciFact's 26,142. The weights are IDF values, so the
  rare *statin* (5.40) counts almost three times as much as the common *reduc* (1.85). An abstract that
  says "myocardial infarction" instead of "heart attack" shares none of those two terms with the query.
- **Learned sparse.** SPLADE's dimensions are the tokenizer's vocabulary, which is made of subword pieces
  rather than words. Its weights are learned, and it adds terms the sentence never uses, such as *cardiac*
  and *reduction*. It also spreads *Statins* over several pieces (*STAT*, *stat*, *ins*). Both sparse
  forms are searched with an inverted index, described next.

### Lexical retrieval and the inverted index

Search engines answer keyword queries with an **inverted index**: for every term, a *posting list* of the
documents that contain it and how often. A query touches only the posting lists of its own terms, so a
query made of rare terms is fast even over billions of documents. Scoring decides how much each matching
term contributes.

**TF-IDF** weights a term by its frequency in the document times the log of its inverse document
frequency, so rare terms count more. Two problems remain: a term repeated 50 times counts 50 times, and
long documents match more terms simply by being long. **BM25** (Robertson and Zaragoza, 2009) fixes both:

$$
\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot
\frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)},
\qquad
\text{IDF}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
$$

Here $f(t, d)$ is how often term $t$ occurs in document $d$, $|d|$ is the document's length in terms,
avgdl the average length, $N$ the number of documents and $n_t$ the number containing $t$. The term
frequency *saturates*: the fraction approaches $k_1 + 1$ however often the term repeats, and $k_1$ sets
how quickly. The parameter $b$ sets how strongly long documents are penalized. Lucene and Elasticsearch
default to $k_1 = 1.2$ and $b = 0.75$, and use the IDF shown, which is never negative.

Before any of this, an **analyzer** turns text into terms. It splits the text into tokens, lowercases
them, may remove stop words, and may reduce words to a common stem ("reducing" and "reduces" both become
"reduc"). The same analyzer must run at indexing and at query time, and it is language-specific. The
listing implements the analyzer, the inverted index and the formula, then measures three analyzer choices
and two parameter settings on SciFact.

```python
"""bm25.py — Okapi BM25 from scratch: an analyzer, an inverted index and the scoring formula."""
import math
import re
from collections import Counter, defaultdict

import numpy as np
from nltk.stem import PorterStemmer

STOP_WORDS = frozenset("""a an and are as at be been but by for from has have in into is it its of on or
                          that the their these this to was were which with""".split())
stemmer = PorterStemmer()


def analyze(text, stem=True, stop=True):
    """Lowercase, split into letters and digits, drop stop words, reduce each word to its stem."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if stop:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return [stemmer.stem(t) for t in tokens] if stem else tokens


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75, **analyzer):           # Lucene and Elasticsearch defaults
        self.k1, self.b, self.analyzer = k1, b, analyzer
        postings, lengths = defaultdict(lambda: ([], [])), []
        for i, doc in enumerate(docs):
            terms = analyze(doc, **analyzer)
            lengths.append(len(terms))
            for term, tf in Counter(terms).items():
                postings[term][0].append(i)
                postings[term][1].append(tf)
        n = len(docs)
        self.postings = {t: (np.array(ids), np.array(tfs, float)) for t, (ids, tfs) in postings.items()}
        self.idf = {t: math.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
                    for t, (ids, _) in postings.items()}
        self.length_norm = 1 - b + b * np.array(lengths) / np.mean(lengths)

    def scores(self, query):
        """Score every document; only documents in the query terms' posting lists are touched."""
        out = np.zeros(len(self.length_norm))
        for term in set(analyze(query, **self.analyzer)):
            if term in self.postings:
                ids, tf = self.postings[term]
                out[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * self.length_norm[ids])
        return out


if __name__ == "__main__":
    from eval_stats import bootstrap_ci
    from scifact import evaluate, load_scifact

    print(analyze("Statins were reducing the risks of heart attacks in 2019."))
    doc_ids, docs, queries, qrels = load_scifact()
    for label, options in (("all tokens, no stemming", dict(stop=False, stem=False)),
                           ("stop words removed", dict(stem=False)),
                           ("stop words removed, stemmed", {}),
                           ("stemmed, k1=0.9 b=0.4", dict(k1=0.9, b=0.4))):
        index = BM25(docs, **options)
        scores = np.stack([index.scores(q) for q in queries.values()])
        ndcg, recall = evaluate(scores, doc_ids, list(queries), qrels)
        mean, lo, hi = bootstrap_ci(ndcg)
        print(f"{label:<28} nDCG@10 {mean:.3f} ({lo:.3f}-{hi:.3f})  Recall@100 {recall.mean():.3f}  "
              f"terms {len(index.idf):,}")
```

Output from our run:

```text
['statin', 'reduc', 'risk', 'heart', 'attack', '2019']
all tokens, no stemming      nDCG@10 0.660 (0.615-0.705)  Recall@100 0.886  terms 35,734
stop words removed           nDCG@10 0.665 (0.620-0.711)  Recall@100 0.886  terms 35,702
stop words removed, stemmed  nDCG@10 0.687 (0.644-0.730)  Recall@100 0.928  terms 26,142
stemmed, k1=0.9 b=0.4        nDCG@10 0.677 (0.632-0.721)  Recall@100 0.924  terms 26,142
```

Notes on the code and the results:

- **The index is a dictionary of posting lists**, each a pair of NumPy arrays (document ids and term
  frequencies). Scoring a query adds one term's contribution to all of that term's documents in one
  vectorized step. Documents that share no term with the query are never touched and score 0.
- **Stemming matters most here:** +0.022 nDCG@10 and +0.042 Recall@100, and it shrinks the vocabulary from
  35,702 to 26,142 terms. Scientific text is full of inflected forms (*inhibits*, *inhibition*,
  *inhibitor*), and a claim rarely uses the same form as the abstract.
- **Stop-word removal changed little** (+0.005), because IDF already gives words that appear in nearly
  every document almost no weight. Its main benefits are a smaller index and faster queries.
- **Parameters matter, but less.** Pyserini's settings for BEIR ($k_1 = 0.9$, $b = 0.4$) scored 0.677
  against 0.687 for the Lucene defaults. Tune them on held-out training queries, never on the test set.
- **The numbers agree with published baselines.** The BEIR benchmark (Thakur et al., 2021) reports 0.665
  for its Elasticsearch BM25 baseline on SciFact. Our stemmed BM25, at 0.687, is in the same range, and
  less than 0.03 below BGE's 0.713 from §5.3.

### When lexical retrieval wins, and when dense retrieval does

Dense retrieval matches meaning. It connects "heart attack" with "myocardial infarction" and works across
languages and paraphrases. Lexical retrieval matches strings, which is exactly what you need for:

- **Identifiers and codes:** error codes, part numbers, ticket ids, function names. An embedding model
  tokenizes `ERR_CONN_RESET_104` into fragments and may place it near any other error code.
- **Rare and new terms:** names, drugs, product names and jargon coined after the embedding model was
  trained. BM25 needs no training to match a word it has never seen.
- **Precision and explainability:** you can show which terms matched, and a user who types a quoted
  phrase expects documents containing it.
- **Cost and operations:** an inverted index needs no GPU and no embedding model, and updating it is
  cheap.

On SciFact the two approaches score within 0.03 of each other on average, but they succeed on different
queries, as §5.5 shows. That complementarity is the reason hybrid search exists.

### Learned sparse retrieval: SPLADE

**SPLADE** (Formal et al., 2021) keeps the sparse representation but learns the weights. It runs the text
through a BERT-style encoder with its masked-language-model head, which produces, for every token
position, a score for every vocabulary entry. SPLADE turns these into one weight per vocabulary term:

$$
w_j = \max_{i \in \text{tokens}} \log\left(1 + \text{ReLU}(\text{logit}_{ij})\right)
$$

A regularizer during training pushes most weights to exactly zero. The result is a sparse vector that
contains the text's own important terms, re-weighted, plus **expansion terms** the model predicts are
related, so a document can match a query term it never mentions. Retrieval uses an inverted index and a
dot product, exactly as BM25 does. The listing uses `granite-embedding-30m-sparse`, an Apache-2.0 SPLADE
model with 30 million parameters.

```python
"""splade_eval.py — learned sparse retrieval: which terms SPLADE weights, and how well it retrieves."""
import time

import numpy as np
import torch
from sentence_transformers import SparseEncoder

from eval_stats import bootstrap_ci
from scifact import evaluate, load_scifact

doc_ids, docs, queries, qrels = load_scifact()
qids, qtexts = list(queries), list(queries.values())
model = SparseEncoder("ibm-granite/granite-embedding-30m-sparse", device="cpu",
                      model_kwargs={"dtype": torch.float32})     # stored as bfloat16: 6x slower on our CPU

for claim in ("Statins reduce the risk of heart attacks.", qtexts[0]):
    weights = model.decode(model.encode_query(claim), top_k=14)
    print(f"{claim!r}\n ", ", ".join(f"{term} {w:.2f}" for term, w in weights))

start = time.perf_counter()
D = model.encode_document(docs, batch_size=2)       # logits: batch x tokens x vocabulary, so small batches
seconds = time.perf_counter() - start
Q = model.encode_query(qtexts, batch_size=16)
np.save("cache/splade_scores.npy", model.similarity(Q, D).numpy())     # sparse dot products, dense result
print(f"\nencoded {len(docs):,} abstracts in {seconds:.0f} s ({len(docs) / seconds:.1f} abstracts/s)")
print(f"vectors have {D.shape[1]:,} dimensions (the vocabulary); non-zero weights: "
      f"{D.coalesce().values().numel() / len(docs):.0f} per abstract, "
      f"{Q.coalesce().values().numel() / len(qtexts):.0f} per query")

ndcg, recall = evaluate(np.load("cache/splade_scores.npy"), doc_ids, qids, qrels)
mean, lo, hi = bootstrap_ci(ndcg)
print(f"granite-embedding-30m-sparse  nDCG@10 {mean:.3f} ({lo:.3f}-{hi:.3f})  "
      f"Recall@100 {recall.mean():.3f}")
```

Output from our run:

```text
'Statins reduce the risk of heart attacks.'
  ĠSTAT 1.63, Ġstat 1.58, Ġcardiac 1.52, ins 1.51, ĠHeart 1.39, in 1.38, atin 1.32, Ġattack 1.29, Ġrisk 1.27, Stat 1.04, Ġstats 0.92, ĠS 0.89, Ġheart 0.88, Ġreduction 0.82
'0-dimensional biomaterials show inductive properties.'
  Ġinduction 1.77, Ġmaterial 1.54, Ġinduct 1.45, Ġbi 1.41, dimensional 1.39, aterial 1.39, Ġproperties 1.38, Ġ0 1.37, Ġtissue 1.22, Ġzero 1.05, ive 0.85, uct 0.84, ĠInd 0.81, uction 0.78

encoded 5,183 abstracts in 870 s (6.0 abstracts/s)
vectors have 50,265 dimensions (the vocabulary); non-zero weights: 225 per abstract, 38 per query
granite-embedding-30m-sparse  nDCG@10 0.717 (0.673-0.760)  Recall@100 0.963
```

Notes on the code and the results:

- **Reading the decoded terms.** The model uses RoBERTa's byte-level BPE tokenizer, whose vocabulary has
  50,265 entries. A leading `Ġ` marks a token that starts a new word; tokens without it (`ins`, `atin`)
  continue one. The first claim shows both kinds of expansion. *Cardiac* and *reduction* never occur in
  the sentence, and *Statins* is spread over case and subword variants.
- **Expansion is noisy.** Decoding all 53 non-zero weights of that claim (a separate run, not shown) turns
  up useful terms such as *drugs*, *prevention*, *disease* and *receptor*. It also turns up terms that
  *attack* and *Statins* suggest in other contexts: *security*, *weapon*, *encryption* and *Statue*. They
  carry low weights, and they rarely match a scientific abstract. Still, this is the reason to look at
  decoded vectors from your own domain before trusting a sparse model on it.
- **Quality.** SPLADE scored 0.717 nDCG@10 and 0.963 Recall@100. Its nDCG@10 is level with bge-small's
  0.713, and its Recall@100 is the highest of any single retriever in this chapter, 0.035 above BM25's
  0.928. The model's card reports that it was trained without MS MARCO, whose licence is non-commercial.
- **Cost.** Encoding took 870 s for 5,183 abstracts: 6.0 abstracts/s, against 8 for bge-small in §5.3.
  That figure was measured on a smaller sample with larger batches, so treat the comparison as rough. This
  model has 6 layers to bge-small's 12, but its masked-language-model head scores all 50,265 vocabulary
  entries at every token. That projection alone costs about 19 million multiply-adds per token, more than
  the six encoder layers together (about 11 million). The same head explains the small batches. Its
  output, batch × tokens × 50,265 floats, takes 206 MB for just two 512-token texts.
- **Check the dtype on CPU.** The checkpoint is stored in bfloat16. In a short timing test on a sample,
  the model loaded as stored encoded 0.89 abstracts/s on our CPU, against 5.49 in float32: 6.2 times
  slower. Many CPUs have no fast bfloat16 arithmetic, so measure before you deploy a model in the dtype it
  shipped in.
- **Index size and query cost.** An abstract gets 225 non-zero weights and a claim 38. On an inverted
  index, query cost grows with the number of query terms and the length of their posting lists. Expansion
  lengthens both, so a SPLADE index is larger and slower to query than a BM25 index of the same corpus.
  Efficiency is an active research topic, and pruning low weights is the usual remedy.
- **When to use it.** Learned sparse retrieval fits a stack that already runs an inverted index and wants
  better quality without adding an ANN index. Elasticsearch (ELSER) and OpenSearch (neural sparse search)
  ship such models, and Qdrant and Pinecone store sparse vectors you compute yourself (§5.12). Matches
  remain explainable term by term. Like a dense model, though, it needs an encoder at query time. This one
  also reads English only and truncates at 512 tokens.

> [!IMPORTANT]
> **Interview focus:** "When would BM25 beat an embedding model?" Exact identifiers and codes, rare or new
> terms the model never saw, names, and queries where users expect literal matches. Explain BM25's term
> frequency saturation ($k_1$), length normalization ($b$) and IDF, and that the analyzer (tokenization,
> stemming, stop words) often matters more than the parameters. Then describe learned sparse retrieval
> (SPLADE) as the middle ground: inverted-index efficiency and exact matching, plus learned weights and
> expansion terms, at the cost of model inference and a larger index than BM25's.

---

## 5.5 Hybrid Search and Rank Fusion

### Why combine retrievers

BM25 and an embedding model fail on different queries. BM25 misses paraphrases and synonyms; the
embedding model misses rare terms, identifiers and exact phrases. Running both and merging their rankings
recovers documents that either one alone would miss. This is **hybrid search**, and in practice it is
the default starting point for production retrieval.

```mermaid
flowchart TB
    Q["Query"] --> R1
    subgraph R1["Retrieve in parallel"]
        direction TB
        C["Embed the query;<br/>vector index:<br/>top 100"]
        D["Analyze the query;<br/>inverted index:<br/>top 100"]
    end
    subgraph R2["Combine and refine"]
        direction LR
        F["Fuse the two<br/>rankings (RRF)"] --> G["Cross-encoder<br/>reranks the top 20"] --> H["Top k chunks<br/>to the LLM"]
    end
    R1 --> R2
```

*Figure 5.4 — A hybrid retrieval pipeline. Two cheap retrievers maximize recall; fusion merges their
rankings; an expensive reranker orders the short list.*

The stages divide the work:

- **Retrieve in parallel.** Each retriever returns its top candidates (100 here) independently. They can
  run concurrently, so hybrid retrieval adds little latency. Some databases run both inside one query
  (§5.12).
- **Fuse.** Fusion merges two ranked lists into one. Its job is recall: make sure a document that either
  retriever ranked highly survives into the short list.
- **Rerank.** A cross-encoder (§5.6) reads each candidate together with the query and produces the final
  order. Its job is precision at the top, where the LLM reads.

### Fusing rankings

The two retrievers' scores live on different scales: a BM25 score of 25 and a cosine similarity of 0.8
cannot be added. There are two families of solutions:

- **Reciprocal rank fusion (RRF)** (Cormack et al., 2009) ignores scores and uses ranks: each document
  scores $\sum_r 1/(k + \text{rank}_r(d))$ over the rankings $r$ that contain it, with $k = 60$ in the
  original paper. No normalization or tuning is needed, which is why it is the most common default.
  Implementations differ in details: Qdrant, for example, defaults to a small constant ($k = 2$) and
  counts positions from zero, so its documentation suggests $k = 61$ to reproduce the paper's formula.
- **Score fusion** rescales each retriever's scores, for example to [0, 1] per query with min-max
  normalization, and takes a weighted sum $\alpha \cdot \text{dense} + (1 - \alpha) \cdot \text{lexical}$.
  It can use the size of the score gaps that RRF throws away, but the weight $\alpha$ must be tuned on
  labeled queries, and min-max normalization is sensitive to outliers. Weaviate's *relative score fusion*
  is of this kind, and Qdrant offers *distribution-based score fusion*, which rescales using each list's
  mean and standard deviation.

### Measuring it: fusion and reranking on SciFact

The listing compares BM25, SPLADE and BGE alone; RRF and min-max fusion of BM25 with BGE; three-way RRF;
and a cross-encoder reranking the top 20 of three of those systems (§5.6 explains the cross-encoder).
Every system is compared with BGE alone on the same 300 queries using the paired bootstrap.

```python
"""hybrid_rerank.py — fuse BM25, SPLADE and embeddings, then let a cross-encoder rerank the top 20."""
import time

import numpy as np
from sentence_transformers import CrossEncoder

from bm25 import BM25
from eval_stats import bootstrap_ci, paired_bootstrap_diff
from scifact import embed, evaluate, load_scifact, normalize

doc_ids, docs, queries, qrels = load_scifact()
qids, qtexts = list(queries), list(queries.values())
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
index = BM25(docs)
lexical = np.stack([index.scores(q) for q in qtexts])
dense = normalize(embed(BGE, qtexts, "query", BGE_PROMPT)) @ normalize(embed(BGE, docs)).T
splade = np.load("cache/splade_scores.npy")                     # written by splade_eval.py


def rrf(*runs, k=60, depth=100):
    """Reciprocal rank fusion: each run adds 1 / (k + rank) to the documents in its top `depth`."""
    fused, rows = np.zeros_like(runs[0]), np.arange(len(runs[0]))[:, None]
    for scores in runs:
        top = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
        fused[rows, top] += 1.0 / (k + np.arange(1, depth + 1))
    return fused


def blend(a, b, alpha=0.5):
    """Weighted sum of scores rescaled to [0, 1] per query (min-max normalization)."""
    rescale = lambda s: (s - s.min(1, keepdims=True)) / (s.max(1, keepdims=True) - s.min(1, keepdims=True))
    return alpha * rescale(a) + (1 - alpha) * rescale(b)


reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")
pair_scores, timing = {}, [0.0, 0]


def rerank(scores, depth=20):
    """Re-order each query's top `depth` documents by cross-encoder score; the rest keep their order."""
    out = scores - scores.max(1, keepdims=True) - 1e3              # the rest stays below the top block
    for i, query in enumerate(qtexts):
        top = np.argsort(-scores[i], kind="stable")[:depth]
        new = [j for j in top if (i, j) not in pair_scores]
        if new:
            start = time.perf_counter()
            pair_scores.update(zip([(i, j) for j in new],
                                   reranker.predict([(query, docs[j]) for j in new])))
            timing[0] += time.perf_counter() - start
            timing[1] += len(new)
        out[i, top] = [pair_scores[i, j] for j in top]
    return out


systems = {"BM25": lexical, "SPLADE (granite-30m-sparse)": splade, "bge-small": dense,
           "RRF: BM25 + bge": rrf(lexical, dense), "min-max blend: BM25 + bge": blend(lexical, dense),
           "RRF: BM25 + SPLADE + bge": rrf(lexical, splade, dense)}
for name in ("BM25", "bge-small", "RRF: BM25 + bge"):
    systems[f"{name} -> cross-encoder top 20"] = rerank(systems[name])

results = {name: evaluate(s, doc_ids, qids, qrels) for name, s in systems.items()}
print(f"{'system':<40}{'nDCG@10 (95% CI)':<22}{'R@100':<8}change vs bge-small (95% CI)")
for name, (ndcg, recall) in results.items():
    mean, lo, hi = bootstrap_ci(ndcg)
    diff, dlo, dhi, _ = paired_bootstrap_diff(results["bge-small"][0], ndcg)
    print(f"{name:<40}{mean:.3f} ({lo:.3f}-{hi:.3f})   {recall.mean():.3f}   "
          f"{diff:+.3f} ({dlo:+.3f} to {dhi:+.3f})")

bm25_ndcg, bge_ndcg = results["BM25"][0], results["bge-small"][0]
print(f"\nper query: BM25 better on {(bm25_ndcg > bge_ndcg).sum()}, bge better on "
      f"{(bge_ndcg > bm25_ndcg).sum()}, tied on {(bm25_ndcg == bge_ndcg).sum()} of {len(qids)}")
for name in ("BM25", "bge-small", "RRF: BM25 + bge"):
    before, after = results[name][0], results[f"{name} -> cross-encoder top 20"][0]
    diff, lo, hi, _ = paired_bootstrap_diff(before, after)
    print(f"reranking {name:<16} {diff:+.3f} ({lo:+.3f} to {hi:+.3f}); queries improved "
          f"{(after > before).sum()}, worsened {(after < before).sum()}")
print(f"cross-encoder: {timing[1] / timing[0]:.0f} pairs/s on this CPU, "
      f"so about {20 * timing[0] / timing[1]:.1f} s to rerank 20 candidates for one query")
```

Output from our run:

```text
system                                  nDCG@10 (95% CI)      R@100   change vs bge-small (95% CI)
BM25                                    0.687 (0.644-0.730)   0.928   -0.026 (-0.058 to +0.007)
SPLADE (granite-30m-sparse)             0.717 (0.673-0.760)   0.963   +0.004 (-0.021 to +0.028)
bge-small                               0.713 (0.669-0.756)   0.942   +0.000 (+0.000 to +0.000)
RRF: BM25 + bge                         0.729 (0.687-0.770)   0.968   +0.016 (-0.006 to +0.039)
min-max blend: BM25 + bge               0.735 (0.693-0.774)   0.955   +0.022 (-0.006 to +0.049)
RRF: BM25 + SPLADE + bge                0.743 (0.702-0.781)   0.968   +0.030 (+0.008 to +0.052)
BM25 -> cross-encoder top 20            0.694 (0.650-0.738)   0.928   -0.018 (-0.048 to +0.010)
bge-small -> cross-encoder top 20       0.707 (0.663-0.750)   0.942   -0.005 (-0.031 to +0.019)
RRF: BM25 + bge -> cross-encoder top 20 0.704 (0.661-0.745)   0.968   -0.009 (-0.038 to +0.019)

per query: BM25 better on 55, bge better on 72, tied on 173 of 300
reranking BM25             +0.007 (-0.018 to +0.032); queries improved 57, worsened 46
reranking bge-small        -0.005 (-0.031 to +0.019); queries improved 45, worsened 55
reranking RRF: BM25 + bge  -0.026 (-0.052 to -0.000); queries improved 44, worsened 63
cross-encoder: 14 pairs/s on this CPU, so about 1.4 s to rerank 20 candidates for one query
```

What the numbers show:

- **The two retrievers succeed on different claims.** BM25 gives a better nDCG@10 than bge-small on 55
  claims, bge-small is better on 72, and they tie on the other 173. On average they differ by only 0.026,
  yet on 127 claims one of them ranks the relevant abstract higher than the other does. That
  complementarity is what fusion exploits.
- **Fusion raises recall clearly and the top of the ranking a little.** RRF of BM25 and BGE found 96.8%
  of the relevant abstracts in its top 100, against 94.2% for BGE and 92.8% for BM25: the union keeps
  documents that either retriever alone ranks too low. Its nDCG@10 rose by 0.016 and the min-max blend's
  by 0.022, but both intervals include zero, so 300 claims cannot confirm a gain at the top.
- **Three retrievers beat two.** Adding SPLADE to the fusion gave 0.743, +0.030 over BGE with an interval
  of +0.008 to +0.052. It is the only system in the table that is reliably better than BGE alone. Each
  retriever makes different mistakes, and RRF needs no weights to combine any number of them.
- **RRF or score blending?** The untuned blend ($\alpha$ = 0.5) scored slightly higher at the top (0.735
  against 0.729) and lower in recall (0.955 against 0.968). Both differences are far smaller than the
  intervals. RRF's advantage is practical: it needs no score normalization and no tuning, and it behaves
  the same when one retriever's score distribution changes, for example after a model upgrade.
- **The reranker did not help.** Reranking the top 20 with the MS MARCO cross-encoder changed nDCG@10
  by +0.007 for BM25, −0.005 for BGE and −0.026 for the fused ranking, so none of them gained reliably;
  §5.6 gives the intervals and examines why. It was also slow: 14 pairs per second on our CPU, 1.4
  seconds per query for 20 abstracts of over 300 tokens each.

### Production notes

- **Retrieve generously, return little.** Fetch 50–200 candidates per retriever for fusion; pass 3–10
  chunks to the LLM after reranking. The fused list's recall is the ceiling for everything after it.
- **Keep the two indexes consistent.** A document must be added to, updated in and deleted from both
  indexes, or fusion will return documents that no longer exist. Databases with built-in hybrid search
  (§5.12) keep one record with both representations, which removes the problem.
- **Log both rankings.** When a result is wrong, the first question is which retriever found it and
  which missed the right one. Fusion hides that unless you record it.
- **Tune with labeled queries.** RRF's constant and the fusion weights should be chosen on held-out
  queries from your traffic, exactly like the BM25 parameters in §5.4.

> [!IMPORTANT]
> **Interview focus:** "Why use hybrid search, and how do you merge the results?" Lexical and dense
> retrieval fail on different queries (identifiers and rare terms versus paraphrases), so their union has
> higher recall. Merge with reciprocal rank fusion, which needs no score normalization, or with a
> weighted sum of normalized scores tuned on labeled data. Then rerank the fused short list with a
> cross-encoder. Mention keeping both indexes consistent on updates and deletes, and measuring each stage
> with a paired comparison rather than assuming hybrid always helps.

---

## 5.6 Reranking

### Three ways to score a query against a document

```mermaid
flowchart TB
    subgraph A["Bi-encoder (retrieval)"]
        direction LR
        A1["Query vector and<br/>document vector,<br/>document precomputed"] --> A2["One cosine<br/>similarity"]
    end
    subgraph B["Late interaction (ColBERT)"]
        direction LR
        B1["Query token vectors and<br/>document token vectors,<br/>document precomputed"] --> B2["Each query token takes<br/>its best match; sum<br/>the maxima (MaxSim)"]
    end
    subgraph C["Cross-encoder (reranking)"]
        direction LR
        C1["Query and document<br/>joined into one input"] --> C2["Attention across both;<br/>one relevance score"]
    end
    A -->|"more expressive, more costly"| B
    B -->|"more expressive, more costly"| C
```

*Figure 5.5 — Bi-encoder, late interaction and cross-encoder. The further down, the more the model
sees of how query and document relate, and the less can be computed ahead of time.*

- **A bi-encoder** compresses each text into one vector before it knows the query. Documents are encoded
  once, offline, and a query costs one encoding plus a vector search. The price is that everything the
  model needs to know about a document must fit into that one vector.
- **A cross-encoder** concatenates the query and one document, runs them through a transformer together,
  and outputs a relevance score. Every query token can attend to every document token, so it can notice
  that a document says "does not reduce" when the query says "reduces". Nothing can be precomputed: each
  (query, document) pair is a full model call. On the MS MARCO passage-ranking benchmark, Nogueira and
  Cho (2019) found that BERT used this way roughly doubled the MRR@10 of the BM25 ranking it reranked.
- **Late interaction** (ColBERT; Khattab and Zaharia, 2020) sits in between. It stores one vector per
  document *token*, computed offline. At query time, each query token finds its most similar document
  token, and the score is the sum of those maxima:

$$
s(q, d) = \sum_{i \in q} \max_{j \in d} \; \mathbf{q}_i \cdot \mathbf{d}_j
$$

  This keeps fine-grained matching while still allowing precomputation. The cost is storage, one vector
  per token instead of one per document. ColBERTv2 (Santhanam et al., 2022) compresses these vectors
  aggressively. Qdrant and Vespa support multi-vector fields with MaxSim scoring natively.

### Does reading both texts catch the negation?

Section 5.2 showed that embedding models score a sentence and its negation almost equally. The listing
scores the same five documents with the cross-encoder used in §5.5, `cross-encoder/ms-marco-MiniLM-L6-v2`,
which outputs an unbounded relevance score (a logit).

```python
"""ce_negation.py — the five documents of §5.2, scored by a cross-encoder that reads both texts at once."""
from sentence_transformers import CrossEncoder

query = "Statins lower cholesterol."
docs = ["Statin therapy reduces LDL cholesterol levels.",
        "Statin therapy does not reduce LDL cholesterol levels.",              # the negation
        "Statins.",                                                          # one word
        "High cholesterol raises the risk of heart disease, and statins are among the most widely "
        "prescribed drugs for lowering it in adults.",                        # long, on topic
        "The stock market fell sharply after the interest rate announcement."]  # unrelated

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")
scores = reranker.predict([(query, d) for d in docs])                 # unbounded logits: higher = relevant
for score, text in sorted(zip(scores, docs), reverse=True):
    print(f"  {score:7.2f}   {text[:60]}")
```

Output from our run:

```text
     8.13   Statin therapy reduces LDL cholesterol levels.
     7.51   High cholesterol raises the risk of heart disease, and stati
     7.39   Statin therapy does not reduce LDL cholesterol levels.
    -0.62   Statins.
   -11.33   The stock market fell sharply after the interest rate announ
```

- **It judges answers, not topic overlap.** The one-word document "Statins." ranked second or third
  under the embedding models. Here it scores −0.62, far below every sentence that says something about
  statins and cholesterol (7.39 to 8.13).
- **It notices the negation, but does not reject it.** The negated sentence falls below the paraphrase
  and the long sentence, yet only by 0.74 on a scale where the unrelated sentence scores −11.33. That is
  the right behaviour for a relevance model: a passage that denies a claim is evidence about the claim,
  and a fact-checking system needs exactly that passage.
- **No retriever or reranker turns similarity into agreement.** Deciding whether retrieved evidence
  supports or contradicts a statement is a separate step: a natural-language-inference model, or an LLM
  instructed to report when its sources disagree (Chapter 6). Exercise 9 in §5.17 builds the first.

### The two-stage pattern

Because a cross-encoder costs a model call per candidate, it reranks only the top candidates from cheap
retrievers: retrieve 100 or more with BM25, embeddings or both, rerank the top 20–100, and return the
best few. The output of §5.5 shows what this buys on SciFact and what it costs on a CPU.

On SciFact, the answer is: nothing, at a high price.

- **It improved no first stage reliably.** Reranking the top 20 changed nDCG@10 by +0.007 for BM25
  (95% CI −0.018 to +0.032), −0.005 for bge-small (−0.031 to +0.019) and −0.026 for the fused ranking
  (−0.052 to −0.000), the last at the edge of a reliable loss. Within the fused ranking it improved 44
  claims and worsened 63.
- **Truncation is not the reason.** The model reads at most 512 tokens of claim and abstract together, so
  long abstracts lose their ends. But in a diagnostic run (not shown), the gold abstracts of the claims
  that got worse were no longer than those of the claims that improved: medians of 312 and 303 tokens.
- **The model rewards wording, not evidence.** Two of the diagnostic's three worst cases show the pattern.
  For "Activation of PPM1D suppresses p53 function.", the fused ranking had the gold abstract first: an
  exome-sequencing study that found gain-of-function PPM1D mutations in brainstem gliomas. The reranker
  moved it to rank 16 and put first an abstract about p53 ubiquitination, which repeats the claim's most
  prominent term. For
  "AMPK activation increases inflammation-related fibrosis in the lungs.", it preferred an abstract about
  AMPK and anti-inflammatory signaling over the gold study of metformin reversing lung fibrosis, which
  needs the domain knowledge that metformin activates AMPK. This cross-encoder was trained on MS MARCO,
  where a web question is matched with a short passage that answers it; judging whether a scientific
  abstract bears on a claim is a different task.
- **bge-small already orders SciFact well.** A reranker can only help when it orders candidates better
  than the first stage does. This one was better than BM25 and worse than bge-small, which saw far more
  varied training data.
- **It was also slow:** 14 pairs per second on our CPU, 1.4 seconds to rerank 20 abstracts of about 340
  tokens. Production rerankers run on GPUs or behind hosted APIs.

None of this says rerankers do not work. Larger rerankers trained on more varied data
(`bge-reranker-v2-m3`, Qwen3-Reranker, hosted APIs) may well help where this one did not. The lesson is the
same as for every stage in this chapter: a reranker is a model, so test it on your queries, against your
first stage, with a paired comparison, before paying its latency.

### Rerankers in practice

- **Cross-encoder models.** Small ones such as `cross-encoder/ms-marco-MiniLM-L6-v2` (used above, trained
  on web search queries from MS MARCO) run on CPUs; larger multilingual ones such as `bge-reranker-v2-m3`
  and Qwen3-Reranker (0.6B–8B; Zhang et al., 2025) need a GPU for interactive latency.
- **Hosted rerank APIs** (Cohere, Voyage, Jina and others) take a query and a list of documents and
  return scores, so the model runs on someone else's GPU.
- **LLM rerankers** ask a general LLM to judge relevance, either one document at a time (*pointwise*) or by
  ordering a list of candidates in one prompt (*listwise*; RankGPT, Sun et al., 2023). They are the most
  flexible, since instructions can say what counts as relevant, and the most expensive per query.

Choosing among them is the same decision as everywhere in this chapter: measure the gain on your own
labeled queries, measure the latency at your candidate depth, and check that the reranker's training
domain matches yours.

### Common mistakes

- **Reranking too few candidates.** If the relevant document is at rank 40 and you rerank the top 20, the
  reranker never sees it. Recall at the rerank depth bounds what reranking can achieve.
- **Reranking too many.** Latency grows linearly with depth. Measure the quality-latency curve and pick
  the knee.
- **Ignoring truncation.** Cross-encoders also have a maximum input length; a long chunk is cut, usually
  at the end of the document part of the input.
- **Assuming a reranker always helps.** A reranker trained on a different domain can make a strong
  first stage worse, as the SciFact results in §5.5 show. Compare with a paired test before shipping it.

> [!IMPORTANT]
> **Interview focus:** "Explain the difference between a bi-encoder and a cross-encoder, and where each
> belongs in a pipeline." A bi-encoder encodes query and document separately, so documents are indexed
> offline and search is fast; a cross-encoder reads them together, which is usually more accurate in the
> domain it was trained on but costs one model call per pair, so it only reranks a short list. Mention late interaction (ColBERT) as the middle
> ground, with per-token vectors and MaxSim, at a large storage cost, and LLM rerankers as the most
> flexible and expensive option. Close with recall at the rerank depth and latency budgets.

---

## 5.7 Chunking Strategies

### Why documents are split

Documents are split into **chunks** before embedding for three reasons:

1. **Input limits.** An embedding model reads at most a few hundred to a few thousand tokens and ignores
   the rest (§5.3).
2. **Dilution.** One vector summarizes everything in its input. A chunk that covers five topics has a
   vector that is a compromise between them, and a query about one topic matches it less well.
3. **What the LLM receives.** Retrieved chunks are pasted into a prompt with a limited budget, and
   citations point at chunks. A chunk should be large enough to be understood alone and small enough that
   several fit.

The first two effects can be measured directly. The listing takes the 277 SciFact claims that have
exactly one relevant abstract, then embeds that abstract three ways: alone, with an unrelated abstract
appended, and with the unrelated abstract in front. It reports the relevant text's similarity to the
claim and its rank among all 5,183 abstracts.

```python
"""dilution.py — a relevant abstract shares its chunk with an unrelated one: what happens to its rank?"""
import numpy as np

from scifact import embed, load_scifact, normalize

doc_ids, docs, queries, qrels = load_scifact()
single = [q for q in queries if len(qrels[q]) == 1]                # claims with one relevant abstract
gold = np.array([doc_ids.index(next(iter(qrels[q]))) for q in single])
rng = np.random.default_rng(0)
other = np.array([rng.choice([j for j in range(len(docs)) if j != g]) for g in gold])
variants = {"relevant abstract alone": [docs[g] for g in gold],
            "unrelated abstract appended": [f"{docs[g]} {docs[o]}" for g, o in zip(gold, other)],
            "unrelated abstract in front": [f"{docs[o]} {docs[g]}" for g, o in zip(gold, other)]}

for model, prompt in (("sentence-transformers/all-MiniLM-L6-v2", None),
                      ("BAAI/bge-small-en-v1.5",
                       "Represent this sentence for searching relevant passages: ")):
    Q = normalize(embed(model, [queries[q] for q in single], "query", prompt))
    corpus = Q @ normalize(embed(model, docs)).T
    corpus[np.arange(len(single)), gold] = -np.inf                 # rank against every *other* abstract
    print(model)
    for label, texts in variants.items():
        similarity = (Q * normalize(embed(model, texts))).sum(1)
        rank = 1 + (corpus > similarity[:, None]).sum(1)
        print(f"  {label:<29} cosine {similarity.mean():.3f}   median rank {np.median(rank):>4.0f}   "
              f"top 10: {np.mean(rank <= 10):.0%}")
```

Output from our run:

```text
sentence-transformers/all-MiniLM-L6-v2
  relevant abstract alone       cosine 0.560   median rank    1   top 10: 79%
  unrelated abstract appended   cosine 0.546   median rank    2   top 10: 76%
  unrelated abstract in front   cosine 0.145   median rank 2005   top 10: 4%
BAAI/bge-small-en-v1.5
  relevant abstract alone       cosine 0.773   median rank    1   top 10: 84%
  unrelated abstract appended   cosine 0.758   median rank    1   top 10: 80%
  unrelated abstract in front   cosine 0.658   median rank  101   top 10: 25%
```

The numbers are mostly about the first reason, input limits, and the explanation lies in the two models'
windows. MiniLM reads 256 tokens; bge-small reads 512. A SciFact abstract has 338 tokens on average, and
72% of abstracts are longer than 256 tokens.

- **Text beyond the window is invisible.** With the unrelated abstract in front, MiniLM's window is
  usually full before the relevant abstract begins. Its similarity to the claim falls from 0.560 to
  0.145, its median rank to 2,005 out of 5,183, and it reaches the top 10 for only 4% of claims. bge-small
  still sees the first part of the relevant abstract and holds up better, with a median rank of 101 and
  25% in the top 10. Neither model gives any warning when it truncates.
- **Appending text looks harmless, but mostly because the extra text is cut off.** When the relevant
  abstract fills MiniLM's window by itself, appending anything leaves the truncated input unchanged, so
  the vector is identical. That is why its numbers barely moved (0.560 to 0.546). bge-small's window
  admits part of the unrelated abstract, and there the true dilution effect shows: the similarity falls
  from 0.773 to 0.758, and the share of claims in the top 10 from 84% to 80%.
- **The two variants contain the same text and score very differently.** What the model sees depends on
  where the relevant passage sits relative to the window. A long chunk with its answer near the end
  behaves like the "in front" variant.

Three practical rules follow. Know each model's `max_seq_length` and keep chunks below it, counting in
the model's own tokens. Measure the share of chunks that exceed it, as the next experiment does. And
expect a chunk that mixes topics to match each topic less well, even when everything fits.

### Four ways to cut a document

The module below implements four common chunkers from scratch. All of them measure length in the
embedding model's tokens, not in characters, because the token limit is what matters.

```python
"""chunkers.py — four ways to cut a document into chunks: token windows, recursive, sentences, semantic."""
import re

BOUNDARY = re.compile(r"\n\n|(?<=[.!?])\s+(?=[A-Z0-9(\[])")       # paragraph break or sentence end


def token_windows(text, tokenizer, size, overlap=0):
    """Windows of `size` tokens, each starting `size - overlap` tokens after the previous one."""
    spans = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    starts = range(0, max(len(spans) - overlap, 1), size - overlap)
    return [text[spans[i][0]:spans[min(i + size, len(spans)) - 1][1]] for i in starts]


def recursive_split(text, max_tokens, count, separators=("\n\n", "\n", ". ", " ")):
    """Split on the coarsest separator present, then merge neighbouring pieces up to max_tokens."""
    if count(text) <= max_tokens or not separators:
        return [text]
    sep, finer = separators[0], separators[1:]
    if sep not in text:
        return recursive_split(text, max_tokens, count, finer)
    chunks, current = [], ""
    for piece in text.split(sep):
        candidate = f"{current}{sep}{piece}" if current else piece
        if count(candidate) <= max_tokens:
            current = candidate
            continue
        if current:
            chunks.append(current)
        if count(piece) <= max_tokens:
            current = piece
        else:
            chunks.extend(recursive_split(piece, max_tokens, count, finer))
            current = ""
    return chunks + [current] if current else chunks


def sentences(text):
    return [s.strip() for s in BOUNDARY.split(text) if s.strip()]


def semantic_split(sents, vectors, threshold, max_tokens, count):
    """Start a new chunk where adjacent sentences are less similar than `threshold`, or the chunk is full."""
    chunks, current = [], [sents[0]]
    for before, after, sentence in zip(vectors, vectors[1:], sents[1:]):
        if float(before @ after) < threshold or count(" ".join(current + [sentence])) > max_tokens:
            chunks.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)
    return chunks + [" ".join(current)]
```

- **`token_windows`** cuts fixed-size windows of tokens, optionally overlapping, and maps them back to the
  original text through the tokenizer's character offsets. It is simple and predictable, and it ignores
  structure: windows cut sentences and paragraphs in half.
- **`recursive_split`** follows the approach LangChain's `RecursiveCharacterTextSplitter` made popular:
  split on the coarsest separator present (paragraph breaks first, then lines, sentences and words), and
  merge neighbouring pieces back together while they fit. Chunks therefore end at natural boundaries
  whenever possible. Note the merge step: two short neighbouring paragraphs become one chunk.
- **`sentences`** splits at paragraph breaks and sentence ends with a regular expression. Abbreviations
  such as "e.g." fool it sometimes; production code uses a trained sentence splitter.
- **`semantic_split`** embeds every sentence and starts a new chunk wherever two adjacent sentences are
  less similar than a threshold, on the theory that a drop in similarity marks a change of topic. It
  costs one embedding per sentence on top of the chunk embeddings.

### Measuring it: which chunking finds the right document?

To compare chunkers, the documents must be longer than one chunk. The listing builds 648 synthetic
"reports" by concatenating 8 randomly chosen SciFact abstracts each, separated by blank lines, and asks
which report contains the abstract relevant to each claim. A report's score is the score of its best
chunk, and the embedding model is MiniLM, with its 256-token limit.

```python
"""chunk_eval.py — which chunking finds the right long document? 648 reports, each 8 unrelated abstracts."""
import numpy as np
from transformers import AutoTokenizer

from chunkers import recursive_split, semantic_split, sentences, token_windows
from eval_stats import paired_bootstrap_diff
from scifact import embed, load_scifact, ndcg_at_k, normalize, recall_at_k

MINILM = "sentence-transformers/all-MiniLM-L6-v2"                 # reads at most 256 tokens
tokenizer = AutoTokenizer.from_pretrained(MINILM)
count = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])

doc_ids, docs, queries, qrels = load_scifact()
order = np.random.default_rng(0).permutation(len(docs))
reports = ["\n\n".join(docs[j] for j in order[i:i + 8]) for i in range(0, len(docs), 8)]
report_of = {doc_ids[j]: f"r{i // 8}" for i, j in enumerate(order)}
report_qrels = {q: {report_of[d]: 1 for d in relevant} for q, relevant in qrels.items()}
Q = embed(MINILM, list(queries.values()), "query")


def evaluate(label, chunked):
    """A report scores as its best chunk (max over chunks), then reports are ranked per query."""
    texts = [chunk for chunks in chunked for chunk in chunks]
    owner = np.repeat(np.arange(len(reports)), [len(chunks) for chunks in chunked])
    S = Q @ normalize(embed(MINILM, texts)).T
    best = np.maximum.reduceat(S, np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]]), axis=1)
    rankings = [[f"r{j}" for j in np.argsort(-row)[:10]] for row in best]
    ndcg = np.array([ndcg_at_k(r, report_qrels[q]) for r, q in zip(rankings, queries)])
    found = np.mean([recall_at_k(r, report_qrels[q], k=5) for r, q in zip(rankings, queries)])
    sizes = [count(t) for t in texts]
    print(f"{label:<29}{len(texts):>7,} chunks  {np.mean(sizes):5.0f} tokens avg  "
          f"{np.mean(np.array(sizes) > 254):4.0%} truncated  "
          f"nDCG@10 {ndcg.mean():.3f}  Recall@5 {found:.3f}")
    return ndcg                                                       # per query, for paired comparisons


results = {"whole": evaluate("whole report, one vector", [[r] for r in reports])}
for size, overlap in ((250, 0), (128, 0), (128, 32), (64, 0)):
    results[size, overlap] = evaluate(f"token windows {size}, overlap {overlap}",
                                      [token_windows(r, tokenizer, size, overlap) for r in reports])
results["recursive"] = evaluate("recursive, paragraphs first",
                                [recursive_split(r, 250, count) for r in reports])

sents = [sentences(r) for r in reports]
vectors = normalize(embed(MINILM, [s for ss in sents for s in ss]))
per_report = np.split(vectors, np.cumsum([len(ss) for ss in sents])[:-1])
threshold = np.percentile(np.concatenate([(v[:-1] * v[1:]).sum(1) for v in per_report]), 5)
results["semantic"] = evaluate("semantic breakpoints",
                               [semantic_split(ss, v, threshold, 250, count)
                                for ss, v in zip(sents, per_report)])

print("\npaired differences in nDCG@10 (95% CI)")
for label, a, b in (("128-token windows vs 250", (250, 0), (128, 0)),
                    ("overlap 32 vs none, 128 tokens", (128, 0), (128, 32)),
                    ("64-token windows vs 128", (128, 0), (64, 0)),
                    ("recursive vs 250-token windows", (250, 0), "recursive"),
                    ("semantic vs recursive", "recursive", "semantic")):
    diff, lo, hi, _ = paired_bootstrap_diff(results[a], results[b])
    print(f"  {label:<32}{diff:+.3f} ({lo:+.3f} to {hi:+.3f})")
```

Output from our run:

```text
whole report, one vector         648 chunks   2681 tokens avg  100% truncated  nDCG@10 0.147  Recall@5 0.155
token windows 250, overlap 0   7,266 chunks    239 tokens avg    0% truncated  nDCG@10 0.607  Recall@5 0.687
token windows 128, overlap 0  13,896 chunks    125 tokens avg    0% truncated  nDCG@10 0.641  Recall@5 0.704
token windows 128, overlap 32 18,201 chunks    126 tokens avg    0% truncated  nDCG@10 0.654  Recall@5 0.709
token windows 64, overlap 0   27,459 chunks     63 tokens avg    0% truncated  nDCG@10 0.649  Recall@5 0.713
recursive, paragraphs first    9,754 chunks    178 tokens avg    0% truncated  nDCG@10 0.643  Recall@5 0.733
semantic breakpoints           9,048 chunks    192 tokens avg    0% truncated  nDCG@10 0.616  Recall@5 0.691

paired differences in nDCG@10 (95% CI)
  128-token windows vs 250        +0.034 (+0.006 to +0.062)
  overlap 32 vs none, 128 tokens  +0.014 (-0.008 to +0.035)
  64-token windows vs 128         +0.008 (-0.019 to +0.036)
  recursive vs 250-token windows  +0.037 (+0.010 to +0.063)
  semantic vs recursive           -0.028 (-0.050 to -0.006)
```

What the numbers show (the intervals are paired bootstrap intervals over the 300 claims):

- **One vector per long document fails.** A report averages 2,681 tokens, MiniLM reads the first 256, and
  the vector describes little more than the first abstract. nDCG@10 is 0.147. This is the truncation
  effect of the previous experiment at full scale.
- **Any chunking recovers most of the loss, and smaller chunks did better, up to a point.** Windows of 250
  tokens reach 0.607. Windows of 128 tokens add 0.034 (95% CI +0.006 to +0.062). Halving again to 64
  tokens added only 0.008 (−0.019 to +0.036), within noise, while the number of vectors doubles at each
  step (7,266, then 13,896, then 27,459). A plausible reason for the first gain: each SciFact claim states
  one specific finding, which a short window can match precisely.
- **Overlap's gain was small and uncertain.** Overlapping 128-token windows by 32 tokens changed nDCG@10
  by +0.014 (95% CI −0.008 to +0.035) and cost 31% more vectors (18,201 against 13,896). Overlap protects
  passages that would otherwise be cut in two; whether that is worth the extra vectors is a question for
  your own evaluation.
- **Following the structure beat fixed windows of the same maximum size.** Recursive splitting at 250
  tokens scored +0.037 (95% CI +0.010 to +0.063) against fixed 250-token windows, and it had the best
  Recall@5 of all (0.733). Its first separator, the blank line, falls exactly where one abstract ends and
  the next begins, so its chunks rarely mix two topics. Its chunks are also smaller on average (178 tokens
  against 239), because each one ends at the last boundary that fits rather than at exactly 250 tokens.
- **Semantic breakpoints did worse, at extra cost.** They scored −0.028 (95% CI −0.050 to −0.006) against
  recursive splitting, after embedding all 48,316 sentences separately to find the breakpoints. Semantic
  splitting has to infer topic boundaries from similarity, and the recursive splitter got them for free
  from the blank lines.

Two cautions apply. First, these reports are stitched together from unrelated abstracts, so every topic
boundary is sharp and marked by a blank line. Qu et al. (2024) found that semantic chunking's advantages
appeared mainly on stitched documents like these, and that on real documents fixed-size chunking was
usually as good; real documents rarely mark their topic changes this clearly, though headings and
paragraphs carry part of the same signal. Second, this measures whether the right *document* is found.
A RAG system also needs the chunk to hold enough context to answer from, and a 64-token window rarely
does. Small chunks for matching combined with larger units for reading is the idea behind the techniques
that follow.

```mermaid
flowchart TB
    subgraph I["At indexing time"]
        direction LR
        D["Document"] --> P["Split into parent<br/>sections; store<br/>them by id"] --> C["Split each parent<br/>into small children;<br/>embed only these"]
    end
    subgraph Q["At query time"]
        direction LR
        Q1["Search the<br/>child vectors"] --> Q2["Map the best children<br/>to their parents;<br/>drop duplicates"] --> Q3["Send the parent<br/>sections to<br/>the LLM"]
    end
    I --> Q
```

*Figure 5.6 — Parent–child ("small-to-big") retrieval. Small chunks give precise matching; their parent
sections give the LLM enough context to answer.*

### Beyond splitting: keeping the context

A chunk cut out of a document loses the context around it. "Revenue grew 3% over the previous quarter"
does not say whose revenue or which quarter. Four techniques put context back:

- **Parent–child retrieval** (Figure 5.6). Index small child chunks for precise matching; return their
  parent section to the LLM. Store a parent id with every child, and deduplicate when several children of
  one parent are retrieved.
- **Chunk headers.** Prepend the document title and the section path ("Annual report 2025 > Results >
  Revenue") to each chunk before embedding and indexing it. It costs nothing at query time and often
  helps lexical and dense retrieval alike.
- **Contextual retrieval** (Anthropic, 2024). An LLM writes a sentence or two placing each chunk in its
  document, and that text is prepended before embedding and before BM25 indexing. Anthropic reported
  that this reduced the rate at which the relevant chunk was missing from the top 20 by 35% with
  contextual embeddings alone, by 49% when combined with contextual BM25, and by 67% with reranking
  added. It costs one LLM call per chunk at indexing time, which prompt caching makes affordable (§11.6).
- **Late chunking** (Günther et al., 2024). Run the *whole document* through a long-context embedding
  model, then pool the token vectors of each chunk separately. Each chunk vector is computed with
  attention over the entire document, so it carries document context, at no extra cost per chunk.

### Choosing a strategy

1. **Respect the model's limit.** A chunk longer than the embedding model's maximum length is truncated
   without warning. Check the token-length distribution of your chunks, not just their average.
2. **Follow the document's structure.** Split Markdown and HTML at headings, code at function and class
   boundaries (parse it), and keep tables and lists whole. Structure-aware splitting is a dependable
   first improvement, because the authors have already grouped related text.
3. **Start in the range of 200–500 tokens with modest overlap** (10–20%), then measure. Smaller chunks
   match more precisely but carry less context and multiply the vector count; larger chunks dilute.
4. **Store metadata with every chunk:** document id, position, section path, title, dates and access
   labels. Filters (§5.8), citations and parent–child retrieval all depend on it.
5. **Version the chunker.** Changing chunk boundaries changes every vector, exactly like changing the
   model (§5.3).

> [!IMPORTANT]
> **Interview focus:** "How do you choose a chunking strategy?" Explain the forces: the embedding model's
> token limit (silent truncation), dilution of one vector across topics, and the LLM's context budget.
> Prefer structure-aware splitting at natural boundaries, sized in model tokens, with some overlap, and
> attach metadata. Mention parent–child retrieval, chunk headers, contextual retrieval and late chunking
> for restoring context, and say that chunk size is a hyperparameter you choose with a retrieval
> evaluation, not a default you copy. Note that semantic chunking's advantage is inconsistent on real
> documents.

---

## 5.8 Metadata Filtering

### Filters are part of the query

A pure vector search answers "which chunks are most similar to this query?" Real queries add
constraints: only this customer's documents, only what this user may read, only English, only the current
product version, only contracts signed after 2024. These constraints are evaluated on **metadata**
(Qdrant calls it the *payload*) stored with each vector, and the way a system combines them with
approximate search decides whether filtered queries are correct and fast.

```mermaid
flowchart LR
    subgraph P["Post-filter"]
        direction TB
        P1["ANN search:<br/>top k"] --> P2["Drop rows that fail<br/>the filter; often fewer<br/>than k remain"]
    end
    subgraph F["Filtered ANN"]
        direction TB
        F1["Traverse the index,<br/>keeping only rows<br/>that pass"] --> F2["Stop when k pass<br/>or the search<br/>budget runs out"]
    end
    subgraph B["Pre-filter"]
        direction TB
        B1["Find the matching<br/>rows with a<br/>payload index"] --> B2["Exact search over<br/>only those rows"]
    end
    P ~~~ F ~~~ B
```

*Figure 5.7 — Three ways to combine a filter with vector search. Real engines choose among them per
query, based on how many rows the filter matches.*

- **Post-filtering** runs the ANN search and then discards results that fail the filter. It is trivial
  to implement and correct for every row it returns, but if only 1% of rows pass, a top-10 search returns
  on average 0.1 results. Over-fetching (asking for 100 to keep 10) helps until the filter becomes more
  selective than the over-fetch factor.
- **Filtered ANN** checks the filter *during* the index traversal, so only passing rows enter the result.
  When very few rows pass, the traversal must visit many failing nodes to find enough passing ones, and
  in a graph index the passing nodes may not even be connected to each other.
- **Pre-filtering** first finds the rows that match (a payload index on the filtered field makes this
  fast) and then computes exact similarities for just those rows. It is exact, and fast whenever the
  matching set is small.

### Measuring it: filters of different selectivity

The listing builds one HNSW index over the 100,000 Wikipedia paragraph vectors used in §5.9 and runs four
methods under six filters. Four filters keep a random 50%, 10%, 1% and 0.1% of rows. Two filters model a
tenant or a document scope: "same article as the query", whose matching rows are about the query's topic,
and "an unrelated article", whose matching rows are not. Recall is measured against an exact search over
the matching rows.

```python
"""filtered_search.py — "top 10 where ...": post-filtering, filtered HNSW and brute force over the subset."""
import time

import faiss
import numpy as np
import pandas as pd

X, Q = np.load("cache/wiki_base.npy"), np.load("cache/wiki_queries.npy")
article = pd.read_parquet("cache/wiki_base.parquet")["article"].to_numpy()
query_article = pd.read_parquet("cache/wiki_queries.parquet")["article"].to_numpy()
faiss.omp_set_num_threads(1)
index = faiss.IndexHNSWFlat(X.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 100
index.add(X)
K, EF = 10, 64


def post_filter(q, allowed, fetch):
    index.hnsw.efSearch = max(EF, fetch)
    ids = index.search(q[None], fetch)[1][0]
    return [i for i in ids if i >= 0 and allowed[i]][:K]


def filtered_hnsw(q, allowed):
    bitmap = faiss.IDSelectorBitmap(np.packbits(allowed, bitorder="little"))     # one bit per row
    params = faiss.SearchParametersHNSW(sel=bitmap, efSearch=EF)
    return [i for i in index.search(q[None], K, params=params)[1][0] if i >= 0]


def brute_force(q, allowed):
    subset = np.flatnonzero(allowed)
    return subset[np.argsort(-(X[subset] @ q))[:K]].tolist()


methods = {"post-filter top 10": lambda q, a: post_filter(q, a, K),
           "post-filter top 100": lambda q, a: post_filter(q, a, 100),
           "filtered HNSW": filtered_hnsw, "brute force on subset": brute_force}
rng = np.random.default_rng(0)
random_tag = rng.random(len(X))
present = np.unique(article)
other_article = [rng.choice(present[present != a]) for a in query_article]   # never the query's own
filters = {f"random {s:.1%} of rows": lambda i, mask=random_tag < s: mask for s in (0.5, 0.1, 0.01, 0.001)}
filters["same article as the query"] = lambda i: article == query_article[i]
filters["an unrelated article"] = lambda i: article == other_article[i]

for name, make_mask in filters.items():
    masks = [make_mask(i) for i in range(len(Q))]
    keep = [i for i, m in enumerate(masks) if m.any()]             # skip filters that match no row
    truth = [set(brute_force(Q[i], masks[i])) for i in keep]
    print(f"{name} (on average {np.mean([masks[i].sum() for i in keep]):,.0f} rows match)")
    for label, method in methods.items():
        found, seconds = [], []
        for q, m in ((Q[i], masks[i]) for i in keep):
            start = time.perf_counter()
            found.append(method(q, m))
            seconds.append(time.perf_counter() - start)
        recall = np.mean([len(set(f) & t) / len(t) for f, t in zip(found, truth)])
        returned, wanted = np.mean([len(f) for f in found]), np.mean([len(t) for t in truth])
        print(f"  {label:<22} results {returned:4.1f} of {wanted:4.1f}"
              f"   recall {recall:.3f}   {1e3 * np.median(seconds):6.2f} ms/query")
```

Output from our run:

```text
random 50.0% of rows (on average 50,098 rows match)
  post-filter top 10     results  5.1 of 10.0   recall 0.512     0.29 ms/query
  post-filter top 100    results 10.0 of 10.0   recall 0.994     0.46 ms/query
  filtered HNSW          results 10.0 of 10.0   recall 0.989     0.32 ms/query
  brute force on subset  results 10.0 of 10.0   recall 1.000    30.28 ms/query
random 10.0% of rows (on average 10,176 rows match)
  post-filter top 10     results  1.0 of 10.0   recall 0.100     0.29 ms/query
  post-filter top 100    results  8.8 of 10.0   recall 0.865     0.48 ms/query
  filtered HNSW          results 10.0 of 10.0   recall 0.915     0.33 ms/query
  brute force on subset  results 10.0 of 10.0   recall 1.000     6.71 ms/query
random 1.0% of rows (on average 987 rows match)
  post-filter top 10     results  0.1 of 10.0   recall 0.009     0.29 ms/query
  post-filter top 100    results  1.0 of 10.0   recall 0.096     0.45 ms/query
  filtered HNSW          results  9.2 of 10.0   recall 0.486     0.31 ms/query
  brute force on subset  results 10.0 of 10.0   recall 1.000     0.69 ms/query
random 0.1% of rows (on average 90 rows match)
  post-filter top 10     results  0.0 of 10.0   recall 0.001     0.29 ms/query
  post-filter top 100    results  0.1 of 10.0   recall 0.008     0.45 ms/query
  filtered HNSW          results  1.1 of 10.0   recall 0.092     0.31 ms/query
  brute force on subset  results 10.0 of 10.0   recall 1.000     0.03 ms/query
same article as the query (on average 32 rows match)
  post-filter top 10     results  5.9 of  9.5   recall 0.610     0.29 ms/query
  post-filter top 100    results  8.2 of  9.5   recall 0.853     0.46 ms/query
  filtered HNSW          results  9.1 of  9.5   recall 0.938     0.32 ms/query
  brute force on subset  results  9.5 of  9.5   recall 1.000     0.02 ms/query
an unrelated article (on average 19 rows match)
  post-filter top 10     results  0.0 of  8.8   recall 0.000     0.29 ms/query
  post-filter top 100    results  0.0 of  8.8   recall 0.002     0.46 ms/query
  filtered HNSW          results  0.2 of  8.8   recall 0.020     0.40 ms/query
  brute force on subset  results  8.8 of  8.8   recall 1.000     0.03 ms/query
```

What the numbers show:

- **Post-filtering returns about k × selectivity results.** A top-10 search kept 5.1 results under the
  50% filter and 1.0 under the 10% filter. Fetching 100 instead rescued the 50% filter (99.4% recall) and
  most of the 10% filter (8.8 results), and failed once the filter was more selective than the over-fetch
  factor: 1.0 result under the 1% filter.
- **Filtered HNSW stays fast and loses recall as the filter tightens.** It returned full result sets down
  to the 10% filter, with 91.5% recall. Under the 1% filter it still returned 9.2 results, but only 48.6%
  of the true top 10 were among them, and under the 0.1% filter it returned one result on average. The
  search explores about the same number of nodes whatever the filter (`efSearch` = 64), and when 99% of
  them fail the filter, it finds few of the passing ones.
- **Where the matching rows sit matters as much as how many there are.** The two scope filters match
  similar numbers of rows, 32 and 19 on average. Yet filtered HNSW found 93.8% of the true results for
  the query's own article and 2% for an unrelated one. The query's own article lies along the path the
  graph search follows anyway; the unrelated article lies in a region the search never reaches. A tenant
  or permission filter can fall in either case: a query about a topic the tenant's documents cover behaves
  like the first, a query about anything else like the second.
- **Exact search over the matching rows is always correct, and fastest when they are few.** It took
  0.69 ms for the 987 rows of the 1% filter and 0.03 ms for 90 rows. For half the collection it took
  30 ms. Our NumPy version copies the matching rows before scoring them, which makes it even slower than
  FAISS's exact search over all 100,000 rows (9.5 ms in §5.9); a real engine scans in place.

The right method therefore depends on how many rows the filter matches. On this data, exact search over
the subset was ten times faster than filtered HNSW at 0.1% of the rows and still cost under a millisecond
at 1%, where filtered HNSW had already lost half its recall. From 10% upward, filtered HNSW was 20 to 100
times faster than exact search, with recall above 90%. This is exactly the decision that query planners in
vector databases make per query from a cardinality estimate, and the reason for techniques that keep
filtered graph traversal connected in between.

### How production systems handle filters

- **Qdrant** builds payload indexes on the fields you declare and estimates each filter's cardinality.
  Below a threshold it searches the matching points exactly through the payload index; above it, it uses
  a filterable HNSW graph, to which it adds extra links within payload values so filtered traversals stay
  connected.
- **Weaviate** offers filter strategies for its HNSW index (*sweeping*, and *ACORN*, after Patel et al.,
  2024, which keeps traversing through failing nodes' neighbours) and switches to a flat search when the
  filter matches fewer objects than a configurable cutoff.
- **pgvector** relies on PostgreSQL's planner. An HNSW index scan returns at most `hnsw.ef_search`
  candidates (40 by default), which are then filtered, so a selective `WHERE` clause can return too few
  rows. Version 0.8.0 added *iterative index scans* (`SET hnsw.iterative_scan = relaxed_order`), which
  keep scanning until enough rows pass, up to `hnsw.max_scan_tuples` (20,000 by default). For a few large
  tenants, partial indexes or table partitioning give each tenant its own index.
- **Pinecone** applies a metadata filter expression inside its query engine, and *namespaces* partition
  an index so that each query searches only one tenant's records.
- **FAISS** accepts an `IDSelector` at search time, as in the listing, and leaves the planning to you.

### Multi-tenancy

| Design | How | Strengths | Weaknesses |
|--------|-----|-----------|------------|
| Shared index, tenant filter | Every vector carries `tenant_id`; every query filters on it | One index to operate; good for many small tenants | Correctness depends on every query having the filter; filtered search must be efficient |
| Partition per tenant | Pinecone namespaces, Weaviate tenants, Qdrant tenant-aware payload indexes and shards, PostgreSQL partitions | Isolation and fast per-tenant search; dropping a tenant is cheap | Many partitions to manage; cross-tenant search is harder |
| Index per tenant | Separate collection, database or cluster | Strongest isolation, per-tenant tuning and regions | Overhead per index; impractical for thousands of small tenants |

Most SaaS products start with a shared index plus a tenant filter, use partitions when tenants grow or
when per-tenant deletion must be cheap (for data-protection requests), and give dedicated indexes to the
few largest customers.

### Access control

Retrieval-augmented systems inherit the permissions problem of the documents they index:

- **Filter inside retrieval.** Translate the user's identity into a filter (tenant, groups, document
  labels) and apply it in the search query. Never retrieve unauthorized text and ask the LLM to ignore it:
  anything in the prompt can leak into the answer.
- **Derive permissions from the session, not from the request.** The filter must come from the
  authenticated session, never from a parameter the client or the model can set (§9.16 returns to this
  for agents).
- **Sync access labels from the source.** When permissions change in the source system, update the
  metadata; no re-embedding is needed. Deletions must reach the index too.
- **Test it.** Keep a retrieval test that searches as user A with queries that match user B's documents,
  and fails if anything comes back.

> [!IMPORTANT]
> **Interview focus:** "Design multi-tenant retrieval with per-user permissions." Store tenant and access
> labels as metadata on every chunk, derive the filter from the authenticated session, and enforce it in
> the search query, not in the prompt. Discuss post-filtering (too few results), filtered ANN (degrades
> when the filter is very selective) and pre-filtering with exact search (best for small matching sets),
> and how engines choose among them (payload indexes, cardinality estimates, iterative scans). Compare a
> shared index with partitions per tenant, and mention deletion propagation and a cross-tenant leakage
> test.

---

## 5.9 Vector Indexing and Approximate Nearest-Neighbor Search

### Why exact search stops scaling

Exact search compares the query with every stored vector: $n \times d$ multiply-adds per query, and, more
importantly, reading all $n \times d \times 4$ bytes from memory. For 100,000 vectors of 384 dimensions
that is 154 MB per query; for 100 million it is 154 GB. Latency grows linearly with the collection, and
memory bandwidth, not arithmetic, is the bottleneck.

Classic spatial indexes do not rescue us. Trees such as k-d trees prune the search space well in two or
three dimensions, but in hundreds of dimensions almost every branch must be explored, and they degrade to
a slow linear scan. **Approximate nearest-neighbor (ANN)** indexes accept that they will sometimes miss
one of the true nearest neighbors in exchange for examining a tiny fraction of the collection. Every ANN
index is judged on the same dimensions:

| Dimension | Question | Typical measure |
|-----------|----------|-----------------|
| Recall | How many of the true top k does it return? | recall@10 against exact search |
| Latency | How long does one query take? | median and p99 milliseconds, or queries per second |
| Memory | How many bytes per vector, including the index structure? | MB per million vectors |
| Build | How long to build, and does it need training data? | seconds; training required or not |
| Updates | Can it insert, delete and update in place? | supported or rebuild needed |
| Filters | Does it stay accurate and fast under selective filters? | §5.8 |

### The index families

- **Graph indexes** link each vector to near neighbors and search by walking the graph: HNSW (Malkov and
  Yashunin, 2018) and Vamana, the graph inside DiskANN (Subramanya et al., 2019). They give the best
  recall at low latency in memory, and they cost memory for the links (§5.10).
- **Partition indexes** cluster the vectors and search only the clusters nearest the query: the inverted
  file (IVF), and SPANN (Chen et al., 2021), which keeps the cluster lists on SSD. They build quickly and
  need little extra memory, but need training data (§5.11).
- **Quantization** compresses the vectors themselves: scalar and binary quantization (§5.3), product
  quantization (PQ; Jégou et al., 2011) and its rotated variant OPQ (Ge et al., 2013). It is combined with
  either family above, and usually followed by re-ranking with exact vectors (§5.11).
- **Hashing and trees** (locality-sensitive hashing, Annoy's random-projection trees) came first and are
  now rarely the best choice for dense text embeddings.

ANN-Benchmarks (Aumüller et al., 2020) compares implementations on public datasets with recall–throughput
curves, and is the right place to look before trusting a vendor's chart.

### The benchmark data

The next three sections measure indexes on 100,000 Wikipedia paragraphs embedded with MiniLM, plus 1,000
held-out paragraphs used as queries. The data preparation runs once and took 36 minutes on our laptop
CPU.

```python
"""ann_data.py — 101,000 Wikipedia paragraphs from WikiText-103, embedded once with all-MiniLM-L6-v2."""
import re

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

path = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet",
                       repo_type="dataset")
article, rows = -1, []
for line in pd.read_parquet(path)["text"].str.strip():
    if line.startswith("= ") and not line.startswith("= ="):            # "= Title =" starts a new article
        article += 1
    elif not line.startswith("=") and 40 <= len(line.split()) <= 200:
        rows.append((article, re.sub(r" @(.)@ ", r"\1", line)))          # "1 @,@ 000" -> "1,000"
        if len(rows) == 101_000:
            break
data = pd.DataFrame(rows, columns=["article", "text"])

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
vectors = model.encode(data["text"].tolist(), batch_size=64, convert_to_numpy=True)   # unit length
is_query = np.zeros(len(data), bool)
is_query[np.random.default_rng(0).permutation(len(data))[:1_000]] = True
np.save("cache/wiki_base.npy", vectors[~is_query])
np.save("cache/wiki_queries.npy", vectors[is_query])
data[~is_query].to_parquet("cache/wiki_base.parquet")
data[is_query].to_parquet("cache/wiki_queries.parquet")
print(f"{(~is_query).sum():,} base vectors and {is_query.sum():,} queries from {article + 1:,} articles, "
      f"{vectors.shape[1]} dimensions")
```

Output from our run:

```text
100,000 base vectors and 1,000 queries from 5,387 articles, 384 dimensions
```

The article number recorded for each paragraph is used by the filtering experiment in §5.8.

### Measuring it: four index types on one CPU core

The listing builds each index with FAISS (Douze et al., 2024), the library from Meta that most vector
search systems either use or benchmark against. It measures recall@10 against exact search and the
median latency of single-query searches, which is what an online service sees, on one CPU thread, so
that algorithms rather than parallelism are compared.

```python
"""ann_bench.py — exact search vs HNSW vs IVF vs IVF-PQ on 100,000 MiniLM vectors, on one CPU core."""
import time

import faiss
import numpy as np

X, Q = np.load("cache/wiki_base.npy"), np.load("cache/wiki_queries.npy")
d, K = X.shape[1], 10
faiss.omp_set_num_threads(1)                         # compare algorithms, not parallelism


def build(index, train=False):
    start = time.perf_counter()
    if train:
        index.train(X)
    index.add(X)
    return time.perf_counter() - start


def megabytes(index):
    return faiss.serialize_index(index).size / 1e6


def search(index):
    """One query per call, as an online service sees them; returns the ids and the median latency in ms."""
    ids, seconds = np.empty((len(Q), K), dtype=np.int64), []
    for i in range(len(Q)):
        start = time.perf_counter()
        ids[i] = index.search(Q[i:i + 1], K)[1][0]
        seconds.append(time.perf_counter() - start)
    return ids, 1e3 * np.median(seconds)


def report(label, index):
    found, ms = search(index)
    recall = (found[:, :, None] == truth[:, None, :]).any(2).mean()
    print(f"  {label:<22} recall@10 {recall:.3f}   {ms:7.3f} ms/query")


flat = faiss.IndexFlatIP(d)
seconds = build(flat)
truth, ms = search(flat)
print(f"exact search (IndexFlatIP): {megabytes(flat):.0f} MB, {ms:.2f} ms/query, recall 1 by definition")
del flat

for M in (16, 32):
    hnsw = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 100
    seconds = build(hnsw)
    print(f"HNSW, M={M}, efConstruction=100: built in {seconds:.0f} s, {megabytes(hnsw):.0f} MB")
    for ef in (16, 32, 64, 128, 256):
        hnsw.hnsw.efSearch = ef
        report(f"efSearch={ef}", hnsw)
    del hnsw

ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 1024, faiss.METRIC_INNER_PRODUCT)
seconds = build(ivf, train=True)
print(f"IVF-Flat, 1,024 lists: trained and built in {seconds:.0f} s, {megabytes(ivf):.0f} MB")
for nprobe in (1, 4, 16, 64):
    ivf.nprobe = nprobe
    report(f"nprobe={nprobe}", ivf)
del ivf

ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, 1024, 48, 8, faiss.METRIC_INNER_PRODUCT)  # 48-byte codes
refined = faiss.IndexRefineFlat(ivfpq)               # also keeps the full vectors, to re-rank PQ candidates
seconds = build(refined, train=True)
print(f"IVF-PQ, 1,024 lists, 48 x 8-bit codes: trained and built in {seconds:.0f} s, "
      f"{megabytes(ivfpq):.0f} MB ({megabytes(refined):.0f} MB with the full vectors kept for re-ranking)")
for nprobe in (4, 16, 64):
    ivfpq.nprobe = nprobe
    report(f"nprobe={nprobe}", ivfpq)
refined.k_factor = 10                                # fetch 100 candidates by PQ, re-rank them exactly
for nprobe in (16, 64):
    ivfpq.nprobe = nprobe
    report(f"nprobe={nprobe}, re-ranked", refined)
```

Output from our run:

```text
exact search (IndexFlatIP): 154 MB, 9.47 ms/query, recall 1 by definition
HNSW, M=16, efConstruction=100: built in 38 s, 168 MB
  efSearch=16            recall@10 0.937     0.079 ms/query
  efSearch=32            recall@10 0.976     0.125 ms/query
  efSearch=64            recall@10 0.991     0.215 ms/query
  efSearch=128           recall@10 0.996     0.403 ms/query
  efSearch=256           recall@10 0.999     0.760 ms/query
HNSW, M=32, efConstruction=100: built in 43 s, 181 MB
  efSearch=16            recall@10 0.957     0.102 ms/query
  efSearch=32            recall@10 0.983     0.158 ms/query
  efSearch=64            recall@10 0.995     0.280 ms/query
  efSearch=128           recall@10 0.998     0.505 ms/query
  efSearch=256           recall@10 0.999     0.935 ms/query
IVF-Flat, 1,024 lists: trained and built in 4 s, 156 MB
  nprobe=1               recall@10 0.575     0.092 ms/query
  nprobe=4               recall@10 0.798     0.129 ms/query
  nprobe=16              recall@10 0.924     0.286 ms/query
  nprobe=64              recall@10 0.981     0.799 ms/query
IVF-PQ, 1,024 lists, 48 x 8-bit codes: trained and built in 61 s, 8 MB (161 MB with the full vectors kept for re-ranking)
  nprobe=4               recall@10 0.660     0.135 ms/query
  nprobe=16              recall@10 0.714     0.189 ms/query
  nprobe=64              recall@10 0.728     0.405 ms/query
  nprobe=16, re-ranked   recall@10 0.922     0.231 ms/query
  nprobe=64, re-ranked   recall@10 0.973     0.447 ms/query
```

What the numbers show (single queries on one core, median latency):

- **HNSW is the clear winner in memory.** With M = 16 and efSearch = 64 it found 99.1% of the true top 10
  in 0.215 ms, 44 times faster than exact search (9.47 ms). At efSearch = 16 it was 120 times faster and
  still found 93.7%. One parameter, efSearch, moves it along the whole curve at query time.
- **The links cost what §5.10 predicts.** The graph added 14 MB to the 154 MB of vectors at M = 16 and
  27 MB at M = 32, about 2M × 4 bytes per vector.
- **Doubling M bought little here.** M = 32 had higher recall at each efSearch, but each search step cost
  more, so at equal latency the two curves nearly coincide, and the build took 13% longer. hnswlib's
  documentation advises higher M for data of high intrinsic dimensionality and for high recall targets,
  and lower M otherwise. That is a reason to measure on your own data rather than copy a default.
- **IVF builds ten times faster and needs many probes.** Training and adding took 4 s against about 40 s
  for HNSW, and the index adds almost no memory. But with one probe it found only 57.5% of the neighbors,
  because a query's neighbors often sit in adjacent cells. It needed 64 probes (6% of the lists) for 98.1%,
  at 0.80 ms, about five times slower than HNSW at the same recall.
- **Product quantization caps recall until you re-rank.** The IVF-PQ index occupies 8 MB instead of
  154 MB. Without re-ranking its recall stopped at about 73% however many lists it probed, because 48-byte
  codes cannot order the near-ties among the closest neighbors. Re-ranking 100 PQ candidates with exact
  vectors raised recall to 97.3% at 0.45 ms, but keeping those vectors in RAM brings the memory back to
  161 MB. Production systems keep them on SSD instead (§5.11).

Two cautions apply to any benchmark like this one. Exact search grows linearly with the collection: at
9.5 ms per query for 100,000 vectors on one core, a million would take about 95 ms, acceptable for
offline jobs and modest query rates, too slow for a busy interactive service. HNSW's cost grows far more
slowly with the collection's size. So these ratios are specific to this size, this data and this CPU;
rerun the benchmark at your own scale, and measure p99 latency and concurrent throughput as well as the
median.

> [!IMPORTANT]
> **Interview focus:** "Why do vector databases use approximate search, and how do you evaluate an
> index?" Exact search reads every vector for every query, so latency and memory bandwidth grow linearly;
> tree indexes fail in high dimensions. ANN indexes trade a little recall for large speedups. Evaluate
> them on recall@k against exact search at a target latency (median and p99), memory per vector including
> the index, build time and training needs, update and delete support, and behavior under filters. Mention
> that exact search is often fast enough up to about a million vectors at modest query rates (it took
> 9.5 ms per query for 100,000 vectors on one laptop core above), and batching queries helps further.

---

## 5.10 HNSW in Depth

### Navigable graphs

Imagine every vector as a node, linked to a handful of its nearest neighbors. To search, start anywhere,
look at the current node's neighbors, move to whichever is most similar to the query, and repeat until no
neighbor is better. This *greedy routing* works when the graph is **navigable**: from any node, some
neighbor is always closer to wherever you want to go. Two refinements make it reliable:

- **Beam search.** Instead of following one path, keep the `ef` best nodes found so far and always expand
  the most promising unexpanded one. A larger `ef` explores more of the graph and escapes local minima,
  at the cost of more similarity computations.
- **Long-range links.** A graph with only short links forces many small hops across the space. In a
  *navigable small world* (NSW) graph built by inserting nodes one at a time, the earliest nodes are linked
  while the graph is still sparse, so their links span long distances and act as express routes.

The listing builds an NSW graph from scratch over 20,000 of the paragraph vectors: each new node is linked
to the 16 most similar nodes that a beam search of the graph so far can find, and each node's degree is
capped at 32. It then searches with different beam widths, starting either from a fixed node or from the
best of 200 randomly sampled nodes.

```python
"""nsw_scratch.py — the idea inside HNSW: best-first search on a proximity graph, written from scratch."""
import heapq

import numpy as np

X, Q = np.load("cache/wiki_base.npy")[:20_000], np.load("cache/wiki_queries.npy")[:200]
truth = np.argsort(-(Q @ X.T), axis=1)[:, :10]


def beam_search(graph, query, entry, ef):
    """Expand the most similar unexpanded node until none can improve the `ef` best found so far."""
    s = float(X[entry] @ query)
    visited, frontier, best = {entry}, [(-s, entry)], [(s, entry)]   # max-heap (negated) and min-heap
    while frontier:
        neg, node = heapq.heappop(frontier)
        if len(best) >= ef and -neg < best[0][0]:
            break                                    # closest unexpanded node is worse than the worst kept
        new = [n for n in graph[node] if n not in visited]
        visited.update(new)
        for n, s in zip(new, X[new] @ query if new else []):
            if len(best) < ef or s > best[0][0]:
                heapq.heappush(frontier, (-s, n))
                heapq.heappush(best, (s, n))
                if len(best) > ef:
                    heapq.heappop(best)
    return [n for _, n in sorted(best, reverse=True)], len(visited)


def build(M=16, ef_construction=64):
    """Insert nodes one at a time, linking each to the M most similar nodes a search of the graph finds."""
    graph = [[] for _ in X]
    for i in range(1, len(X)):
        for j in beam_search(graph, X[i], 0, ef_construction)[0][:M]:
            graph[i].append(j)
            graph[j].append(i)
            if len(graph[j]) > 2 * M:                # cap the degree: keep j's 2M most similar neighbours
                nbrs = np.array(graph[j])
                graph[j] = nbrs[np.argsort(-(X[nbrs] @ X[j]))[:2 * M]].tolist()
    return graph


graph = build()
sample = np.random.default_rng(0).choice(len(X), 200, replace=False)    # a crude "upper layer"
entries = {"entry: node 0": (lambda q: 0, 0),
           "entry: best of 200 sampled": (lambda q: int(sample[np.argmax(X[sample] @ q)]), len(sample))}
print(f"graph over {len(X):,} vectors, {np.mean([len(g) for g in graph]):.1f} links per node on average")
for label, (pick_entry, extra_cost) in entries.items():
    for ef in (10, 20, 50, 100):
        results = [beam_search(graph, q, pick_entry(q), ef) for q in Q]
        recall = np.mean([len(set(found[:10]) & set(t)) / 10 for (found, _), t in zip(results, truth)])
        cost = extra_cost + np.mean([visited for _, visited in results])
        print(f"  {label:<27} ef={ef:<4} recall@10 {recall:.3f}   similarities computed {cost:5.0f} "
              f"of {len(X):,}")
```

Output from our run:

```text
graph over 20,000 vectors, 26.4 links per node on average
  entry: node 0               ef=10   recall@10 0.834   similarities computed   261 of 20,000
  entry: node 0               ef=20   recall@10 0.932   similarities computed   348 of 20,000
  entry: node 0               ef=50   recall@10 0.982   similarities computed   578 of 20,000
  entry: node 0               ef=100  recall@10 0.994   similarities computed   937 of 20,000
  entry: best of 200 sampled  ef=10   recall@10 0.897   similarities computed   367 of 20,000
  entry: best of 200 sampled  ef=20   recall@10 0.953   similarities computed   446 of 20,000
  entry: best of 200 sampled  ef=50   recall@10 0.978   similarities computed   674 of 20,000
  entry: best of 200 sampled  ef=100  recall@10 0.995   similarities computed  1046 of 20,000
```

The listing counts similarity computations rather than milliseconds, because Python's overhead would
dominate any timing; the count is what an optimized implementation would pay for.

- **A graph search examines a few percent of the collection.** With `ef` = 50, a search computed 578
  similarities, 2.9% of the 20,000 vectors, and found 98.2% of the true top 10.
- **`ef` is the dial between recall and work.** From `ef` = 10 to 100, recall rose from 83.4% to 99.4%
  while the work grew 3.6 times (261 to 937 similarities).
- **A better entry point helps narrow beams, at a price.** Starting from the best of 200 sampled nodes
  raised recall at `ef` = 10 from 83.4% to 89.7%, but the sampling itself cost 200 similarities. Spending
  a similar budget on a wider beam did better: `ef` = 20 from node 0 used 348 similarities and found
  93.2%. From `ef` = 50 up, the entry point made no difference beyond a few thousandths.
- **Links accumulate.** Each node was linked to up to 16 neighbors when inserted, and later nodes linked
  back to it until the cap of 32, which gives the average of 26.4.

The entry-point result is the motivation for HNSW's hierarchy: instead of 200 comparisons to find a good
starting node, its sparse upper layers reach one in a handful of hops.

### The hierarchy

**HNSW** (Malkov and Yashunin, 2018) organizes the graph into layers, like an express train network
above a local one:

```mermaid
flowchart TB
    subgraph L2["Layer 2: long links"]
        direction LR
        A2(("A")) --- E2(("E"))
    end
    subgraph L1["Layer 1: medium links"]
        direction LR
        A1(("A")) --- C1(("C")) --- E1(("E")) --- G1(("G"))
    end
    subgraph L0["Layer 0: every node"]
        direction LR
        A0(("A")) --- B0(("B")) --- C0(("C")) --- D0(("D")) --- E0(("E")) --- F0(("F")) --- G0(("G")) --- H0(("H"))
    end
    L2 -.->|"descend at the best node"| L1
    L1 -.->|"descend at the best node"| L0
```

*Figure 5.8 — The layers of an HNSW graph. A search enters at the top, moves greedily across the sparse
upper layers to the right region, and runs a full beam search only in the dense bottom layer.*

How the structure is used:

- **Levels.** Every inserted vector gets a random maximum level drawn from an exponentially decaying
  distribution, so each layer has a constant fraction of the nodes of the layer below. Every node is in
  layer 0; only a few reach the top.
- **Search.** Start at the entry point on the top layer and walk greedily to the node closest to the
  query. Use that node as the starting point one layer down, and repeat. On layer 0, run a beam search of
  width `efSearch` and return the best `k`. The upper layers replace the "best of 200 sampled" entry point
  from the experiment above with a structure that finds a good entry point in a logarithmic number of hops.
- **Insertion.** A new node searches for its nearest neighbors on each of its layers with a beam of width
  `efConstruction`, and links to up to `M` of them, chosen with a heuristic that prefers neighbors in
  different directions over a tight cluster of near-duplicates. That keeps long links and connectivity.
  In FAISS and hnswlib, nodes may have up to 2M links on layer 0 and M on the layers above.

### The parameters and what they cost

- **`M`** (links per node) sets the graph's density. Higher `M` gives better recall at a given `efSearch`,
  slower builds and more memory: layer 0 stores 2M neighbor ids of 4 bytes each, so M = 32 adds 256
  bytes per vector on top of the 1,536 bytes of a 384-dimensional float32 vector.
- **`efConstruction`** sets how carefully each node's neighbors are chosen. Higher values build a better
  graph more slowly; the cost is paid once.
- **`efSearch`** is the query-time knob, adjustable per query: higher means higher recall and higher
  latency. It must be at least `k`. Tune it to reach your recall target at your latency budget.

Defaults differ between systems: pgvector uses m = 16 and ef_construction = 64, Qdrant m = 16 and
ef_construct = 100, Weaviate an efConstruction of 128, and FAISS an efConstruction of 40, which the listing
in §5.9 raised to 100. Check the defaults of the system you use rather than assuming them.

### Operating HNSW

- **Everything lives in RAM.** HNSW searches touch random nodes, so vectors and links must be in memory
  for low latency. Memory, not CPU, usually decides the cost of an HNSW deployment; quantized vectors
  (§5.3) or disk-based indexes (§5.11) are the remedies.
- **Deletes are tombstones.** Removing a node from a graph would break the paths through it, so engines
  mark deleted nodes and skip them in results, then repair or rebuild in the background. A collection with
  heavy churn needs that maintenance to keep recall up.
- **Builds are expensive.** Inserting a vector costs a full beam search. Bulk loads are faster with the
  index built after loading, or with parallel builds, and some engines build indexes per segment in the
  background while new data is searched exactly.
- **Filters interact with the graph**, as §5.8 measured.

> [!IMPORTANT]
> **Interview focus:** "How does HNSW work, and what do M, efConstruction and efSearch do?" Describe the
> layered proximity graph: greedy descent through sparse upper layers to find an entry point, then beam
> search of width efSearch on layer 0. M is the number of links per node (recall versus memory and build
> time), efConstruction is the beam width during insertion (graph quality versus build time) and efSearch
> is the query-time recall–latency knob. Mention memory (vectors plus about 2M × 4 bytes of links per
> vector on layer 0), tombstone deletes, and why everything must sit in RAM.

---

## 5.11 IVF, Product Quantization and Disk-Based Indexes

### The inverted file

An **inverted file (IVF)** index partitions the vectors with k-means. Training finds `nlist` centroids,
and every vector is stored in the list of its nearest centroid. A query is compared with all centroids,
and only the `nprobe` closest lists are scanned exactly. The cost per query is about
$\text{nlist} + \text{nprobe} \times n / \text{nlist}$ comparisons instead of $n$. FAISS's guidelines
suggest an `nlist` between about $4\sqrt{n}$ and $16\sqrt{n}$.

IVF's weak spot is the boundary between cells: a query near the edge of its cell may have true neighbors
in the next one, which `nprobe = 1` never visits. Raising `nprobe` fixes this at linear cost. IVF needs
training data that resembles what will be stored, and a collection whose content drifts far from the
training sample ends up with unbalanced lists, and needs retraining.

### Product quantization

**Product quantization** (Jégou et al., 2011) compresses each vector instead. Split the 384 dimensions into
`m` = 48 sub-vectors of 8 dimensions; run k-means with 256 centroids in each 8-dimensional subspace; store
each sub-vector as the one-byte id of its nearest centroid. A vector becomes 48 bytes instead of 1,536.

To score, the query is *not* compressed. For each subspace, compute the query sub-vector's dot product with
all 256 centroids once, giving a table of 48 × 256 numbers. A stored vector's approximate score is then the
sum of 48 table lookups, one per code. This is **asymmetric distance computation** (ADC). Because the
approximation errors shuffle near-ties, systems fetch more candidates than needed and re-rank them with
exact vectors kept in RAM or on SSD.

```mermaid
flowchart TB
    subgraph T["Build"]
        direction LR
        T1["k-means finds<br/>nlist centroids"] --> T2["Each vector joins its<br/>nearest centroid's list"] --> T3["PQ encodes each<br/>residual in m bytes"]
    end
    subgraph S["Search"]
        direction LR
        S1["Find the nprobe<br/>nearest centroids"] --> S2["Score their lists<br/>with lookup tables"] --> S3["Re-rank the best<br/>candidates exactly"]
    end
    T --> S
```

*Figure 5.9 — IVF-PQ. The inverted file limits which vectors are scored; product quantization makes
scoring each one cheap; re-ranking restores the order at the top.*

In IVF-PQ the codes describe each vector's *residual*, its offset from its centroid, which has a smaller
range than the vector itself and is therefore encoded more accurately. **OPQ** (Ge et al., 2013) adds a
learned rotation before splitting, so that the variance is spread evenly across the sub-vectors.

### From scratch, then with FAISS

The listing implements k-means, an inverted file and product quantization with NumPy on 50,000 of the
paragraph vectors.

```python
"""ivfpq_scratch.py — an inverted file and product quantization from scratch, scored against brute force."""
import numpy as np

X, Q = np.load("cache/wiki_base.npy")[:50_000], np.load("cache/wiki_queries.npy")[:200]
truth = np.argsort(-(Q @ X.T), axis=1)[:, :10]
recall = lambda found: np.mean([len(set(f[:10]) & set(t)) / 10 for f, t in zip(found, truth)])


def kmeans(x, k, iters=15, seed=0):
    """Lloyd's algorithm: assign each point to its nearest centroid, move centroids to their means."""
    centroids = x[np.random.default_rng(seed).choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmin((centroids ** 2).sum(1) - 2 * x @ centroids.T, axis=1)   # ||x-c||^2 - ||x||^2
        for c in range(k):
            members = x[assign == c]
            if len(members):
                centroids[c] = members.mean(0)
    return centroids, np.argmin((centroids ** 2).sum(1) - 2 * x @ centroids.T, axis=1)


# Inverted file (IVF): cluster the vectors, then search only the lists of the closest clusters.
centroids, assign = kmeans(X, 256)
lists = [np.flatnonzero(assign == c) for c in range(len(centroids))]
for nprobe in (1, 4, 16, 64):
    found, scanned = [], 0
    for q in Q:
        probe = np.argsort((centroids ** 2).sum(1) - 2 * centroids @ q)[:nprobe]
        candidates = np.concatenate([lists[c] for c in probe])
        found.append(candidates[np.argsort(-(X[candidates] @ q))[:10]])
        scanned += len(candidates)
    print(f"IVF, 256 lists, nprobe={nprobe:<3} recall@10 {recall(found):.3f}   "
          f"vectors scanned {scanned / len(Q):7,.0f} of {len(X):,}")

# Product quantization (PQ): 48 sub-vectors of 8 dimensions, each replaced by the id of 1 of 256 centroids.
m, sub = 48, X.shape[1] // 48
codebooks, codes = [], np.empty((len(X), m), dtype=np.uint8)
for j in range(m):
    book, codes[:, j] = kmeans(X[:, j * sub:(j + 1) * sub], 256, iters=10, seed=j)
    codebooks.append(book)
codebooks = np.stack(codebooks)                                  # m x 256 x sub
print(f"PQ codes: {codes.nbytes / 1e6:.1f} MB instead of {X.nbytes / 1e6:.1f} MB of float32 vectors")
pq_found, reranked = [], []
for q in Q:
    table = np.einsum("jks,js->jk", codebooks, q.reshape(m, sub))   # q's sub-vector . every centroid
    approx = table[np.arange(m), codes].sum(1)                      # one table lookup per code, then add
    top = np.argsort(-approx)[:100]
    pq_found.append(top)
    reranked.append(top[np.argsort(-(X[top] @ q))])                # exact scores for the 100 candidates
print(f"PQ, exhaustive scan        recall@10 {recall(pq_found):.3f}")
print(f"PQ, top 100 re-ranked      recall@10 {recall(reranked):.3f}")
```

Output from our run:

```text
IVF, 256 lists, nprobe=1   recall@10 0.644   vectors scanned     241 of 50,000
IVF, 256 lists, nprobe=4   recall@10 0.853   vectors scanned     943 of 50,000
IVF, 256 lists, nprobe=16  recall@10 0.963   vectors scanned   3,565 of 50,000
IVF, 256 lists, nprobe=64  recall@10 0.994   vectors scanned  13,815 of 50,000
PQ codes: 2.4 MB instead of 76.8 MB of float32 vectors
PQ, exhaustive scan        recall@10 0.755
PQ, top 100 re-ranked      recall@10 1.000
```

What the from-scratch versions show:

- **IVF's recall follows the share of the data it scans.** With one probe a query scanned 241 vectors
  (0.5% of the collection, plus the 256 centroids) and found 64.4% of its true top 10. Sixteen probes
  scanned 7% and found 96.3%; 64 probes scanned 28% and found 99.4%. Every extra point of recall costs
  more scanning than the last.
- **Queries land in crowded cells.** The lists hold 195 vectors on average, yet a query's nearest list
  held 241. K-means cells are uneven, and queries, like the data, fall more often into the dense regions,
  so the busiest lists are also the most searched. FAISS reports this as an imbalance factor
  (`index.invlists.imbalance_factor()`, 1.0 for perfectly even lists); watch it as data drifts.
- **The listing uses fewer lists than recommended.** FAISS's guideline for 50,000 vectors suggests at least
  about 900 lists ($4\sqrt{n}$); 256 keeps the NumPy k-means quick. Fewer, larger lists mean fewer centroid
  comparisons and more vectors scanned per probe, so recall per probe is higher than it would be with 900.
- **PQ keeps the neighborhood but scrambles the order.** Scoring all 50,000 codes found 75.5% of the true
  top 10, yet the true top 10 was almost always somewhere in PQ's top 100: re-ranking those 100 with exact
  vectors gave a recall of 1.000. The codes take 2.4 MB instead of 76.8 MB, 32 times less.

FAISS's IVF-PQ showed the same pattern in §5.9: recall stopped at about 73% without re-ranking and reached
97% with it. FAISS also encodes each vector's residual from its centroid rather than the vector itself,
which makes the same 48 bytes more accurate. The practical rule holds everywhere: quantized scores are good
for shortlisting and poor for final ordering, so plan where the exact vectors for re-ranking will live,
in RAM or on SSD.

### Disk-based indexes for billions of vectors

When even compressed vectors do not fit in RAM, the index moves to SSD:

- **DiskANN** (Subramanya et al., 2019) stores a Vamana graph and the full vectors on SSD and keeps PQ
  codes in RAM. A search walks the graph using the in-memory codes to choose which few nodes to read from
  disk, then re-ranks with the exact vectors it read. It is designed so that a query needs only a small
  number of SSD reads. DiskANN-style indexes appear in Milvus, in Microsoft's databases and in PostgreSQL
  through the pgvectorscale extension.
- **SPANN** (Chen et al., 2021) keeps IVF centroids in memory and the posting lists on disk, duplicating
  vectors near cell boundaries into several lists so that fewer lists need to be read. Chroma's
  distributed version uses a SPANN-style index.

### Choosing an index

| Index | Memory per vector (384-d) | Strengths | Weaknesses | Use when |
|-------|---------------------------|-----------|------------|----------|
| Flat (exact) | 1,536 bytes | Perfect recall; no build; trivial updates | Linear scan per query | Up to about a million vectors at modest query rates, or as a re-ranker |
| HNSW | 1,536 bytes plus links (about 256 at M = 32) | Best recall at low latency; incremental inserts | Memory; slow builds; tombstone deletes | The default in-memory index |
| IVF-Flat | 1,536 bytes plus 8 for the id | Fast build; little overhead | Needs training; lower recall per millisecond than HNSW | Memory-constrained, mostly static data |
| IVF-PQ | 48 bytes of codes plus 8 for the id, plus any re-ranking store | Codes 32× smaller than float32; billions in RAM | Needs re-ranking for good recall; training | Very large collections |
| Graph or IVF on SSD (DiskANN, SPANN) | small RAM footprint | Billions on one machine | SSD latency; complex | When RAM is the cost driver |

> [!IMPORTANT]
> **Interview focus:** "How would you index a billion embeddings?" Estimate memory first: a billion
> 768-dimensional float32 vectors is about 3 TB, too much for RAM on one machine. Options: compress with
> PQ or binary codes and re-rank from SSD, shrink dimensions (Matryoshka), use a disk-based index such as
> DiskANN or SPANN, and shard across machines. Explain IVF's nlist and nprobe, PQ's sub-vectors and lookup
> tables, why re-ranking is needed, and that recall must be measured against exact search on a sample.

---

## 5.12 The Vector Database Landscape

### What a database adds to an index

FAISS can search a billion vectors, but it is a library: an index object in your process's memory. A
**vector database** wraps indexes like it with everything an application needs around them:

- **Records, not just vectors.** Stable ids, metadata, the source text, and create, update and delete
  operations.
- **Durability.** A write-ahead log, snapshots and backups, so a crash loses nothing acknowledged.
- **Filtering and hybrid search.** Indexes on metadata, a planner that picks a filtering strategy
  (§5.8), and often a lexical index next to the vector index.
- **Freshness.** New writes must be searchable before the expensive index is rebuilt, which is why most
  engines split data into segments.
- **Scale and availability.** Sharding across machines, replication, and consistency guarantees.
- **Operations.** Authentication, multi-tenancy, monitoring, quotas, client SDKs.

```mermaid
flowchart TB
    subgraph W["Write path"]
        direction LR
        W1["Upsert: id,<br/>vector, metadata"] --> W2["Append to the<br/>write-ahead log"] --> W3["Small mutable<br/>segment, searched<br/>exactly"] --> W4["Background: build<br/>the index, merge,<br/>purge deletes"]
    end
    subgraph R["Read path"]
        direction LR
        R1["Query: vector,<br/>filter, k"] --> R2["Planner picks a<br/>filter strategy"] --> R3["Search every<br/>segment of<br/>every shard"] --> R4["Merge partial<br/>results; return<br/>the top k"]
    end
    W ~~~ R
```

*Figure 5.10 — The architecture most vector databases share. Writes become searchable immediately in a
small exact segment, and indexes are built in the background; reads fan out over segments and shards
and merge the results.*

The write path explains a property that surprises people: freshly written records are searchable, but
until the background optimizer indexes them they are searched by brute force, and after many deletes the
index holds tombstones until segments are merged. The read path explains why a query's latency depends on
the number of segments and shards it touches, and why distributed systems need to merge partial top-k
lists. With that picture, here are the six systems this chapter covers.

### PostgreSQL with pgvector

**Architecture.** pgvector is a PostgreSQL extension. It adds column types (`vector`, `halfvec` with
16-bit floats, `sparsevec` and `bit`), distance operators, and two index methods, HNSW and IVFFlat.
Vectors are ordinary columns in ordinary tables, so PostgreSQL's write-ahead log, replication, backups,
transactions, joins and row-level security all apply to them. HNSW indexes cover up to 2,000 dimensions
for `vector` and 4,000 for `halfvec`.

**Trade-offs.** The strength is having one system. Vectors live next to the relational data they
describe, updates are transactional (no pipeline to keep a separate store in sync), filters are SQL, and
every team already knows how to back PostgreSQL up. Every major cloud offers it managed. The limits are
those of a single PostgreSQL primary: index builds need memory (`maintenance_work_mem`) and time, the
HNSW index should fit in RAM, and filtered queries need iterative scans or careful indexing (§5.8).
PostgreSQL's built-in full-text ranking (`ts_rank`) has no corpus-wide IDF, so it is not BM25;
extensions such as ParadeDB's `pg_search` add BM25, and pgvectorscale adds a DiskANN-style index.

The listing below loads SciFact, builds the indexes, and runs a vector query, a filtered query and a
hybrid query that fuses vector and full-text rankings with RRF inside one SQL statement. It follows the
pattern of the hybrid-search example in the pgvector-python repository. *It was not executed for this
book*, because no PostgreSQL server was available; its SQL was checked with PostgreSQL's own parser
(through the `pglast` package) and its Python calls against the installed `psycopg` 3.3 and `pgvector`
0.5 packages.

```python
"""pgvector_demo.py — SciFact in PostgreSQL: an HNSW index, a filtered query and hybrid search in SQL."""
import os

import psycopg
from pgvector.psycopg import register_vector

from scifact import embed, load_scifact

doc_ids, docs, queries, qrels = load_scifact()
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
D = embed(BGE, docs)

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS abstracts (
    id        text PRIMARY KEY,
    body      text NOT NULL,
    words     integer NOT NULL,
    embedding vector(384) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED
);"""
INDEXES = """
CREATE INDEX IF NOT EXISTS abstracts_embedding ON abstracts
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS abstracts_tsv ON abstracts USING gin (tsv);
CREATE INDEX IF NOT EXISTS abstracts_words ON abstracts (words);"""
HYBRID = """
WITH semantic AS (
    SELECT id, RANK() OVER (ORDER BY embedding <=> %(vector)s) AS rank
    FROM abstracts
    ORDER BY embedding <=> %(vector)s
    LIMIT 100
), keyword AS (
    SELECT id, RANK() OVER (ORDER BY ts_rank_cd(tsv, query) DESC) AS rank
    FROM abstracts, plainto_tsquery('english', %(text)s) query
    WHERE tsv @@ query
    ORDER BY ts_rank_cd(tsv, query) DESC
    LIMIT 100
)
SELECT id, COALESCE(1.0 / (60 + semantic.rank), 0.0) + COALESCE(1.0 / (60 + keyword.rank), 0.0) AS score
FROM semantic FULL OUTER JOIN keyword USING (id)
ORDER BY score DESC
LIMIT 5"""

with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
    conn.execute(SCHEMA)
    register_vector(conn)                         # after CREATE EXTENSION: maps NumPy arrays to `vector`
    with conn.cursor().copy("COPY abstracts (id, body, words, embedding) "
                            "FROM STDIN WITH (FORMAT BINARY)") as copy:
        copy.set_types(["text", "text", "int4", "vector"])
        for doc_id, body, vector in zip(doc_ids, docs, D):
            copy.write_row([doc_id, body, len(body.split()), vector])
    conn.execute(INDEXES)                         # building after the bulk load is much faster

    claim = "Statins increase blood cholesterol."
    q = embed(BGE, [claim], "query", BGE_PROMPT)[0]
    conn.execute("SET hnsw.ef_search = 100")
    print(conn.execute("SELECT id, 1 - (embedding <=> %s) AS cosine FROM abstracts "
                       "ORDER BY embedding <=> %s LIMIT 5", (q, q)).fetchall())
    conn.execute("SET hnsw.iterative_scan = relaxed_order")    # keep scanning until enough rows pass
    print(conn.execute("SELECT id FROM abstracts WHERE words >= 250 "
                       "ORDER BY embedding <=> %s LIMIT 5", (q,)).fetchall())
    print(conn.execute(HYBRID, {"vector": q, "text": claim}).fetchall())
```

Two details in the SQL deserve attention. `plainto_tsquery` joins the query's words with AND, so long
queries match few documents; for search-box queries, `websearch_to_tsquery` supports OR and quoted
phrases. And the hybrid query fetches 100 candidates from each side before fusing, exactly like §5.5.

### FAISS

**Architecture.** FAISS is a C++ library with Python bindings, not a server. It provides exact, graph,
inverted-file and quantized indexes that compose (an index factory string such as `"IVF1024,PQ48"`
builds IVF-PQ), with CPU and GPU implementations. An index lives in your process and is saved and loaded
as a file. Filtering is limited to passing an `IDSelector` (§5.8), and deletion support depends on the
index type (HNSW indexes cannot remove vectors).

**Trade-offs.** FAISS gives the most control and the most speed per machine, including GPU search, and
it is the reference implementation that the benchmarks in §5.9–5.11 used. Everything a database does
(persistence, metadata, concurrent writes, replication, an API) is yours to build. It fits offline batch
jobs, research, and embedding inside a service you control, and it is a poor fit for a multi-writer
production store.

### Qdrant

**Architecture.** Qdrant is an open-source (Apache 2.0) vector database written in Rust. A *collection*
is split into shards and each shard into *segments*, each with its own vector storage, HNSW index and
payload indexes, maintained by a background optimizer as in Figure 5.10. Points can carry several named
dense vectors, sparse vectors and multi-vectors (for late interaction, §5.6). Its query API composes
stages: several `prefetch` searches whose results are fused (RRF or distribution-based) or re-scored by a
later stage. It supports scalar, binary and product quantization with rescoring, filterable HNSW with
payload-aware links (§5.8), and a distributed mode with sharding and replication. The Python client also
has a *local mode* that runs in-process, which the listing below uses.

The listing loads SciFact with two vectors per point: the BGE embedding and a BM25 sparse vector. BM25
splits naturally into a document part, the saturated and length-normalized term frequency, and a query
part, the IDF. The listing stores the document part as sparse vector values and declares the collection
with `Modifier.IDF`, so Qdrant computes the IDF itself at query time. A hybrid query then runs both
searches and fuses them with RRF inside the engine.

```python
"""qdrant_demo.py — Qdrant in local mode: dense and BM25 sparse vectors, a payload filter, RRF fusion."""
import numpy as np
from qdrant_client import QdrantClient, models

from bm25 import BM25, analyze
from scifact import embed, evaluate, load_scifact, normalize

doc_ids, docs, queries, qrels = load_scifact()
qids, qtexts = list(queries), list(queries.values())
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
D, Q = embed(BGE, docs), embed(BGE, qtexts, "query", BGE_PROMPT)

index = BM25(docs)                         # BM25 as a sparse dot product: tf part per document, IDF per term
vocab = {term: i for i, term in enumerate(index.postings)}
doc_terms = [{} for _ in docs]
for term, (ids, tf) in index.postings.items():
    weights = tf * (index.k1 + 1) / (tf + index.k1 * index.length_norm[ids])
    for i, w in zip(ids.tolist(), weights.tolist()):
        doc_terms[i][vocab[term]] = w


def sparse(text):
    terms = sorted({vocab[t] for t in analyze(text) if t in vocab})
    return models.SparseVector(indices=terms, values=[1.0] * len(terms))


client = QdrantClient(":memory:")          # in-process; or QdrantClient(url="http://localhost:6333")
client.create_collection(
    "scifact",
    vectors_config={"dense": models.VectorParams(size=D.shape[1], distance=models.Distance.COSINE,
                                                 hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100))},
    sparse_vectors_config={"bm25": models.SparseVectorParams(
        modifier=models.Modifier.IDF)})                         # the engine adds the IDF part
client.upload_points("scifact", batch_size=256, points=(
    models.PointStruct(id=i, payload={"doc_id": doc_ids[i], "words": len(docs[i].split())},
                       vector={"dense": D[i].tolist(),
                               "bm25": models.SparseVector(indices=list(terms),
                                                           values=list(terms.values()))})
    for i, terms in enumerate(doc_terms)))
client.create_payload_index("scifact", "words", models.PayloadSchemaType.INTEGER)   # used by a real server


def dense_query(i, **extra):
    return client.query_points("scifact", query=Q[i].tolist(), using="dense", limit=100, **extra).points


def bm25_query(i):
    return client.query_points("scifact", query=sparse(qtexts[i]), using="bm25", limit=100).points


def hybrid_query(i):
    """Both searches run inside the engine; RRF counts positions from 0, so k=61 is the usual k=60."""
    return client.query_points("scifact", limit=100, query=models.RrfQuery(rrf=models.Rrf(k=61)), prefetch=[
        models.Prefetch(query=Q[i].tolist(), using="dense", limit=100),
        models.Prefetch(query=sparse(qtexts[i]), using="bm25", limit=100)]).points


i = qids.index("1100")
long_only = models.Filter(must=[models.FieldCondition(key="words", range=models.Range(gte=250))])
for label, points in (("dense", dense_query(i)),
                      ("dense, words >= 250", dense_query(i, query_filter=long_only)),
                      ("BM25", bm25_query(i)), ("hybrid (RRF)", hybrid_query(i))):
    print(f"{label:<20}" + "  ".join(f"{p.payload['doc_id']} ({p.score:.3f}, {p.payload['words']} words)"
                                     for p in points[:3]))


def as_scores(runs):
    """Turn ranked result lists into a score matrix that evaluate() can rank."""
    scores = np.full((len(runs), len(docs)), -np.inf)
    for row, points in enumerate(runs):
        scores[row, [p.id for p in points]] = -np.arange(len(points))
    return scores


by_hand = {"dense": normalize(Q) @ normalize(D).T, "BM25": np.stack([index.scores(q) for q in qtexts])}
print("\nnDCG@10 over the 300 test queries")
for label, run in (("dense", dense_query), ("BM25", bm25_query), ("hybrid (RRF)", hybrid_query)):
    engine = evaluate(as_scores([run(i) for i in range(len(qids))]), doc_ids, qids, qrels)[0].mean()
    check = (f"   numpy on the same vectors: {evaluate(by_hand[label], doc_ids, qids, qrels)[0].mean():.3f}"
             if label in by_hand else "")
    print(f"  Qdrant, {label:<14}{engine:.3f}{check}")
```

Output from our run:

```text
dense               21557614 (0.797, 154 words)  22420524 (0.781, 351 words)  7454794 (0.769, 181 words)
dense, words >= 250 22420524 (0.781, 351 words)  5698494 (0.760, 271 words)  4687948 (0.760, 438 words)
BM25                21557614 (17.326, 154 words)  7662206 (16.448, 113 words)  30981192 (15.822, 247 words)
hybrid (RRF)        21557614 (0.033, 154 words)  22420524 (0.032, 351 words)  30981192 (0.031, 247 words)

nDCG@10 over the 300 test queries
  Qdrant, dense         0.713   numpy on the same vectors: 0.713
  Qdrant, BM25          0.687   numpy on the same vectors: 0.687
  Qdrant, hybrid (RRF)  0.727
```

What the output shows:

- **The engine reproduces the hand-written versions.** Dense search and BM25 match the NumPy results of
  §5.3 and §5.4 to three decimals. Local mode scores every point exactly, and the IDF modifier computes the
  same IDF as our `bm25.py`. Checking an engine against a reference implementation on the same vectors
  like this is worth doing whenever you adopt or upgrade one.
- **The fused ranking differs slightly, because of ties.** Qdrant's RRF scored 0.727 against 0.729 in
  §5.5. RRF gives equal scores to, for example, a document ranked fifth only by BM25 and one ranked fifth
  only by BGE; 54 of the 300 claims have such a tie in their top 10. In a diagnostic run (not shown),
  breaking the ties in random orders moved nDCG@10 between 0.724 and 0.732, so the two results agree.
- **Check the fusion constant.** Qdrant counts positions from 0, so `k=61` in the listing reproduces
  the usual k = 60 with ranks counted from 1. Left unset, the client's local mode uses k = 2, which gives
  far more weight to the first few ranks. Defaults like this one decide results, so read them.
- **One claim, three views.** For "Statins increase blood cholesterol.", BM25 ranked the gold abstract
  (7662206, an overview of a century of cholesterol research) second, while dense search and the fused
  ranking left it out of their top three. All three put first an abstract on the pleiotropic effects of
  statins: a document about the claim's topic, not evidence for or against it.
- **The filter is part of the query.** `words >= 250` removed the shorter abstracts and promoted two longer
  ones. In local mode, payload indexes have no effect (the client warns about it), so the filter is
  checked point by point; on a server, the index created in the listing makes it fast.

**Trade-offs.** Qdrant's strengths are filtering, hybrid and multi-stage queries in one request, a choice
of quantization, efficient resource use, and a local mode for tests. Like any dedicated store, it is a
second system to run, secure and keep in sync with your source of truth; the managed cloud service
removes the first of those burdens but not the others.

### Pinecone

**Architecture.** Pinecone is a fully managed service; there is nothing to install or operate. Its
serverless indexes separate storage from compute: data is kept in object storage and served by compute
that scales with load, and you pay for storage, reads and writes. Records are grouped into *namespaces*
(one per tenant is the recommended multi-tenancy pattern), filtered with MongoDB-style metadata
expressions, and can be dense or sparse. Pinecone also offers hosted embedding and reranking models, so
records can be upserted and searched as text. Writes are eventually consistent: a record becomes
searchable shortly after the upsert returns, not necessarily immediately.

The listing creates a serverless index, upserts the SciFact vectors with metadata into a namespace and
runs a filtered query. *It was not executed for this book*, because it requires an account; every call
was checked against the installed SDK, version 10.3.

```python
"""pinecone_demo.py — SciFact on Pinecone serverless: create, upsert with metadata, filtered query."""
import os

from pinecone import Pinecone, ServerlessSpec

from scifact import embed, load_scifact

doc_ids, docs, queries, qrels = load_scifact()
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
D = embed(BGE, docs)

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
if not pc.has_index("scifact"):
    pc.create_index(name="scifact", dimension=384, metric="cosine",     # waits until the index is ready
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"))
index = pc.Index("scifact")
index.upsert(vectors=[{"id": doc_id, "values": vector.tolist(), "metadata": {"words": len(body.split())}}
                      for doc_id, vector, body in zip(doc_ids, D, docs)],
             namespace="scifact", batch_size=200)                       # one namespace per tenant

q = embed(BGE, ["Statins increase blood cholesterol."], "query", BGE_PROMPT)[0]
result = index.query(vector=q.tolist(), top_k=5, namespace="scifact", include_metadata=True,
                     filter={"words": {"$gte": 250}})                    # MongoDB-style filter operators
for match in result.matches:
    print(f"{match.id}  {match.score:.3f}  {match.metadata['words']} words")
```

**Trade-offs.** Pinecone removes operations entirely and scales without capacity planning, which makes it
attractive for small teams and spiky workloads. In exchange your data lives in a vendor's cloud (a
bring-your-own-cloud option exists), you control fewer index parameters, costs grow with usage in ways you
should model at your expected volume, and leaving means re-exporting and re-indexing everything.

### Weaviate

**Architecture.** Weaviate is an open-source (BSD-3) vector database written in Go. Collections have a
schema of typed properties. Each collection has one or more vector indexes (HNSW, flat, or *dynamic*,
which starts flat and switches to HNSW as it grows) and an inverted index that supports BM25F, so hybrid
search is built in. *Vectorizer modules* can call an embedding model at import and query time (OpenAI,
Cohere, a local transformer and many more), or you supply your own vectors, as the listing does. It has
native multi-tenancy (one shard per tenant, and inactive tenants can be offloaded), several quantization
methods, replication and sharding, and modules for reranking and generation.

The listing creates a collection with our own vectors, batch-imports SciFact, and runs a filtered vector
query and a built-in hybrid query. *It was not executed for this book*, because it requires a Weaviate
server; the configuration and query objects were constructed with the installed client, version 4.25.

```python
"""weaviate_demo.py — SciFact in Weaviate: our own vectors, a filtered vector query and hybrid search."""
import weaviate
from weaviate.classes.config import Configure, DataType, Property, VectorDistances
from weaviate.classes.query import Filter, HybridFusion, MetadataQuery

from scifact import embed, load_scifact

doc_ids, docs, queries, qrels = load_scifact()
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
D = embed(BGE, docs)
claim = "Statins increase blood cholesterol."
q = embed(BGE, [claim], "query", BGE_PROMPT)[0].tolist()

with weaviate.connect_to_local() as client:                 # HTTP on localhost:8080, gRPC on :50051
    if client.collections.exists("Abstract"):
        client.collections.delete("Abstract")
    abstracts = client.collections.create(
        "Abstract",
        properties=[Property(name="doc_id", data_type=DataType.TEXT),
                    Property(name="body", data_type=DataType.TEXT),
                    Property(name="words", data_type=DataType.INT)],
        vector_config=Configure.Vectors.self_provided(       # we supply vectors: no vectorizer module
            vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE,
                                                           ef_construction=128, max_connections=16)))
    with abstracts.batch.fixed_size(batch_size=200) as batch:
        for doc_id, body, vector in zip(doc_ids, docs, D):
            batch.add_object(properties={"doc_id": doc_id, "body": body, "words": len(body.split())},
                             vector=vector.tolist())
    print("failed objects:", len(abstracts.batch.failed_objects))

    near = abstracts.query.near_vector(near_vector=q, limit=5, return_metadata=MetadataQuery(distance=True),
                                       filters=Filter.by_property("words").greater_or_equal(250))
    for obj in near.objects:
        print(obj.properties["doc_id"], f"cosine {1 - obj.metadata.distance:.3f}")
    hybrid = abstracts.query.hybrid(query=claim, vector=q, limit=5,
                                    alpha=0.5,                 # 0 = BM25 only, 1 = vector search only
                                    fusion_type=HybridFusion.RELATIVE_SCORE,
                                    return_metadata=MetadataQuery(score=True))
    for obj in hybrid.objects:
        print(obj.properties["doc_id"], f"hybrid score {obj.metadata.score:.3f}")
```

In the hybrid query, `alpha` weights the two sides (0 is pure BM25, 1 is pure vector search), and
`RELATIVE_SCORE` fusion min-max normalizes each side's scores before the weighted sum, as in §5.5.

**Trade-offs.** Weaviate is the most "batteries included" of the six: vectorization, hybrid search,
multi-tenancy and generation in one system. That convenience couples your embedding pipeline to the
database's modules and configuration, which you must version and upgrade together, and like Qdrant it is
a separate system to operate unless you use the managed cloud.

### Chroma

**Architecture.** Chroma is an open-source (Apache 2.0) vector store built for developer experience. It
runs embedded in your Python process (`PersistentClient` stores data on local disk), as a client–server
pair, or as Chroma Cloud, a distributed serverless service. Collections hold ids, documents, metadata and
embeddings; if you do not supply embeddings, a default embedding function computes them. Locally it uses an
HNSW index configured per collection, and it filters on metadata (`where`) and on document text
(`where_document`). A newer `search` API adds hybrid search over dense and sparse vectors with RRF; in
version 1.5 its documentation marks it experimental and available only on distributed and hosted Chroma.

The listing stores SciFact with our own vectors and runs both statin claims from SciFact, a claim and its
contradiction, with no filter, a metadata filter and a text filter.

```python
"""chroma_demo.py — Chroma as an embedded store: bring your own vectors, filter on metadata and text."""
import chromadb

from scifact import embed, load_scifact

doc_ids, docs, queries, qrels = load_scifact()
BGE, BGE_PROMPT = "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "
D = embed(BGE, docs)

client = chromadb.PersistentClient(path="chroma_db")       # on local disk; HttpClient(...) for a server
collection = client.get_or_create_collection(
    "scifact", embedding_function=None,                    # we supply vectors: Chroma never embeds text
    configuration={"hnsw": {"space": "cosine", "ef_construction": 100, "max_neighbors": 16,
                            "ef_search": 100}})
step = client.get_max_batch_size()
for start in range(0, len(docs), step):                    # upsert is idempotent: re-runs add no duplicates
    end = start + step
    collection.upsert(ids=doc_ids[start:end], embeddings=D[start:end], documents=docs[start:end],
                      metadatas=[{"words": len(d.split())} for d in docs[start:end]])
print(f"{collection.count():,} abstracts, batches of up to {step:,}")

for claim in ("Statins decrease blood cholesterol.", "Statins increase blood cholesterol."):
    q = embed(BGE, [claim], "query", BGE_PROMPT)
    print(f"\n{claim}")
    for label, filters in (("no filter", {}), ("words >= 250", {"where": {"words": {"$gte": 250}}}),
                           ("text contains 'LDL'", {"where_document": {"$contains": "LDL"}})):
        hits = collection.query(query_embeddings=q, n_results=3, include=["distances", "metadatas"],
                                **filters)
        print(f"  {label:<20}" + "  ".join(f"{i} ({1 - d:.3f}, {m['words']} words)" for i, d, m in
                                         zip(hits["ids"][0], hits["distances"][0], hits["metadatas"][0])))
```

Output from our run:

```text
5,183 abstracts, batches of up to 5,461

Statins decrease blood cholesterol.
  no filter           22420524 (0.803, 351 words)  43629704 (0.800, 336 words)  30981192 (0.787, 247 words)
  words >= 250        22420524 (0.803, 351 words)  43629704 (0.800, 336 words)  5698494 (0.784, 271 words)
  text contains 'LDL' 30981192 (0.787, 247 words)  7662206 (0.772, 113 words)  6540064 (0.722, 369 words)

Statins increase blood cholesterol.
  no filter           21557614 (0.797, 154 words)  22420524 (0.781, 351 words)  7454794 (0.769, 181 words)
  words >= 250        22420524 (0.781, 351 words)  5698494 (0.760, 271 words)  4687948 (0.760, 438 words)
  text contains 'LDL' 30981192 (0.761, 247 words)  7662206 (0.729, 113 words)  9171913 (0.729, 213 words)
```

What the output shows:

- **Same vectors, same answers.** For "Statins increase blood cholesterol.", Chroma returned exactly what
  Qdrant's dense search returned, with the same similarities (0.797, 0.781, 0.769). Given identical
  embeddings and metric, the store changes how you operate retrieval, not what it finds. Chroma reports
  cosine *distance*, 1 minus the similarity, which the listing converts back.
- **Opposite claims, similar results.** Both claims retrieve statin and cholesterol abstracts with
  similarities around 0.8, and nothing in the scores separates the claim that the evidence supports from
  the one it refutes. SciFact judges both against the same abstract, 7662206, which neither unfiltered
  search placed in its top three.
- **A text filter is a blunt instrument.** Requiring the substring "LDL" moved that abstract to second
  place for both claims, because it mentions LDL and several higher-ranked abstracts do not. But a filter
  excludes rather than ranks: an abstract that writes "low-density lipoprotein" in full and never
  abbreviates it would vanish. BM25 inside a hybrid search (§5.5) uses the same lexical evidence as a
  ranking signal, which is usually what you want.
- **Writes come in batches.** Chroma limits how many records one call may write (5,461 on our
  installation, reported by `get_max_batch_size()`), so the loop upserts in batches of that size, and
  `upsert` makes re-running the loader safe.

**Trade-offs.** Chroma is the fastest way to start: `pip install`, no server, a small API, and it
handles embedding for you if you want. That makes it ideal for prototypes, notebooks, tests and small
applications. A single-node Chroma deployment has no replication or sharding; for scale, Chroma's
distributed architecture is offered as Chroma Cloud, and the alternative is migrating to another store.

### Others you will meet

- **Milvus** (and its managed service, Zilliz Cloud): a distributed vector database with many index
  types, including GPU and DiskANN indexes, built for very large collections.
- **Elasticsearch and OpenSearch**: search engines with mature BM25, analyzers and aggregations, plus
  dense and sparse vector fields, attractive when lexical search is already central.
- **Vespa**: a search and ranking engine with multi-vector support and complex multi-phase ranking.
- **Redis, MongoDB Atlas and other general-purpose databases** with vector search added, attractive for
  the same reason as pgvector: one less system.
- **LanceDB**: an embedded store built on the columnar Lance file format, with data on local disk or
  object storage.

| System | Type | Hybrid search | Filtering | Scaling model | Best fit |
|--------|------|---------------|-----------|---------------|----------|
| pgvector | PostgreSQL extension | SQL fusion with full-text search (BM25 via extensions) | SQL `WHERE`, iterative scans | One primary plus read replicas; partitioning | Data already in PostgreSQL; transactional consistency |
| FAISS | Library | Build it yourself | `IDSelector` | Your process; GPU | Offline jobs, research, custom services |
| Qdrant | Dedicated database (Rust) | Sparse + dense, fused in-engine | Payload indexes, filterable HNSW | Shards and replicas | Filter-heavy and hybrid workloads, self-hosted or cloud |
| Pinecone | Managed service | Dense and sparse indexes | Metadata expressions, namespaces | Serverless, managed | No-ops teams, variable load |
| Weaviate | Dedicated database (Go) | BM25F + vector, built in | Inverted indexes, ACORN | Shards, replicas, tenants | Built-in vectorization, multi-tenant SaaS |
| Chroma | Embedded store / cloud | Dense + sparse with RRF on distributed and hosted Chroma | `where`, `where_document` | Single node locally; Chroma Cloud | Prototypes, tests, small apps |

> [!IMPORTANT]
> **Interview focus:** "Compare pgvector, a dedicated vector database and a managed service." pgvector
> keeps vectors transactional with your relational data and reuses PostgreSQL operations, but scales like
> one PostgreSQL primary and needs care with filtered ANN and BM25. A dedicated database (Qdrant,
> Weaviate, Milvus) brings stronger filtering, hybrid search, quantization and sharding, at the cost of a
> second system to operate and keep in sync. A managed service (Pinecone, or the dedicated databases'
> clouds) removes operations in exchange for vendor dependence, less control and usage-based cost. FAISS is
> a library for building your own; Chroma is the fastest start. Choose by data volume, update rate, filter
> complexity, hybrid needs, team skills and where the data must live.

---

## 5.13 Choosing and Sizing a Vector Store

### Start from the workload

The right store follows from a handful of questions, which are worth answering in writing before any
benchmark:

1. **Volume.** How many vectors now and in two years, how many dimensions, at what precision?
2. **Traffic.** Peak queries per second, and the latency target at the 99th percentile.
3. **Change.** Append-only, or frequent updates and deletes? How fresh must results be: seconds, minutes
   or a nightly batch?
4. **Filters.** Which metadata filters, how selective, how many tenants, and do permissions apply per
   document?
5. **Lexical needs.** Do users search for identifiers, codes or exact phrases (§5.4)?
6. **Constraints.** Where must the data live, what does the team already operate, and is a managed
   service acceptable?

### Sizing arithmetic

Memory is usually the first constraint, and it is easy to estimate. For 10 million chunks embedded with a
768-dimensional model:

| Item | Formula | 10M × 768 dims |
|------|---------|----------------|
| float32 vectors | n × d × 4 bytes | 30.7 GB |
| HNSW links, M = 16 | about n × 2M × 4 bytes on layer 0 | 1.3 GB |
| 8-bit vectors instead (§5.3) | n × d × 1 byte | 7.7 GB |
| 1-bit vectors instead (§5.3) | n × d / 8 bytes | 1.0 GB |
| Metadata and text | depends on payload; often comparable to the vectors | measure it |
| Replicas | everything above × number of replicas | × 2 or 3 |

Throughput is the second constraint, and it must be measured, not estimated: load a sample, tune the
index to your recall target, and measure queries per second on one node. Replicas add throughput; shards
add capacity. Then add the embedding cost: the corpus's total token count times the per-token price (for
an API) or divided by the measured throughput (for your own GPUs), paid once at the start and again at
every model change (§5.3).

### A decision guide

```mermaid
flowchart TB
    A("Data already in PostgreSQL,<br/>and the index fits in<br/>one server's RAM?") -->|yes| B["pgvector"]
    A -->|no| C("No operations<br/>at all?")
    C -->|yes| D["A managed service:<br/>Pinecone, or Qdrant,<br/>Weaviate or Zilliz Cloud"]
    C -->|no| E("Heavy filtering,<br/>hybrid search or<br/>many tenants?")
    E -->|yes| F["Qdrant or Weaviate,<br/>self-hosted"]
    E -->|no| G("Prototype, tests<br/>or one process?")
    G -->|yes| H["Chroma, or FAISS<br/>inside the service"]
    G -->|no| I["Benchmark two<br/>candidates on<br/>your own data"]
```

*Figure 5.11 — A first-pass decision guide: rounded boxes are questions, square boxes recommendations.
It narrows the field; a benchmark on your own data and queries makes the decision.*

Read the guide as a set of defaults, not rules:

- **pgvector first, if PostgreSQL is already there.** One system, transactional consistency and SQL
  filters cover a large share of applications. Move on when the index outgrows one server's memory, when
  filtered or hybrid queries become a struggle, or when vector load starts to hurt the transactional
  workload.
- **Managed when operations are the bottleneck.** A small team shipping a product rarely gains from
  running a database cluster. Model the cost at your expected volume and query rate.
- **A dedicated engine when retrieval is the product.** Filter-heavy, hybrid and multi-tenant workloads
  benefit from engines designed for them.
- **Embedded for prototypes and tests.** Chroma, Qdrant's local mode and FAISS make retrieval testable in
  CI without a server.

### The production picture

```mermaid
flowchart TB
    subgraph I["Ingestion: asynchronous"]
        direction LR
        I1["Source systems:<br/>documents, tickets,<br/>wikis"] --> I2["Parse, clean, chunk;<br/>attach metadata<br/>and access labels"] --> I3["Embedding service:<br/>batched, cached by<br/>content hash"] --> I4["Upsert into the<br/>vector and lexical<br/>indexes"]
    end
    subgraph Q["Query: synchronous"]
        direction LR
        Q1["API: authenticate;<br/>build the filter from<br/>the session"] --> Q2["Embed the query;<br/>hybrid retrieval"] --> Q3["Rerank; keep<br/>the top few"] --> Q4["Chunks with ids<br/>and sources to<br/>the LLM"]
    end
    I --> Q
```

*Figure 5.12 — The retrieval layer of a production system. Ingestion runs continuously in the
background; the query path runs on every request and must meet the latency budget.*

- **Source systems to upsert.** Ingestion is a pipeline with retries and idempotent writes keyed by chunk
  id and content hash, so a re-run never duplicates data. Deletions and permission changes in the source
  must flow through it too.
- **Embedding service.** One service owns the model, its version and its prompts, for both ingestion and
  queries. A query embedded with a different model version from the corpus is a silent failure (§5.3).
- **The query path** applies the session's filter (§5.8), runs both retrievers (§5.5), reranks (§5.6),
  and returns chunks with their ids and sources, which Chapter 6 turns into grounded, cited answers.

### Operating it

- **Monitor recall, not just latency.** Keep a set of queries whose exact top-k you compute offline and
  compare the index's answers with it on a schedule. Recall drops silently after heavy churn, a parameter
  change or a bad rebuild.
- **Watch freshness.** Track ingestion lag, the time from a source change to its being searchable.
- **Track the index's health:** segment counts, unindexed points, tombstones and memory headroom.
- **Practice restores and re-indexing.** Back up, test the restore, and keep the alias-swap re-index
  procedure (§5.3) written down and rehearsed.
- **Test isolation.** Run the cross-tenant leakage test (§5.8) in CI and after every permission-model
  change.

> [!IMPORTANT]
> **Interview focus:** "Design the retrieval layer for 50 million chunks, 200 queries per second, with
> per-tenant isolation." Size memory first (50M × 768 × 4 bytes ≈ 154 GB of float32 vectors, so plan
> quantization, sharding or a disk-based index), then throughput (measured per node, replicas for QPS).
> Describe ingestion (chunking, metadata and ACL labels, a cached embedding service, idempotent upserts,
> deletes), the query path (session-derived filters, hybrid retrieval, reranking) and the choice of store
> with its trade-offs. Close with operations: recall canaries, freshness, alias-based re-indexing and
> isolation tests.

---

## 5.14 Hands-On Labs

All labs run on a laptop CPU with this chapter's scripts. Install `sentence-transformers`, `datasets`,
`faiss-cpu`, `nltk`, `qdrant-client`, `chromadb`, `pyarrow`, `fastapi`, `httpx` and `pytest` in the course
environment. No lab needs a server or an account. If you want to repeat Lab 5.5 on pgvector or Pinecone,
check current pricing and set a spending limit first.

### Lab 5.1 — A retrieval benchmark for your own documents (90–120 minutes)

**Goal:** build the evaluation set that every later retrieval decision is judged against. Then use it to
choose between BM25, dense retrieval, hybrid search and reranking.

1. Pick 50–200 documents you know well: your team's runbooks, a project's documentation, or a public
   documentation set such as the Python standard library's. Chunk them with `recursive_split` at 250
   tokens (§5.7), and keep each chunk's document id, title and position.
2. Write 50 queries the way users would ask them. Include at least 10 that contain identifiers, error
   codes or names, and 10 paraphrases that share few words with their answer. For each query, record the
   chunks that answer it. Do this *before* running any retriever, so that the judgments are not biased
   toward one system.
3. Adapt `evaluate` from `scifact.py` to your corpus. Run BM25, bge-small, RRF of the two, and the RRF
   top 20 reranked by the cross-encoder (§5.4–5.6). Report nDCG@10 and Recall@20 with paired bootstrap
   intervals against BM25.
4. Break the results down by query type. Which system wins on identifier queries, and which on
   paraphrases?
5. *Optional:* ask an LLM to write one query for each of 200 random chunks, with that chunk as the
   judged answer. Compare how the systems rank on the synthetic and the hand-written sets. Generated
   queries often reuse their chunk's wording, which can favour lexical retrieval; check whether yours do.

**Deliverable:** the evaluation set as a versioned file, a results table with intervals, and a
one-paragraph recommendation. Chapters 6 and 12 build on this set.

### Lab 5.2 — The embeddings behind dynamic few-shot (45–60 minutes)

**Goal:** revisit the retrieval step of Lab 4.1 with this chapter's tools. Measure what the similarity
captures and whether an index helps, then use filtering to cover every label.

Lab 4.1's `knn_shots.py` encoded the TREC training questions with all-MiniLM-L6-v2, normalized the
vectors, and took the six with the highest dot product, which on unit vectors is cosine similarity (§5.2).
The listing performs the same step with FAISS. It runs exact search, an HNSW index at three `efSearch`
values, and one filtered search per label for the "nearest example of each label" variant from Lab 4.1,
step 4.

```python
"""knn_index.py — Lab 5.2: the retrieval step behind Lab 4.1's dynamic few-shot, measured and indexed."""
import time

import faiss
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

data = load_dataset("SetFit/TREC-QC")
pool, test = data["train"], data["test"]
labels, test_labels = np.array(pool["label_coarse_original"]), np.array(test["label_coarse_original"])
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
X = encoder.encode(pool["text"], normalize_embeddings=True, batch_size=64)    # unit vectors: dot = cosine
Q = encoder.encode(test["text"], normalize_embeddings=True, batch_size=64)
print(f"{len(X):,} examples x {X.shape[1]} dimensions = {X.nbytes / 1e6:.1f} MB; {len(Q)} test questions")

faiss.omp_set_num_threads(1)
exact = faiss.IndexFlatIP(X.shape[1])
exact.add(X)
hnsw = faiss.IndexHNSWFlat(X.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 100
hnsw.add(X)


def timed_search(index, k=6):
    start = time.perf_counter()
    found = np.vstack([index.search(q[None], k)[1] for q in Q])          # one query at a time (serving)
    return found, (time.perf_counter() - start) / len(Q) * 1e3


truth, ms = timed_search(exact)
print(f"exact search         {ms:.3f} ms/query")
for ef in (8, 16, 64):
    hnsw.hnsw.efSearch = ef
    found, ms = timed_search(hnsw)
    recall = np.mean([len(set(t) & set(f)) / 6 for t, f in zip(truth, found)])
    print(f"HNSW, efSearch={ef:<3}  {ms:.3f} ms/query  recall@6 {recall:.3f}")
print(f"nearest 6 examples with the question's own label: "
      f"{np.mean(labels[truth] == test_labels[:, None]):.0%}")

print(f"\nNearest example of each label for {test[0]['text']!r}")              # Lab 4.1, step 4
for label in np.unique(labels):
    params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.flatnonzero(labels == label)))
    scores, ids = exact.search(Q[:1], 1, params=params)
    print(f"  {label:<5} {scores[0, 0]:.3f}  {pool[int(ids[0, 0])]['text']}")
```

Output from our run:

```text
5,452 examples x 384 dimensions = 8.4 MB; 500 test questions
exact search         0.521 ms/query
HNSW, efSearch=8    0.053 ms/query  recall@6 0.906
HNSW, efSearch=16   0.061 ms/query  recall@6 0.965
HNSW, efSearch=64   0.180 ms/query  recall@6 0.997
nearest 6 examples with the question's own label: 60%

Nearest example of each label for 'How far is it from Denver to Aspen ?'
  ABBR  0.190  What does A&W of root beer fame stand for ?
  DESC  0.431  Why is the mile 528 feet ?
  ENTY  0.332  What race is 1 , 137 miles long ?
  HUM   0.433  Who lives at 39 Stone Canyon Way ?
  LOC   0.507  What Colorado city owns its own glacier ?
  NUM   0.722  How high is the city of Denver ?
```

1. **Run the listing.** At 5,452 examples the matrix takes 8.4 MB, and exact search costs about half a
   millisecond per question, which is negligible next to the language-model call that follows. HNSW is
   faster, but it gives up recall (0.965 at `efSearch` 16) to save time that does not matter here. Exact
   search is the right choice until the pool reaches hundreds of thousands of examples (§5.9).
2. **Read the label statistic.** 60% of the six nearest examples share the question's label. That is why
   dynamic few-shot works, and also how it misleads: when a question's neighbours carry the wrong label,
   the model sees mostly wrong examples. Compare the per-label variant with "six nearest overall" in
   Lab 4.1's harness, using its paired test.
3. **Change the encoder.** Swap MiniLM for bge-small. Use no query instruction, because both sides are
   questions and BGE's instruction is meant for short queries against passages. Does a stronger
   retrieval model give better few-shot examples?
4. **Add diversity.** Implement maximal marginal relevance (MMR, Carbonell and Goldstein, 1998). From the
   top 30, pick each next example to maximize $\lambda \cdot \text{sim}(q, x) - (1 - \lambda) \cdot
   \max_{s \in S} \text{sim}(x, s)$, where $S$ is the set already chosen. Try $\lambda$ = 0.5 and 0.7.

**Deliverable:** a table comparing "six nearest", "nearest per label" and MMR on accuracy (with paired
tests) and seconds per question, and a recommendation.

### Lab 5.3 — Chunking your own documents (60–90 minutes)

**Goal:** find the chunking strategy that works on your real documents. The stitched reports of §5.7 are
a controlled test; real documents have structure that the experiment did not.

1. Using Lab 5.1's corpus and queries, index the documents with three strategies from `chunkers.py`:
   token windows of 250 with no overlap, recursive splitting at 250 tokens, and semantic breakpoints.
2. Add a *contextual header* variant. Prepend each chunk's document title and heading path ("Deploy
   guide > Rollback > Database") before embedding, but return the chunk without it. This is a cheap,
   deterministic relative of contextual retrieval (§5.7).
3. Measure Recall@5 and nDCG@10 at the document level and at the chunk level. The winner can differ
   between the two, and Chapter 6 needs the chunk that contains the answer.
4. Inspect ten failures per strategy and classify them: the answer split across chunks, a chunk too
   broad, a table or list broken apart, or a vocabulary mismatch.

**Deliverable:** a results table, and a written chunking policy for your corpus: size, overlap, headers,
and the handling of tables and code.

### Lab 5.4 — Tune an ANN index to a recall target (60–90 minutes)

**Goal:** choose index parameters the way production teams do. Fix a recall target, then minimize
latency and memory.

1. Reuse the wikitext vectors from `ann_data.py` (§5.9). The target is a recall@10 of at least 0.95
   against exact search.
2. For HNSW, find the smallest `efSearch` that meets the target at M = 16 and at M = 32. For IVF-Flat,
   find the smallest `nprobe` with 256, 1,024 and 4,096 lists. Record median and 99th-percentile
   latency, memory and build time for each.
3. Build `faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, 32, faiss.METRIC_INNER_PRODUCT)`; it must
   be trained on the vectors before you add them. How much memory does 8-bit storage save, and which
   `efSearch` reaches the target now?
4. **Churn.** Remove 10% of the vectors from the IVF index with `remove_ids`, add 10% new ones, and
   measure recall again. FAISS's HNSW cannot remove vectors (§5.10). Write down how you would handle
   deletions for it: a deleted-id filter at query time, then periodic rebuilds.
5. Run the queries in batches of 100 on four threads. How do throughput and per-query latency compare
   with single queries on one thread?

**Deliverable:** a recall-versus-latency plot with the target marked, and a recommended configuration
with its memory footprint and your reasoning.

### Lab 5.5 — A multi-tenant retrieval service (2–3 hours)

**Goal:** put retrieval behind a service with tenant isolation and idempotent ingestion, plus the tests
that prove both.

1. Build a FastAPI service with `POST /documents` and `POST /search`. Back it with Qdrant in local mode
   (`QdrantClient(path="qdrant_data")`), with a dense vector and a BM25 sparse vector per chunk as in
   `qdrant_demo.py` (§5.12).
2. **Isolation.** Derive the tenant from the authenticated caller; for the lab, a bearer token looked up
   in a table is enough. Never read a tenant id from the request body. Every search adds a `must` filter
   on `tenant_id`, and the collection has a payload index on it, created with
   `models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)` (§5.8).
3. **Idempotent ingestion.** Derive each point id with `uuid.uuid5` from the tenant, document id and
   chunk index, and store the chunk's content hash. Re-ingesting an unchanged document must change
   nothing. A changed document must replace its old chunks, including when it has become shorter.
4. **Tests** with pytest, needing no network:
   - a leakage test that ingests the same text for two tenants and asserts that each tenant's searches
     return only its own points;
   - an idempotency test and a deletion test;
   - a recall canary that compares the service's top 10 with exact search on a fixed set of queries.
5. Add a `GET /health` endpoint that reports point counts per tenant and the canary's last result.

**Deliverable:** the service and its passing tests, plus a half-page design note on how the same design
maps to pgvector (row-level security) and to Pinecone (a namespace per tenant).

### Lab 5.6 — Fine-tuning with mined hard negatives (60 minutes, plus about two hours of runtime)

**Goal:** test the claim of §5.1 that hard negatives carry the training signal, on the setup of §5.3.

1. Start from `finetune_embedder.py`. Mine three hard negatives per training claim with
   `sentence_transformers.util.mine_hard_negatives`, using bge-small as the retriever over the SciFact
   corpus, with `range_min=10` to skip the very top ranks, `range_max=30` and `relative_margin=0.05`.
2. Mine a second set with the cross-encoder of §5.6 passed as `cross_encoder`, so that candidates are
   re-scored before the margin filter. This is meant to screen out likely *false* negatives, abstracts
   that are relevant but unlabeled. Section 5.6 found that this cross-encoder ranks SciFact poorly, so
   check whether its filtering helps here at all. At 14 pairs per second, re-scoring 30 candidates for
   each of the 919 training pairs takes about half an hour on our CPU.
3. Train three models with identical settings: in-batch negatives only (the §5.3 result), plus mined
   negatives, and plus cross-encoder-filtered negatives. Compare them on the test queries with paired
   bootstrap intervals.
4. Look at ten mined negatives that the cross-encoder removed. Are they really relevant?

**Deliverable:** a three-row results table with intervals, and a paragraph on whether mining paid off at
this data size.

---

## 5.15 Knowledge Checkpoint

Answer each question before expanding the solution.

<details>
<summary><strong>1.</strong> Why does a bi-encoder need contrastive training, rather than simply averaging a pretrained language model's token vectors?</summary>

Pretraining teaches a model to predict tokens, not to place texts with related meanings close together.
The Sentence-BERT authors found that averaged BERT token vectors did worse on semantic-similarity
benchmarks than averaged GloVe word vectors (Reimers and Gurevych, 2019). Contrastive training with the
InfoNCE loss pulls each query toward its positive and pushes it away from the other documents in the
batch. That objective gives similarity its meaning (§5.1).
</details>

<details>
<summary><strong>2.</strong> In <code>infonce.py</code>, the loss at scale 20 was 0.00002. Why so small, and what changed when a hard negative was added?</summary>

Every query was already far more similar to its own answer than to the random in-batch negatives. The
softmax therefore put a probability of almost 1 on the right document, and the batch had almost nothing
to teach. A hard negative scoring 0.68 against the answer's 0.74 raised the loss to 0.076, more than
3,000 times higher. Near misses carry the training signal, which is why recipes mine hard negatives and
use large batches (§5.1).
</details>

<details>
<summary><strong>3.</strong> When do cosine similarity, dot product and Euclidean distance rank documents identically, and what happened in §5.2 when they did not?</summary>

On unit vectors, $\lVert q - d \rVert^2 = 2 - 2\cos(q, d)$ and the dot product equals the cosine, so all
three rank identically. The static model's vectors ranged in length from 71 to 269. The dot product then
ranked the one-word document "Statins." first by a factor of more than two, and Euclidean distance ranked
the negated sentence first. Use the metric the model was trained with, normalize once, and search with
inner product (§5.2).
</details>

<details>
<summary><strong>4.</strong> bge-small scored 0.713 nDCG@10 with its query instruction and 0.720 without it. Should you drop the instruction?</summary>

Not on this evidence. The paired difference was −0.007 with a 95% interval from −0.021 to +0.006, so the
experiment cannot tell the two apart. The model card itself says to use whichever setting works better.
Decide on your own evaluation set, then treat the choice as part of the model version: queries embedded
one way and evaluated another way give silently different results (§5.3).
</details>

<details>
<summary><strong>5.</strong> Why did the static model keep 95% of its nDCG@10 at a quarter of its dimensions, while MiniLM kept only 86%?</summary>

The static model was trained with a Matryoshka loss, which applies the training objective to prefixes of
the vector (the first 64, 128, 256 dimensions and so on), so the first dimensions carry the most
information. MiniLM was not trained that way, so its information is spread over all 384 dimensions and
truncation removes part of it. Truncate only models trained for it, and measure on your data (§5.3).
</details>

<details>
<summary><strong>6.</strong> The first 8-bit quantization attempt lost 0.054 nDCG@10, and the corrected one lost nothing. What was the bug?</summary>

The code took dot products directly on the 8-bit codes. Scalar quantization is affine: each dimension has
its own offset and step, so a code is not proportional to the value it encodes, and the dot product of
codes ranks documents differently. Decoding the codes (code × step + low) before scoring, or correcting
for the offsets, restored 0.713. Quantization error itself was negligible (§5.3).
</details>

<details>
<summary><strong>7.</strong> Why does binary quantization need a rescoring step, and how much did it recover?</summary>

One bit per dimension keeps only the sign. Hamming distance then ties or misorders documents whose
full-precision scores differ slightly, which cost 0.087 nDCG@10. Rescoring the top 40 with the float
query against the same 1-bit document vectors cut the loss to 0.053 without storing anything extra.
Rescoring cannot recover documents missing from the shortlist, which is why Recall@100 stayed at 0.890.
A common production layout keeps the 1-bit vectors in memory and rescores with 8-bit vectors read from
disk (§5.3).
</details>

<details>
<summary><strong>8.</strong> Which analyzer change helped BM25 most on SciFact, and why did removing stop words matter so little?</summary>

Stemming: +0.022 nDCG@10 and +0.042 Recall@100. Claims and abstracts use different inflections of the
same words (*inhibits*, *inhibition*), and stemming lets them match. Stop words occur in nearly every
document, so their IDF is already close to zero, and removing them mainly makes the index smaller and
queries faster (§5.4).
</details>

<details>
<summary><strong>9.</strong> How do SPLADE's dimensions differ from BM25's terms, and what do expansion terms buy and cost?</summary>

BM25's terms come from an analyzer (tokens, lowercased, stemmed). SPLADE's dimensions are the tokenizer's
50,265 subword pieces, with learned weights. Expansion terms let a text match words it never uses, such
as *cardiac* for "heart attacks". The costs are an encoder at indexing and query time, a larger index
(225 non-zero weights per abstract), and some noise (*weapon* and *encryption* for "attacks") (§5.4).
</details>

<details>
<summary><strong>10.</strong> Why does reciprocal rank fusion ignore scores, and what did score blending do on SciFact?</summary>

BM25 scores are unbounded and depend on the query's terms, while cosine similarities sit in a narrow band
that differs between models, so the raw numbers cannot be added. RRF uses only ranks, which are comparable
across any retrievers and need no tuning. Score blending must rescale the scores first; min-max
normalization per query is sensitive to outliers, and the weight must be tuned. On SciFact the untuned
blend of BM25 and BGE scored 0.735 nDCG@10 against RRF's 0.729, with lower Recall@100 (0.955 against
0.968), differences well inside the intervals. Only three-way RRF with SPLADE was reliably better than
BGE alone (+0.030) (§5.5).
</details>

<details>
<summary><strong>11.</strong> Why can a cross-encoder not serve as the first stage, and what limits how much it helps?</summary>

It needs one forward pass per (query, document) pair, and nothing can be precomputed, so scoring a whole
corpus for every query is far too slow: at 14 pairs per second on our CPU, the 5,183 SciFact abstracts
would take about six minutes per claim. It therefore reranks a short list from cheap retrievers. Three
things limit its gain: recall at the rerank depth (a document outside the top 20 cannot be promoted), its
maximum input length, and how well its training domain matches yours. On SciFact, the MS MARCO
cross-encoder improved no first stage reliably and lowered the fused ranking by 0.026, because it rewarded
abstracts that repeat the claim's terms over abstracts that bear on the claim (§5.6).
</details>

<details>
<summary><strong>12.</strong> What is embedding dilution, and what did the experiments in §5.7 show about chunk size?</summary>

Dilution is the loss of specificity when one vector has to summarize several topics: the vector becomes
a compromise, and a query about any one topic matches it less well. In practice it is entangled with
truncation. With an unrelated abstract in front of the relevant one, MiniLM's 256-token window was full
before the relevant text began, and the relevant abstract's median rank fell from 1 to 2,005; appending
the same abstract barely mattered, because the addition was cut off. bge-small, which reads 512 tokens,
saw part of the appended text and showed the dilution itself, a similarity drop from 0.773 to 0.758. On
the 648 stitched reports, one vector per report scored 0.147 nDCG@10, and every chunker recovered most
of the loss. Halving 250-token windows to 128 tokens gained a reliable 0.034, halving again added nothing
measurable, and splitting at paragraph boundaries beat fixed windows of the same size by 0.037. Small
chunks match precisely but give the LLM little context, which is why
parent–child retrieval matches on small chunks and returns their larger parents (§5.7).
</details>

<details>
<summary><strong>13.</strong> Why does post-filtering fail for selective filters, and what do engines do instead?</summary>

Post-filtering discards failing results after the ANN search, so a top-k search returns about k ×
selectivity results: in §5.8, a top-10 search under a 10% filter returned one result on average, and
fetching 100 failed once the filter matched 1% of rows. Filtered ANN checks the filter during traversal,
but its recall falls when few visited nodes pass, or when the passing rows lie away from the query's
region. Engines therefore estimate the filter's cardinality per query. Below a threshold they find the
matching rows through a payload index and search them exactly, which is exact and, for small sets, also
fastest (0.03 ms for 90 rows in §5.8). Above it they use filtered graph traversal, kept connected and
complete by extra links within payload values (Qdrant), ACORN-style traversal (Weaviate) or iterative
index scans (pgvector).
</details>

<details>
<summary><strong>14.</strong> What do HNSW's M, efConstruction and efSearch control, and which can you change after building?</summary>

M is the number of links per node (up to 2M on layer 0 in FAISS and hnswlib): higher M raises recall at a
given efSearch and costs memory, about 2M × 4 bytes per vector, and build time. efConstruction is the beam
width used to find each new node's neighbors, so it sets graph quality and build time. Both are fixed once
the graph is built; changing them means rebuilding the index. efSearch is the beam width at query time and
can change with every query. In §5.9 it moved recall@10 from 0.937 to 0.999 while latency rose from 0.08
to 0.76 ms (M = 16). It must be at least k.
</details>

<details>
<summary><strong>15.</strong> Why does an IVF-PQ index usually re-rank its candidates with full vectors?</summary>

PQ scores are approximations: each vector is reconstructed from 48 centroid ids, and the errors are large
compared with the small score gaps among the nearest neighbors. PQ therefore finds the right neighborhood
but orders it poorly. In §5.11, scoring every PQ code found 75.5% of the true top 10, yet PQ's top 100
contained nearly all of them, and re-ranking those 100 with exact vectors gave a recall of 1.000. FAISS's
IVF-PQ in §5.9 stopped at about 73% recall without re-ranking and reached 97% with it. The exact vectors
can live on SSD, because only a short list of them is read per query.
</details>

<details>
<summary><strong>16.</strong> When is pgvector the right first choice, and what signals that it is time to move to a dedicated engine?</summary>

When the application already runs PostgreSQL and the index fits in one server's memory. You get one
system to operate, transactions that cover the vectors and the rows they describe, and SQL for filters
and joins. Move when the index outgrows one machine, when filtered or hybrid queries need work-arounds,
when vector traffic starts to affect the transactional workload, or when you need features such as
built-in sparse vectors or tenant-aware sharding (§5.12, §5.13).
</details>

<details>
<summary><strong>17.</strong> How do you change the embedding model behind a live index without downtime?</summary>

Vectors from two models are not comparable, so the new model needs a new index. Build it alongside the
old one (blue/green), backfill it, and dual-write new documents to both. Compare the two on the evaluation
set, then switch an alias or a configuration flag so queries move to the new index together with the new
query encoder. Keep the old index until the new one has proved itself in production (§5.3).
</details>

---

## 5.16 Interview Questions

These are representative questions of the kind asked in GenAI engineering interviews, with model
answers. The full question bank is in [Interview Preparation](Interview_Preparation/README.md).

**Q1. How is a text embedding model trained?** *(Medium)*
A transformer encoder turns the text into token vectors, and pooling (mean, CLS or last token) makes one
vector. Training is contrastive: (query, positive) pairs with the InfoNCE loss, where the other documents
in the batch act as negatives and a temperature scales the similarities. Modern recipes pretrain on
hundreds of millions of weakly supervised pairs, then fine-tune on labelled data with mined hard
negatives, filtered for false negatives with a cross-encoder.
*Follow-ups:* Why do large batches help? (More in-batch negatives per step; GradCache makes them
affordable.) What is a false negative, and why does it hurt? (An unlabelled relevant document used as a
negative teaches the model to push relevant documents away.)

**Q2. Cosine similarity, dot product or Euclidean distance: which would you use?** *(Easy)*
Whichever the model was trained with, usually cosine. Normalize the vectors once and use inner product:
on unit vectors all three give the same ranking, and inner product is the cheapest. Without
normalization, the dot product favours long vectors. Similarity scores are not comparable across models,
so thresholds must be calibrated per model version.
*Follow-up:* Does a high similarity mean the document agrees with the query? (No. A negated sentence
scored 0.87 with BGE in §5.2; embeddings capture topic far more strongly than truth.)

**Q3. How do you choose an embedding model for a new product?** *(Medium)*
Shortlist on MTEB's retrieval tasks, filtered by languages, context length, licence, size and cost. Then
evaluate the shortlist on your own queries and documents, because leaderboard ranks do not transfer
reliably to a specific domain. Weigh quality against embedding throughput, vector size (memory and
cost), and whether a hosted API is acceptable for your data. Check whether the model expects query
instructions, and whether it supports Matryoshka truncation or quantization.
*Follow-ups:* When would you fine-tune? (When a domain evaluation set shows a gap and you have or can
generate pairs; §5.3.) How would you justify the model's cost? (Quality gain on your evaluation set per
dollar of embedding and storage.)

**Q4. Explain BM25. When does it beat dense retrieval?** *(Easy)*
BM25 sums, over query terms, the IDF times a saturating term-frequency factor, normalized for document
length ($k_1$ controls saturation, $b$ the length penalty). It wins on exact identifiers, codes, names and
rare or new terms, and when users expect literal matches. It needs no model or GPU and is cheap to update.
On SciFact, a stemmed BM25 scored 0.687 nDCG@10 against bge-small's 0.713 (§5.4).
*Follow-up:* What matters more, $k_1$ and $b$, or the analyzer? (Usually the analyzer: stemming added
0.022, while changing the parameters moved the score by 0.010.)

**Q5. What is hybrid search, and how do you combine the results?** *(Medium)*
Run a lexical retriever (BM25 or a learned sparse model) and a dense one in parallel, fuse their rankings,
and optionally rerank the fused short list. The two fail on different queries: on SciFact, BM25 was
better than BGE on 55 claims and worse on 72. Fuse with reciprocal rank fusion, $\sum 1/(k + \text{rank})$
with $k = 60$, which needs no score normalization, or with a weighted sum of normalized scores tuned on
labelled queries. Fusion mostly raises recall: Recall@100 went from 0.942 (BGE) to 0.968, and three-way
RRF with SPLADE gave the only significant nDCG@10 gain, +0.030 (§5.5).
*Follow-ups:* How do you keep the two indexes consistent? (One record with both representations, as in
databases with built-in hybrid search, or one ingestion pipeline that writes, updates and deletes in
both.) Does hybrid always help? (No. Measure it with a paired test on your own queries.)

**Q6. Compare bi-encoders, cross-encoders and late interaction (ColBERT).** *(Medium)*
A bi-encoder embeds query and document separately, so documents are embedded once and searched with an ANN
index; it is fast but compresses each text into one vector. A cross-encoder reads the pair together and
outputs one score; it is usually the most accurate in its training domain, but it needs one forward pass
per pair, so it is used only to rerank a short list. ColBERT keeps one vector per token and scores with
MaxSim, the sum over query tokens of each one's best match in the document; it is more accurate than one
vector per text and still allows pre-computed document vectors, at the cost of a much larger index.
*Follow-up:* How many candidates should you rerank? (Measure: quality usually saturates after a few dozen,
while latency grows linearly with the number of pairs.)

**Q7. How do you chunk documents for retrieval?** *(Medium)*
Start from the constraints: the embedding model's maximum input, counted in its own tokens; the LLM's
context budget; and what a citation should point to. Split along the document's structure first
(headings, sections, paragraphs; functions for code; tables kept whole), merge small pieces and split
large ones recursively under a token limit below the model's window, and add modest overlap. Restore the
context a chunk loses: prepend the title and section path, return the parent section of a matched child
chunk, or add LLM-written context (contextual retrieval). Store metadata on every chunk (document id,
position, section, dates, access labels). Then treat chunk size as a hyperparameter and measure it on
labeled queries with paired comparisons. In §5.7, 128-token windows beat 250-token windows by 0.034
nDCG@10 (95% CI +0.006 to +0.062), structure-aware recursive splitting beat fixed windows of the same size
by 0.037, and semantic breakpoints did worse than recursive splitting while costing an embedding per
sentence.
*Follow-up:* How would you chunk PDFs with tables? (Extract layout-aware text first, keep each table
whole or split it by rows with the header row repeated, and index a text description of it; §6.4 covers
parsing.)

**Q8. Explain HNSW.** *(Hard)*
HNSW is a layered proximity graph. Each vector is a node linked to up to M near neighbors (2M on the
bottom layer). Every node is on layer 0, and a random, exponentially shrinking subset also appears on
higher layers, whose links are therefore long. A search enters at the top, walks greedily to the node
nearest the query, descends a layer and repeats; on layer 0 it runs a beam search that keeps the efSearch
best candidates. Insertion runs the same search with a beam of efConstruction and links the new node to
neighbors in diverse directions, which preserves long links and connectivity. Costs: vectors and links
must sit in RAM (§5.9 measured 14 MB of links for 100,000 vectors at M = 16, on top of 154 MB of vectors),
builds are slow (38 s for those 100,000 vectors on one core), deletes are tombstones, and recall drops
under selective filters. In return it gives the best recall at low latency in memory (99.1% recall@10 in
0.2 ms, 44 times faster than exact search in §5.9) and supports incremental inserts.
*Follow-up:* What happens as many vectors are deleted? (Tombstoned nodes still route searches but are
never returned; heavy churn degrades the graph until the engine repairs or rebuilds it, so monitor recall
with canary queries checked against exact search.)

**Q9. How do IVF and product quantization work, and when would you use them?** *(Hard)*
IVF clusters the vectors with k-means into nlist lists and, for each query, scans only the nprobe lists
whose centroids are nearest; recall follows the share of data scanned (64.4% with one probe and 96.3% with
16 in §5.11). PQ compresses each vector by splitting it into m sub-vectors and replacing each with the id
of its nearest centroid in that subspace's codebook; queries are scored with lookup tables (asymmetric
distance computation). IVF-PQ combines them and encodes each vector's residual from its IVF centroid. Use
IVF when builds must be fast and memory overhead small (4 s to build against about 40 s for HNSW in §5.9),
and add PQ when the vectors do not fit in RAM (8 MB instead of 154 MB). Because PQ orders near neighbors
poorly, re-rank a shortlist with exact vectors, often stored on SSD. Both need training data that
represents the collection, and retraining when the data drifts.
*Follow-up:* How do you choose nlist and nprobe? (Start with nlist between $4\sqrt{n}$ and $16\sqrt{n}$,
then sweep nprobe until recall against exact search meets the target within the latency budget.)

**Q10. How do you combine vector search with metadata filters?** *(Hard)*
Store the filterable fields as metadata on every vector and index them. Then choose among three
strategies: post-filtering (ANN top k, then drop failures), which returns too few results for selective
filters; filtered ANN (check the filter during traversal), which is fast but loses recall when few nodes
pass or when the passing nodes lie far from the query; and pre-filtering (find the matching rows through a
payload index, then search them exactly), which is exact and fastest for small sets. In §5.8, filtered
HNSW kept 91.5% recall under a 10% filter but only 48.6% under a 1% filter, while exact search over the 1%
subset took 0.69 ms. Good engines estimate cardinality per query and switch strategies, and keep filtered
traversal working with payload-aware links (Qdrant), ACORN (Weaviate) or iterative index scans (pgvector
0.8). For tenants, choose between a shared index with a mandatory tenant filter and partitions per tenant,
derive the filter from the authenticated session, and test for cross-tenant leakage.
*Follow-up:* Why can a tenant filter behave worse than a random filter of the same size? (Its rows are
not spread evenly through the graph but gathered in the regions of the tenant's topics, so filtered
traversal from a query about anything else may never reach them; in §5.8 an unrelated article's rows got
2% recall from filtered HNSW. Tenant-aware indexes and partitions avoid the problem.)

**Q11. How do you evaluate a retrieval system?** *(Medium)*
Build a set of real queries with judged relevant documents, ideally before choosing a system. Measure
ranking quality with nDCG@10 or MRR, and coverage with Recall@k at the depth the next stage consumes
(the reranker's or the LLM's context). Compare systems on the same queries with paired tests, and break
results down by query type. Separately, track ANN recall against exact search, and latency at the 99th
percentile under realistic load.
*Follow-ups:* How do you get judgments cheaply? (Start with 50–100 hand-labelled queries; LLM-generated
queries and LLM judges help but must be validated against human labels; Chapter 12.) Why paired tests?
(Per-query differences cancel the variation in query difficulty, so smaller real differences become
detectable.)

**Q12. Would you use pgvector or a dedicated vector database?** *(Medium)*
Start with pgvector when the data is already in PostgreSQL and the index fits on one server: one system,
transactional consistency, SQL filters and joins. Choose a dedicated engine (Qdrant, Weaviate, Milvus) or
a managed one (Pinecone) when scale exceeds one machine, when filtered, hybrid or multi-tenant workloads
dominate, or when the team wants no database operations at all. Either way, benchmark on your own data.
*Follow-up:* What changed in pgvector 0.8? (Iterative index scans, which keep scanning until enough rows
pass the filter, fixing the classic post-filter problem.)

**Q13. You must switch the embedding model of a 100-million-vector index. How?** *(Hard)*
Plan it as a migration. Estimate the cost: 100 million chunks times their average tokens at the new
model's price or measured throughput. Build a new index alongside the old one, backfill it in batches
with checkpoints, and dual-write new and changed documents to both. Gate the switch on the evaluation set
and a shadow comparison of live queries. Switch queries and the query encoder together through an alias,
and keep the old index for rollback. Never mix vectors from two models in one index.
*Follow-up:* How do you avoid paying this often? (Version embeddings with the model and its settings, keep
the source text so re-embedding is possible, and choose a model with headroom.)

**Q14. How would you design multi-tenant retrieval?** *(Medium)*
Choose between a collection per tenant (strong isolation, but overhead per collection that limits the
number of tenants) and a shared collection with a tenant filter (scales to many tenants; isolation
depends on applying the filter everywhere). Engines help with the latter: Qdrant's tenant-aware payload
indexes, Weaviate's tenant shards, Pinecone's namespaces, PostgreSQL's row-level security. Derive the
tenant from the authenticated session, never from user input, and test for cross-tenant leakage in CI.
*Follow-up:* What about per-document permissions? (Attach access labels to each chunk at ingestion, filter
by the user's groups at query time, and propagate permission changes through the ingestion pipeline.)

**Q15. How do you cut the memory of a billion-vector index?** *(Hard)*
Size it first: a billion 768-dimensional float32 vectors take 3 TB. Then combine techniques: fewer
dimensions (Matryoshka truncation, if the model supports it), fewer bits (8-bit scalar quantization was
lossless on SciFact; binary needs rescoring), compressed codes (IVF-PQ with re-ranking), and disk-based
indexes (DiskANN-style graphs with compressed vectors in memory and full vectors on SSD). Shard across
machines for the rest. Measure recall after each step.
*Follow-up:* What did binary quantization cost on SciFact? (0.087 nDCG@10 with Hamming ranking alone,
and 0.053 after rescoring the top 40 with the float query against the 1-bit vectors.)

**Q16. Why might retrieval quality degrade in production over time?** *(Medium)*
New content and vocabulary the model handles poorly, and queries that drift from the evaluation set.
Index changes can degrade recall: heavy churn in HNSW, tombstones, or a rebuild with different parameters.
Mismatched model versions between ingestion and queries break results silently. Filters change, chunking
code changes, and ingestion lags. Monitor with recall canaries against exact search, track ingestion lag,
and refresh the evaluation set from production queries.
*Follow-up:* How do you notice a silent failure? (Canary queries with known answers, run on a schedule,
alerting on any drop.)

**Q17. A RAG answer is wrong. How do you tell whether retrieval is to blame?** *(Medium)*
Look at the retrieved chunks for that query. If the answer is not in them, retrieval failed: check whether
the right document was in the top 100 (a ranking problem, so try reranking or fusion) or missing
(a recall problem: chunking, analyzer, embedding model or filters). If the answer is in them, generation
failed. Make this systematic with separate retrieval metrics (Recall@k on judged chunks) and generation
metrics (faithfulness), as Chapter 6 does.
*Follow-up:* What if the right chunk was retrieved but cut off? (A chunking problem: the answer straddles
a boundary; use structure-aware splitting, overlap, or parent-document retrieval; §5.7 and Chapter 6.)

**Q18. What is Matryoshka representation learning, and when would you use it?** *(Medium)*
A training method that applies the loss to prefixes of the embedding (for example the first 64, 128, 256
and all dimensions), so that a truncated vector remains useful. It lets one model serve several cost
points: short vectors for a fast first pass or a large index, and full vectors for rescoring. Truncating
a model not trained this way loses much more: on SciFact, MiniLM kept 86% of its nDCG@10 at a quarter of
its dimensions, while the Matryoshka-trained static model kept 95%.
*Follow-up:* How does it combine with quantization? (Multiplicatively: 256 dimensions at 8 bits take 256
bytes instead of 4,096 for 1,024 float32 dimensions; measure the quality of each combination.)

---

## 5.17 Exercises

1. **BM25 variants.** Implement BM25+ (Lv and Zhai, 2011), which adds a constant to every matching term's
   frequency factor, in `bm25.py`. Compare it with BM25 on SciFact with paired intervals (§5.4).
2. **RRF sensitivity.** Sweep RRF's $k$ over 1, 10, 60 and 200, and its depth over 20, 100 and 1,000, in
   `hybrid_rerank.py`. Is the default worth tuning (§5.5)?
3. **Learned fusion weights.** Use SciFact's training claims to choose the blend weight $\alpha$ and a
   weighted RRF, then evaluate both once on the test claims. Report how much of the gain survives the move
   from training to test claims (§5.5).
4. **Reranking depth.** Rerank the top 5, 10, 20, 50 and 100 candidates. Plot nDCG@10 and seconds per
   query against depth, and find where quality stops improving (§5.6).
5. **Hierarchy matters?** Add HNSW's layers to `nsw_scratch.py` and compare it with the flat graph at the
   same number of similarity computations, with random and with sampled entry points (§5.10).
6. **Better product quantization.** Add residual encoding to `ivfpq_scratch.py`: quantize each vector's
   offset from its IVF centroid rather than the vector itself. Measure recall@10 at equal code size
   (§5.11).
7. **The filter crossover.** Using `filtered_search.py`, find the selectivity below which brute force over
   the matching subset is faster than filtered HNSW. Explain why engines switch strategies at a threshold
   (§5.8).
8. **Matryoshka fine-tuning.** Fine-tune MiniLM on SciFact's training pairs with `MatryoshkaLoss` wrapped
   around the contrastive loss. Compare its truncation curve with the original model's (§5.3).
9. **Relevance is not agreement.** Some SciFact claims share their gold abstract but assert opposite or
   different things: 1099 and 1100 (statins decrease or increase cholesterol), 491 and 1292, and claims
   1368 and 1370. Compare the rank of the shared abstract for each claim under bge-small and under the
   reranker. Then add a natural-language-inference model that classifies each retrieved abstract as
   supporting or refuting the claim (§5.2, §5.6).
10. **Size a deployment.** For 30 million chunks at 1,024 dimensions, 300 queries per second and a
    99th-percentile target of 50 ms, write a sizing plan: memory per replica in float32, 8-bit and
    binary-plus-rescoring layouts, the number of replicas, and the measurements you would need before
    committing (§5.13).

---

## 5.18 References and Further Reading

**Embedding models and training**
- van den Oord et al., *Representation Learning with Contrastive Predictive Coding* (InfoNCE, 2018): https://arxiv.org/abs/1807.03748
- Henderson et al., *Efficient Natural Language Response Suggestion for Smart Reply* (in-batch negatives, 2017): https://arxiv.org/abs/1705.00652
- Reimers and Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (2019): https://arxiv.org/abs/1908.10084
- Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020): https://arxiv.org/abs/2004.04906
- Gao et al., *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup* (GradCache, 2021): https://arxiv.org/abs/2101.06983
- Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training* (E5, 2022): https://arxiv.org/abs/2212.03533
- Li et al., *Towards General Text Embeddings with Multi-stage Contrastive Learning* (GTE, 2023): https://arxiv.org/abs/2308.03281
- Xiao et al., *C-Pack: Packed Resources For General Chinese Embeddings* (BGE, 2023): https://arxiv.org/abs/2309.07597
- Wang et al., *Improving Text Embeddings with Large Language Models* (E5-Mistral, 2024): https://arxiv.org/abs/2401.00368
- Zhang et al., *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models* (2025): https://arxiv.org/abs/2506.05176
- Kusupati et al., *Matryoshka Representation Learning* (2022): https://arxiv.org/abs/2205.13147
- Bonifacio et al., *InPars: Data Augmentation for Information Retrieval using Large Language Models* (2022): https://arxiv.org/abs/2202.05144
- Dai et al., *Promptagator: Few-shot Dense Retrieval From 8 Examples* (2022): https://arxiv.org/abs/2209.11755
- Shakir, Aarsen and Lee, *Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval* (Hugging Face blog, 2024): https://huggingface.co/blog/embedding-quantization
- Sentence Transformers documentation (training, losses, sparse encoders, cross-encoders): https://sbert.net/

**Benchmarks and evaluation**
- Muennighoff et al., *MTEB: Massive Text Embedding Benchmark* (2022): https://arxiv.org/abs/2210.07316; leaderboard: https://huggingface.co/spaces/mteb/leaderboard
- Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* (2021): https://arxiv.org/abs/2104.08663
- Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (SciFact, 2020): https://arxiv.org/abs/2004.14974
- Weller et al., *On the Theoretical Limitations of Embedding-Based Retrieval* (LIMIT, 2025): https://arxiv.org/abs/2508.21038
- Aumüller et al., *ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms* (2020): https://arxiv.org/abs/1807.05614; results: https://ann-benchmarks.com/

**Lexical, sparse and hybrid retrieval**
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009): https://doi.org/10.1561/1500000019
- Lv and Zhai, *Lower-Bounding Term Frequency Normalization* (BM25+, 2011): https://doi.org/10.1145/2063576.2063584
- Formal et al., *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking* (2021): https://arxiv.org/abs/2107.05720
- Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (2009): https://doi.org/10.1145/1571941.1572114
- Carbonell and Goldstein, *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries* (1998): https://doi.org/10.1145/290941.291025

**Reranking and late interaction**
- Nogueira and Cho, *Passage Re-ranking with BERT* (2019): https://arxiv.org/abs/1901.04085
- Khattab and Zaharia, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT* (2020): https://arxiv.org/abs/2004.12832
- Santhanam et al., *ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction* (2022): https://arxiv.org/abs/2112.01488
- Sun et al., *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents* (RankGPT, 2023): https://arxiv.org/abs/2304.09542

**Chunking and context**
- Anthropic, *Introducing Contextual Retrieval* (2024): https://www.anthropic.com/news/contextual-retrieval
- Günther et al., *Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models* (2024): https://arxiv.org/abs/2409.04701
- Qu et al., *Is Semantic Chunking Worth the Computational Cost?* (2024): https://arxiv.org/abs/2410.13070

**Vector indexes**
- Malkov and Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs* (HNSW, 2018): https://arxiv.org/abs/1603.09320
- Jégou, Douze and Schmid, *Product Quantization for Nearest Neighbor Search* (2011): https://doi.org/10.1109/TPAMI.2010.57
- Ge et al., *Optimized Product Quantization for Approximate Nearest Neighbor Search* (OPQ, 2013): https://doi.org/10.1109/CVPR.2013.379
- Subramanya et al., *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node* (2019): https://papers.nips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html
- Chen et al., *SPANN: Highly-efficient Billion-scale Approximate Nearest Neighbor Search* (2021): https://arxiv.org/abs/2111.08566
- Patel et al., *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data* (2024): https://arxiv.org/abs/2403.04871
- Bachrach et al., *Speeding Up the Xbox Recommender System Using a Euclidean Transformation for Inner-Product Spaces* (2014): https://doi.org/10.1145/2645710.2645741
- Douze et al., *The Faiss Library* (2024): https://arxiv.org/abs/2401.08281

**Vector databases: documentation**
- pgvector: https://github.com/pgvector/pgvector
- FAISS wiki: https://github.com/facebookresearch/faiss/wiki
- Qdrant: https://qdrant.tech/documentation/
- Pinecone: https://docs.pinecone.io/
- Weaviate: https://docs.weaviate.io/weaviate
- Chroma: https://docs.trychroma.com/

**Models used in this chapter**
- all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- bge-small-en-v1.5: https://huggingface.co/BAAI/bge-small-en-v1.5
- static-retrieval-mrl-en-v1: https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1
- granite-embedding-30m-sparse: https://huggingface.co/ibm-granite/granite-embedding-30m-sparse
- ms-marco-MiniLM-L6-v2 cross-encoder: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2

---

**Next:** [Chapter 6 — Retrieval-Augmented Generation](06_Retrieval_Augmented_Generation.md), which builds
on this chapter's retrieval stack: ingestion and parsing pipelines, query transformation, context assembly,
grounded generation with citations, and RAG evaluation.
