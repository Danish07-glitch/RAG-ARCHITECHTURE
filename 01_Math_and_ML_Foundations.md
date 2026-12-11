# Chapter 1 — Mathematical and Machine Learning Foundations

> **Level 1 of 12** · Estimated time: 2 weeks (20–24 hours) · Prerequisites: comfortable Python, basic NumPy
> **What you will build:** a vector-similarity toolkit, a scalar autograd engine (backpropagation from
> scratch), a PyTorch classifier with a proper training loop, and a statistics helper that puts
> confidence intervals on LLM evaluation results.

---

## Chapter at a Glance

Large language models are built from a small set of mathematical ideas used at enormous scale:
vectors and matrix multiplication, probability distributions over tokens, gradients, and an
optimizer that follows those gradients downhill. You do not need a mathematics degree to be an
excellent GenAI engineer. You do need *working fluency* with these ideas. When someone says
"the attention scores are a $T \times T$ matrix", "the loss is cross-entropy over the vocabulary"
or "LoRA learns a low-rank update", you should immediately see what is being computed and why.

This chapter builds that fluency with an engineer's priorities: every concept is tied to where it
appears in real GenAI systems, and every formula is implemented in code you can run.

**Learning objectives.** By the end of this chapter you will be able to:

1. Reason about tensor shapes through a neural network and predict the output shape of any matrix product.
2. Compute and interpret dot products, norms and cosine similarity, and explain when they are equivalent.
3. Explain softmax, temperature, entropy, cross-entropy, KL divergence and perplexity, and compute each by hand.
4. Put a confidence interval on an evaluation score and decide whether a measured improvement is real.
5. Derive gradients with the chain rule and implement reverse-mode automatic differentiation from scratch.
6. Write a correct PyTorch training loop and explain what each line contributes.
7. Compare SGD, momentum, Adam and AdamW, and explain learning-rate warmup and gradient clipping.
8. Explain why low-rank structure, embeddings and contrastive learning matter for LLMs.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| Vectors, dot product, cosine similarity, norms | **CORE** | High |
| Matrix multiplication, shapes, broadcasting, batched matmul | **CORE** | High |
| Rank, low-rank factorization, SVD intuition | **ADVANCED** | Medium (LoRA questions) |
| Probability, conditional probability, chain rule of probability | **CORE** | High |
| Softmax, temperature, entropy, cross-entropy, perplexity | **CORE** | High |
| KL divergence | **ADVANCED** | Medium (RLHF/DPO, distillation) |
| Evaluation statistics: standard error, bootstrap, paired tests | **CORE** | Medium (rare in interviews, essential at work) |
| Derivatives, gradients, chain rule, computational graphs | **CORE** | High |
| Jacobians and vector–Jacobian products | **ADVANCED** | Low |
| Supervised/unsupervised/self-supervised learning, bias–variance | **CORE** | High |
| Precision, recall, F1, ROC-AUC, calibration | **CORE** | High |
| Neural networks, activations, initialization | **CORE** | High |
| Backpropagation and autograd | **CORE** | High |
| Loss functions and optimizers (SGD, Adam, AdamW) | **CORE** | High |
| Learning-rate schedules, clipping, mixed precision | **ADVANCED** | Medium |
| Embeddings and contrastive learning (InfoNCE) | **CORE** | High |
| Convergence proofs, measure-theoretic probability | **RESEARCH** | Low |

---

## 1.1 How Much Math Does a GenAI Engineer Need?

The honest answer is: less than a research scientist, but more than most application developers
assume. The useful way to think about it is in three tiers of depth.

**Tier 1 — Compute it and reason with it.** These are the ideas you use weekly at work and must be
able to apply on a whiteboard without hesitation:

- Dot products, norms and cosine similarity (retrieval, embeddings, reranking).
- Matrix multiplication and tensor shapes (every model, every batch, every debugging session).
- Softmax, log-probabilities and cross-entropy (decoding, classification with LLMs, training loss).
- Back-of-the-envelope arithmetic: bytes per parameter, KV-cache size, tokens per second, cost per
  thousand requests (capacity planning and interviews).
- Basic statistics: means, standard errors, confidence intervals (evaluations and A/B tests).

**Tier 2 — Understand the mechanism.** You rarely compute these by hand, but you must understand them
well enough to debug, tune and explain trade-offs:

- Gradients, the chain rule and backpropagation (why training diverges, why gradients vanish).
- Optimizers and learning-rate schedules (fine-tuning that does or does not converge).
- Attention as weighted averaging of vectors (Chapter 2).
- KL divergence (RLHF and DPO keep a tuned model close to a reference model; distillation).
- Low-rank factorization and SVD (why LoRA works; why embeddings can be compressed).
- Quantization error (why 4-bit models lose quality on some tasks but not others).

**Tier 3 — Optional depth.** Valuable if you move toward research, but not required for engineering
roles: convergence proofs for optimizers, measure-theoretic probability, information geometry, the
spectral theory of attention, and formal generalization bounds.

| Math area | Where it appears in GenAI engineering | Tier |
|-----------|---------------------------------------|------|
| Vectors, dot product, cosine | Semantic search, vector databases, reranking, deduplication | 1 |
| Matrix multiplication, shapes | Every layer of every model; batching; debugging shape errors | 1 |
| Softmax, log-probs | Next-token probabilities, LLM-based classification, confidence scores | 1 |
| Cross-entropy, perplexity | Training/fine-tuning loss, model comparison | 1 |
| Statistics (SE, bootstrap) | Evaluation reports, prompt A/B tests, regression gates | 1 |
| Gradients, chain rule | Training dynamics, fine-tuning failures | 2 |
| Optimizers (Adam/AdamW) | Fine-tuning hyperparameters, memory budgets | 2 |
| KL divergence | RLHF/DPO, knowledge distillation | 2 |
| SVD, rank | LoRA, embedding compression, PCA visualizations | 2 |
| Jacobians | Understanding autograd internals | 3 |
| Convergence theory | Optimizer research | 3 |

```mermaid
flowchart LR
    LA["Linear algebra<br/>vectors, matmul, rank"] --> NN["Neural networks<br/>layers as matrix ops"]
    P["Probability<br/>softmax, entropy"] --> LOSS["Loss functions<br/>cross-entropy"]
    C["Calculus<br/>gradients, chain rule"] --> BP["Backpropagation"]
    NN --> BP
    LOSS --> BP
    BP --> OPT["Optimizers<br/>SGD, Adam, AdamW"]
    LA --> EMB["Embeddings &<br/>similarity"]
    OPT --> TR["Transformers<br/>(Chapter 2)"]
    EMB --> TR
    P --> TR
```
*Figure 1.1 — Dependency map of the mathematical ideas in this chapter and how they converge on the transformer.*

The map shows why the chapter is ordered the way it is. Linear algebra gives you the *representation*
(everything is a vector or a matrix). Probability gives you the *objective* (predict a distribution
over the next token and measure how wrong you are with cross-entropy). Calculus gives you the
*learning mechanism* (gradients via backpropagation). Optimizers turn gradients into weight updates.
Embeddings and similarity are where linear algebra meets meaning, and all of these converge in the
transformer architecture you will build in Chapter 2.

> [!TIP]
> Read this chapter with a Python REPL open. Every formula has a few lines of NumPy beside it.
> Changing an input and predicting the output *before* you run the code is the fastest way to build
> intuition.

---

## 1.2 Linear Algebra Essentials

### Vectors: points, directions and features

A vector is an ordered list of numbers: $\mathbf{x} = [x_1, x_2, \dots, x_d] \in \mathbb{R}^d$.
In GenAI work a vector almost always represents *something*: a token's embedding, a document's
semantic fingerprint, a hidden state inside a network, or a row of model weights. The dimension $d$
is the number of features: 384 for a small embedding model, 4,096 for the hidden state of an
8-billion-parameter LLM.

Two geometric readings are both useful. A vector is a **point** in $d$-dimensional space, so
similar items are nearby points. It is also a **direction** from the origin, so similar items point
in similar directions. Retrieval systems lean on the second reading.

### The dot product

The dot product of two vectors multiplies corresponding components and sums the results:

$$
\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i = \|\mathbf{a}\|\,\|\mathbf{b}\| \cos\theta
$$

The second form is the geometric one. The dot product is large when the vectors are long *and*
point in the same direction, zero when they are perpendicular (orthogonal), and negative when they
point in opposite directions. Almost everything in a neural network is a dot product: a neuron
computes $\mathbf{w} \cdot \mathbf{x} + b$, an attention score is $\mathbf{q} \cdot \mathbf{k}$,
and a similarity search ranks documents by $\mathbf{q} \cdot \mathbf{d}$.

### Norms

A norm measures a vector's length. The two you will meet constantly are:

$$
\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2} \qquad\qquad \|\mathbf{x}\|_1 = \sum_i |x_i|
$$

The L2 (Euclidean) norm is the default. L1 appears in sparse methods and regularization. Dividing a
vector by its L2 norm produces a **unit vector** of length 1, a process called *L2 normalization*.
This matters enormously for retrieval, as you will see next.

### Cosine similarity

Cosine similarity keeps only the angle between two vectors and discards their lengths:

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} \in [-1, 1]
$$

When both vectors are L2-normalized, the denominator is 1 and **cosine similarity equals the dot
product**. That is why many vector databases ask you to normalize embeddings and then use the
(faster) inner-product metric. Chapter 5 develops this relationship and its connection to Euclidean
distance in detail.

```python
import numpy as np

a = np.array([0.2, 0.9, 0.1])     # toy "embedding" of "dog"
b = np.array([0.25, 0.8, 0.05])   # "puppy"
c = np.array([0.9, 0.05, 0.4])    # "invoice"

def cosine(u: np.ndarray, v: np.ndarray) -> float:
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

print(f"dot(a,b)={a @ b:.3f}  dot(a,c)={a @ c:.3f}")
print(f"cos(a,b)={cosine(a, b):.3f}  cos(a,c)={cosine(a, c):.3f}")
print(f"||a||={np.linalg.norm(a):.3f}")
```

Expected output:

```text
dot(a,b)=0.775  dot(a,c)=0.265
cos(a,b)=0.995  cos(a,c)=0.290
||a||=0.927
```

The `@` operator is NumPy's matrix-multiplication operator. For two 1-D arrays it computes the dot
product. "Dog" and "puppy" point in nearly the same direction (cosine 0.995), while "dog" and
"invoice" are far apart (0.290). Real embedding models produce vectors with hundreds of dimensions,
but the arithmetic is identical.

> [!WARNING]
> Cosine similarity values are *not* comparable across embedding models. One model may put
> unrelated sentences at 0.2 and related ones at 0.8; another may compress everything into
> 0.7–0.9. Never hard-code a similarity threshold without calibrating it on your own data for the
> specific model you deploy. Changing the model means recalibrating.

### Matrices as transformations

A matrix $W \in \mathbb{R}^{m \times n}$ is a grid of numbers with $m$ rows and $n$ columns. It is
best understood as a *function* that maps vectors from one space to another: multiplying a vector
$\mathbf{x} \in \mathbb{R}^n$ by $W$ produces $W\mathbf{x} \in \mathbb{R}^m$. A neural-network
**linear layer** is exactly this: it maps an input of dimension $d_{\text{in}}$ to an output of
dimension $d_{\text{out}}$.

Matrix multiplication $C = AB$ is defined when the inner dimensions match:

$$
A \in \mathbb{R}^{m \times k},\; B \in \mathbb{R}^{k \times n} \;\Rightarrow\; C \in \mathbb{R}^{m \times n},
\qquad C_{ij} = \sum_{l=1}^{k} A_{il} B_{lj}
$$

Each entry $C_{ij}$ is the dot product of row $i$ of $A$ with column $j$ of $B$. So a matrix
multiplication is **many dot products computed at once**, which is precisely the operation GPUs
are designed to do quickly. Computing $C$ costs about $2mkn$ floating-point operations (one
multiply and one add per term). You will use this count in Chapter 3 to estimate how long a model
takes to process a prompt.

### Shapes are the type system of deep learning

In deep learning, tensors (multi-dimensional arrays) carry extra leading dimensions for batching.
A batch of $B$ sequences, each with $T$ tokens, each represented by a $d$-dimensional vector, is a
tensor of shape `(B, T, d)`. Matrix multiplication applies to the last two dimensions and treats
the leading dimensions as a batch.

```mermaid
flowchart LR
    X["X: activations<br/>(B, T, d_in)"] -->|"@"| MM(("matmul over<br/>last dim"))
    W["W: weights<br/>(d_in, d_out)"] --> MM
    MM --> Y["Y = X @ W + b<br/>(B, T, d_out)"]
    BIAS["b: bias<br/>(d_out,)<br/>broadcast over B, T"] --> Y
```
*Figure 1.2 — Shape flow through a linear layer. The weight matrix is shared across every token in every sequence.*

The figure captures a fact that surprises many newcomers: the *same* weight matrix $W$ is applied
to every token position and every sequence in the batch. The bias vector `b` has shape `(d_out,)`
and is **broadcast**: NumPy and PyTorch virtually copy it across the batch and token dimensions
without allocating memory. Broadcasting aligns shapes from the right. Dimensions are compatible
when they are equal or when one of them is 1 (or missing).

```python
import numpy as np

rng = np.random.default_rng(0)
B, T, d_in, d_out = 2, 4, 8, 3           # batch, tokens, input dim, output dim
X = rng.normal(size=(B, T, d_in))         # activations
W = rng.normal(size=(d_in, d_out))        # weights, shared by every token
bias = np.zeros(d_out)                    # broadcast over B and T
Y = X @ W + bias
print(X.shape, "@", W.shape, "->", Y.shape)

# Batched matmul: attention scores compare every token with every other token.
Q = rng.normal(size=(B, T, 16))
K = rng.normal(size=(B, T, 16))
scores = Q @ K.transpose(0, 2, 1)         # (B, T, 16) @ (B, 16, T) -> (B, T, T)
print(scores.shape)
```

Expected output:

```text
(2, 4, 8) @ (8, 3) -> (2, 4, 3)
(2, 4, 4)
```

The second computation is a preview of self-attention (Chapter 2). `K.transpose(0, 2, 1)` swaps the
last two axes, turning `(B, T, 16)` into `(B, 16, T)`. The batched product yields a `(B, T, T)`
tensor: for every sequence, a score for every (query token, key token) pair. That $T \times T$
shape is why attention cost grows quadratically with context length.

> [!IMPORTANT]
> **Interview focus:** Be able to trace shapes through a transformer layer out loud, for example
> "input `(B, T, d)`, project to Q, K, V each `(B, T, d)`, split into `h` heads `(B, h, T, d/h)`,
> scores `(B, h, T, T)`, weighted values `(B, h, T, d/h)`, merge heads back to `(B, T, d)`."
> Shape reasoning is the most common "do you really understand this?" probe in LLM interviews.

### Transpose, identity and inverse

The **transpose** $A^\top$ flips a matrix over its diagonal: $(A^\top)_{ij} = A_{ji}$. You use it
constantly, as in $QK^\top$ above. The **identity matrix** $I$ has ones on the diagonal and leaves
vectors unchanged. The **inverse** $A^{-1}$ undoes a transformation ($A^{-1}A = I$). It is central to
classical statistics, but you will almost never compute one in deep learning. Optimization by
gradient descent replaces solving equations in closed form.

### Rank and low-rank structure

The **rank** of a matrix is the number of linearly independent directions it can produce. A
$1024 \times 1024$ matrix can have rank up to 1,024. If it has rank $r$, it can be written exactly
as the product of a $1024 \times r$ matrix and an $r \times 1024$ matrix. When $r$ is small, that
factorized form needs far fewer numbers.

This is the insight behind **LoRA (Low-Rank Adaptation)**, the dominant parameter-efficient
fine-tuning method (Chapter 8). Instead of learning a full update $\Delta W$ to a weight matrix, LoRA
learns two thin matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ with
$\Delta W = BA$. The bet is that the *change* needed to adapt a pre-trained model to a task lives in
a low-dimensional subspace.

### Singular value decomposition (SVD)

Every matrix can be factored as $M = U \Sigma V^\top$, where $U$ and $V$ have orthonormal columns
and $\Sigma$ is a diagonal matrix of non-negative **singular values** sorted from largest to
smallest. The singular values measure how much "energy" each direction carries. Keeping only the
top $r$ singular values gives the *best possible* rank-$r$ approximation of $M$ in the least-squares
sense (the Eckart–Young theorem). That is why truncated SVD is the standard tool for compression,
denoising and dimensionality reduction (PCA is SVD applied to centred data).

```python
import numpy as np

d, k, r = 1024, 1024, 8
full_params = d * k
lora_params = r * (d + k)
print(f"full update: {full_params:,} params; rank-{r} update: {lora_params:,} params "
      f"({100 * lora_params / full_params:.2f}%)")

# A matrix that is secretly rank 4 plus a little noise:
rng = np.random.default_rng(42)
U_true, V_true = rng.normal(size=(256, 4)), rng.normal(size=(4, 256))
M = U_true @ V_true + 0.01 * rng.normal(size=(256, 256))

U, S, Vt = np.linalg.svd(M, full_matrices=False)
for rank in (1, 2, 4, 8):
    M_r = (U[:, :rank] * S[:rank]) @ Vt[:rank]          # keep the top-`rank` components
    rel_err = np.linalg.norm(M - M_r) / np.linalg.norm(M)
    print(f"rank {rank}: relative error {rel_err:.4f}")
```

Expected output:

```text
full update: 1,048,576 params; rank-8 update: 16,384 params (1.56%)
rank 1: relative error 0.8193
rank 2: relative error 0.6143
rank 4: relative error 0.0049
rank 8: relative error 0.0048
```

Two lessons are visible in the output. First, a rank-8 update to a $1024 \times 1024$ matrix needs
only 1.56% of the parameters, which is why LoRA fine-tuning fits on small GPUs. Second, once the
approximation rank reaches the matrix's true rank (4 here), the error collapses to the noise floor,
and adding more rank (8) buys almost nothing. Choosing LoRA's rank is the same trade-off: high
enough to capture the task-specific change, low enough to stay cheap and to resist overfitting.

> [!NOTE]
> `U[:, :rank] * S[:rank]` scales each of the first `rank` columns of `U` by its singular value using
> broadcasting. It is equivalent to `U[:, :rank] @ np.diag(S[:rank])` but avoids building a diagonal
> matrix. Idioms like this matter when matrices have millions of entries.

### Common mistakes

- **Confusing element-wise and matrix multiplication.** In NumPy and PyTorch `*` is element-wise
  and `@` is matrix multiplication. Many silent bugs come from using one for the other when
  broadcasting happens to make the shapes compatible.
- **Accidental broadcasting.** Subtracting a `(B,)` vector from a `(B, d)` matrix fails, but
  subtracting a `(B, 1)` column broadcasts. Subtracting `(d,)` broadcasts across rows, which may not
  be what you intended. Assert shapes in critical code paths.
- **Forgetting to normalize** before using inner-product search with a model that expects cosine
  similarity. Longer vectors then win for the wrong reasons.

---

## 1.3 Probability and Statistics

Language models are probability machines. At every step, an LLM outputs a probability distribution
over its entire vocabulary for the next token. Training makes those distributions assign high
probability to what actually came next. Decoding draws tokens from them. Evaluating an LLM system is
itself a statistical exercise, because you measure it on a finite sample of test cases. This section
covers the probability you need for the first two activities and the statistics you need for the
third.

### Random variables and distributions

A **random variable** is a quantity whose value is uncertain, such as the next token in a sentence.
A **probability distribution** assigns a probability to each possible value. The distribution an LLM
predicts is a **categorical distribution** over a vocabulary of $V$ tokens (often 32,000 to
over 200,000): a vector of $V$ non-negative numbers that sum to 1.

### Conditional probability and the chain rule of probability

The probability of $A$ given that $B$ is known is

$$
P(A \mid B) = \frac{P(A, B)}{P(B)}
$$

Applying this definition repeatedly gives the **chain rule of probability**, which is the
foundation of every autoregressive language model:

$$
P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

The probability of a whole sentence is the product of the probabilities of each token given all
the tokens before it. A GPT-style model learns exactly the factors on the right-hand side,
$P(x_t \mid x_{<t})$. Generating text means sampling one factor at a time. Scoring text means
multiplying them. In practice you add their logarithms, because multiplying hundreds of small
probabilities underflows floating-point arithmetic.

### Bayes' rule and the base-rate trap

Bayes' rule inverts a conditional probability:

$$
P(H \mid E) = \frac{P(E \mid H)\, P(H)}{P(E)}
$$

This matters directly for production guardrails. Suppose a prompt-injection classifier detects 95%
of real attacks (true-positive rate) and wrongly flags 2% of benign requests (false-positive rate),
and suppose 1 in 1,000 requests is actually an attack. What fraction of flagged requests are real
attacks?

$$
P(\text{attack} \mid \text{flag}) = \frac{0.95 \times 0.001}{0.95 \times 0.001 + 0.02 \times 0.999}
= \frac{0.00095}{0.02093} \approx 4.5\%
$$

More than 95% of the alerts are false alarms, even though the classifier sounds accurate. When the
thing you are detecting is rare, the false-positive rate dominates. This is why production systems
use guardrail classifiers to *route* requests (to stricter handling, logging or human review) rather
than to block automatically, and why you must know the base rate before trusting any detector.

> [!IMPORTANT]
> **Interview focus:** Base-rate reasoning appears in questions about content moderation, fraud,
> PII detection and hallucination detectors. If an interviewer quotes a detector's accuracy, ask
> about the base rate and the false-positive rate before drawing conclusions.

### Expectation and variance

The **expectation** (mean) of a random variable is its probability-weighted average,
$\mathbb{E}[X] = \sum_x x\,P(x)$. The **variance** $\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2]$
measures spread, and the standard deviation is its square root. Variance shows up in initialization
(Section 1.6), where weights are scaled so that activation variance stays stable across layers, and
in evaluation, where it determines how much to trust a score.

### Softmax: turning scores into a distribution

Networks produce raw, unbounded scores called **logits**. The softmax function converts a logit
vector $\mathbf{z}$ into a categorical distribution:

$$
\operatorname{softmax}(\mathbf{z})_i = \frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}
$$

where $\tau$ is the **temperature**. Exponentiation makes every output positive and amplifies
differences. Dividing by the sum makes the outputs sum to 1. Temperature rescales the logits before
exponentiation: $\tau < 1$ sharpens the distribution toward the largest logit, and $\tau > 1$
flattens it toward uniform.

```python
import numpy as np

def softmax(z, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / temperature
    z = z - z.max()               # numerical stability: softmax is shift-invariant
    e = np.exp(z)
    return e / e.sum()

logits = np.array([2.0, 1.0, 0.5, -1.0])
for t in (0.5, 1.0, 2.0):
    print(f"T={t}: {np.round(softmax(logits, t), 3)}")
```

Expected output:

```text
T=0.5: [0.842 0.114 0.042 0.002]
T=1.0: [0.609 0.224 0.136 0.03 ]
T=2.0: [0.434 0.263 0.205 0.097]
```

```mermaid
xychart-beta
    title "Softmax of logits [2, 1, 0.5, -1] at T = 0.5, 1.0, 2.0"
    x-axis ["token A", "token B", "token C", "token D"]
    y-axis "probability" 0 --> 1
    line [0.842, 0.114, 0.042, 0.002]
    line [0.609, 0.224, 0.136, 0.030]
    line [0.434, 0.263, 0.205, 0.097]
```
*Figure 1.3 — The same logits under three temperatures. The steepest line is T = 0.5 and the flattest is T = 2.0. Lower temperature concentrates probability on the top token.*

The line `z = z - z.max()` deserves attention. Softmax gives the same result if you add a constant to
every logit, because the constant cancels between numerator and denominator. Subtracting the maximum
makes the largest exponent $e^0 = 1$ and prevents overflow. Without it, a logit of 1,000 would
produce `inf` and the result would be `nan`. Every production softmax implementation does this.

Chapter 3 builds the full family of decoding strategies (greedy, top-k, top-p, min-p) on this function.

### Entropy, cross-entropy and KL divergence

These three quantities from information theory are the vocabulary of training and evaluating
language models.

**Entropy** measures the uncertainty of a distribution $p$:

$$
H(p) = -\sum_i p_i \log p_i
$$

A distribution concentrated on one outcome has entropy 0. A uniform distribution over $V$ outcomes
has the maximum entropy, $\log V$. With the natural logarithm, the unit is *nats*. With $\log_2$ it
is *bits*.

**Cross-entropy** measures how well a model distribution $q$ predicts outcomes that actually follow
distribution $p$:

$$
H(p, q) = -\sum_i p_i \log q_i
$$

In training, $p$ is the one-hot "truth" (the token that actually came next), so cross-entropy
reduces to $-\log q_{\text{correct}}$: the **negative log-likelihood** of the correct token. This is
the loss function of essentially every language model.

**Kullback–Leibler (KL) divergence** measures the extra cost of using $q$ when the truth is $p$:

$$
D_{\mathrm{KL}}(p \,\|\, q) = \sum_i p_i \log \frac{p_i}{q_i} = H(p, q) - H(p) \;\geq\; 0
$$

KL divergence is zero only when $p = q$, and it is not symmetric. It appears in RLHF and DPO
(Chapter 3 and Chapter 8) as a penalty that keeps a fine-tuned model from drifting too far from its
reference model, and in knowledge distillation, where a student model is trained to match a
teacher's distribution.

**Perplexity** is the exponential of the average negative log-likelihood per token:

$$
\operatorname{PPL} = \exp\left(-\frac{1}{T}\sum_{t=1}^{T} \log q(x_t \mid x_{<t})\right)
$$

You can read it as "the model is as uncertain as if it were choosing uniformly among PPL tokens".
Lower is better. Perplexity is only comparable between models that share a tokenizer, because a
different tokenizer changes what a "token" is.

```python
import numpy as np

def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())

def cross_entropy(p_true: np.ndarray, q_model: np.ndarray) -> float:
    return float(-(p_true * np.log(q_model)).sum())

def kl(p: np.ndarray, q: np.ndarray) -> float:
    return cross_entropy(p, q) - entropy(p)

p = np.array([0.7, 0.2, 0.1])   # "true" distribution
q = np.array([0.5, 0.3, 0.2])   # model distribution
print(f"H(p)={entropy(p):.4f} nats, H(p,q)={cross_entropy(p, q):.4f}, KL(p||q)={kl(p, q):.4f}")

# Probabilities a model assigned to the tokens that actually occurred:
token_probs = np.array([0.40, 0.10, 0.85, 0.30, 0.60])
nll = -np.log(token_probs).mean()
print(f"mean NLL={nll:.4f}, perplexity={np.exp(nll):.3f}")
```

Expected output:

```text
H(p)=0.8018 nats, H(p,q)=0.8869, KL(p||q)=0.0851
mean NLL=1.0192, perplexity=2.771
```

Cross-entropy (0.8869) exceeds entropy (0.8018) by exactly the KL divergence (0.0851), as the
identity $H(p,q) = H(p) + D_{\mathrm{KL}}(p\,\|\,q)$ promises. Minimizing cross-entropy during training
is therefore the same as minimizing KL divergence from the data distribution, because $H(p)$ is a
constant the model cannot change. This is also why minimizing cross-entropy is equivalent to
**maximum-likelihood estimation (MLE)**: you choose the parameters that make the observed data
most probable.

> [!IMPORTANT]
> **Interview focus:** "Why is cross-entropy the loss for language models?" A strong answer connects
> three facts: it equals the negative log-likelihood of the correct token; minimizing it is
> maximum-likelihood estimation; and it equals the KL divergence to the data distribution up to a
> constant. Mention perplexity as its exponentiated, more interpretable form.

### Statistics for evaluating LLM systems

This is the part of probability that engineers most often skip and most often need. Every time you
say "the new prompt scores 84% versus 81%", you are making a statistical claim from a finite sample.
Without error bars, you cannot tell an improvement from noise.

**Standard error of a proportion.** If a system answers $n$ evaluation questions and gets a
fraction $\hat{p}$ right, the standard error of that accuracy is approximately

$$
\operatorname{SE} = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}
$$

and a 95% confidence interval is roughly $\hat{p} \pm 1.96\,\operatorname{SE}$. For $\hat{p} = 0.8$
and $n = 200$, $\operatorname{SE} \approx 0.028$, so the interval is about ±5.5 percentage points. A
3-point difference between two prompts measured on 200 questions is *not* evidence of anything on
its own.

**Planning the size of an evaluation set.** Inverting the formula tells you how many test cases you
need for a given precision: $n = 1.96^2\,\hat{p}(1-\hat{p}) / h^2$ for a desired half-width $h$. At
$\hat{p} \approx 0.8$, a ±5-point interval needs about 246 questions and a ±3-point interval about
683.

**The bootstrap.** When a metric is more complex than a proportion (a mean judge score, nDCG, a
latency percentile), the bootstrap estimates its uncertainty without any formula. Resample the test
cases with replacement many times, recompute the metric each time, and take percentiles of the
resulting distribution.

```python
import math
import numpy as np

rng = np.random.default_rng(7)
results = rng.binomial(1, 0.82, size=200)      # 1 = correct answer on that eval question
acc = results.mean()

boot = [rng.choice(results, size=results.size, replace=True).mean() for _ in range(5000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"accuracy={acc:.3f}, 95% CI=({lo:.3f}, {hi:.3f})")

se = math.sqrt(acc * (1 - acc) / results.size)
print(f"normal-approx 95% CI=({acc - 1.96 * se:.3f}, {acc + 1.96 * se:.3f})")
```

Expected output:

```text
accuracy=0.810, 95% CI=(0.750, 0.860)
normal-approx 95% CI=(0.756, 0.864)
```

The bootstrap and the normal approximation agree closely here, and both say the same thing: an
accuracy of 81% on 200 questions is consistent with a true accuracy anywhere from about 75% to 86%.

**Paired comparisons.** When you compare two prompts or models, evaluate both on the *same* test
cases and analyse the per-question differences. Pairing removes the variance caused by some
questions simply being harder than others, so it detects real differences with far fewer examples.
For binary outcomes, McNemar's test looks only at the questions where the two systems disagree. You
can also bootstrap the mean of the per-question differences.

> [!TIP]
> Make error bars a non-negotiable part of every evaluation report you produce. A dashboard row of
> "faithfulness 0.87 (95% CI 0.83–0.90, n=312)" builds trust with stakeholders and stops teams from
> shipping changes that only *look* like improvements. Chapter 12 builds this into an automated
> regression gate.

### Common mistakes

- **Treating LLM eval scores as exact.** Small test sets produce wide intervals. Report $n$ and a
  confidence interval with every number.
- **Comparing unpaired runs.** Evaluating prompt A on one sample and prompt B on another adds
  avoidable noise.
- **Ignoring non-determinism.** Even at temperature 0, hosted LLM outputs can vary between runs.
  For critical decisions, run each test case more than once and measure the variance.
- **Comparing perplexity across tokenizers.** It is only meaningful for models that share a vocabulary.

---

## 1.4 Calculus for Deep Learning

Training a neural network means adjusting millions or billions of parameters so the loss goes down.
Calculus tells you *which direction* to adjust each parameter and *by how much*, given the current
loss. You need four ideas: derivatives, partial derivatives, gradients and the chain rule.

### Derivatives as sensitivity

The derivative $f'(x) = \frac{df}{dx}$ measures how much $f$ changes per unit change in $x$, at a
particular point. Read it as **sensitivity**: if $f'(x) = 3$, nudging $x$ up by a small $\epsilon$
raises $f$ by about $3\epsilon$. A handful of derivatives cover most of deep learning:

| Function | Derivative | Where it appears |
|----------|------------|------------------|
| $x^n$ | $n x^{n-1}$ | Squared-error losses |
| $e^x$ | $e^x$ | Softmax |
| $\ln x$ | $1/x$ | Log-likelihood, cross-entropy |
| $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ | Logistic regression, gates in LSTMs |
| $\tanh(x)$ | $1 - \tanh^2(x)$ | RNNs, older activations |
| $\operatorname{ReLU}(x) = \max(0, x)$ | $1$ if $x > 0$, else $0$ | Hidden layers |

### Partial derivatives and the gradient

A loss depends on many parameters at once. The **partial derivative** $\frac{\partial L}{\partial w_i}$
measures sensitivity to one parameter while holding the others fixed. Collecting all partial
derivatives into a vector gives the **gradient**:

$$
\nabla_{\mathbf{w}} L = \left[\frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial w_2}, \dots, \frac{\partial L}{\partial w_n}\right]
$$

The gradient points in the direction of steepest *increase* of the loss. Gradient descent therefore
steps in the opposite direction: $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}} L$,
where $\eta$ is the learning rate. The gradient always has the same shape as the parameters it
describes. A `(4096, 4096)` weight matrix has a `(4096, 4096)` gradient.

### The chain rule

Neural networks are long compositions of simple functions. The chain rule tells you how to
differentiate a composition: if $y = f(u)$ and $u = g(x)$, then

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
$$

Sensitivities multiply along a path. If $x$ influences $y$ through several paths, you sum the
contributions of each path. Backpropagation is nothing more than the chain rule, applied
systematically from the loss backward through every operation in the network, with each
intermediate result reused rather than recomputed.

### Computational graphs

A **computational graph** records how a value was computed from its inputs. Each node is an
operation, and each edge carries a value forward and a gradient backward.

```mermaid
flowchart LR
    x1(["x1 = 2.0"]) --> m1["* (w1·x1)"]
    w1(["w1 = -0.5"]) --> m1
    x2(["x2 = -1.0"]) --> m2["* (w2·x2)"]
    w2(["w2 = 1.5"]) --> m2
    m1 --> s["+ (sum)"]
    m2 --> s
    b(["b = 0.8"]) --> s
    s --> t["tanh"]
    t --> y(["y = -0.9354"])
```
*Figure 1.4 — Computational graph of a single neuron y = tanh(w1·x1 + w2·x2 + b). The forward pass flows left to right; gradients flow right to left.*

In the forward pass, values flow left to right: $w_1 x_1 = -1.0$, $w_2 x_2 = -1.5$, the sum is
$-2.5 + 0.8 = -1.7$, and $y = \tanh(-1.7) \approx -0.9354$. In the backward pass, gradients flow
right to left. Start with $\frac{\partial y}{\partial y} = 1$. The tanh node multiplies by its local
derivative $1 - \tanh^2(-1.7) \approx 0.125$. The sum node passes that gradient unchanged to each of
its inputs, because the local derivative of addition is 1. Each multiplication node multiplies by
the *other* input: $\frac{\partial y}{\partial w_1} = 0.125 \times x_1 = 0.25$. You will implement
exactly this mechanism in Section 1.7.

### Jacobians and why backpropagation is efficient

When a function maps a vector to a vector, its derivative is a matrix called the **Jacobian**, with
entry $(i, j)$ equal to $\frac{\partial y_i}{\partial x_j}$. Writing these out explicitly would be
hopeless: for a layer mapping 4,096 inputs to 4,096 outputs, the Jacobian has nearly 17 million
entries per example. Automatic differentiation never builds it. **Reverse-mode** differentiation
(backpropagation) instead computes *vector–Jacobian products*: it carries one gradient vector
backward and multiplies it by each local Jacobian implicitly. Because the loss is a single scalar,
one backward pass yields the gradient with respect to *every* parameter at a cost that is a small
constant multiple of the forward pass. This asymmetry, one output and billions of inputs, is why
reverse mode is the only practical choice for training neural networks.

### The most important gradient in deep learning

For a softmax followed by cross-entropy loss with a one-hot target $\mathbf{y}$, the gradient of the
loss with respect to the logits is strikingly simple:

$$
\frac{\partial L}{\partial \mathbf{z}} = \operatorname{softmax}(\mathbf{z}) - \mathbf{y} = \mathbf{p} - \mathbf{y}
$$

The gradient is "what the model predicted minus what was true". If the model put probability 0.7 on
the correct token, the gradient for that logit is $0.7 - 1 = -0.3$, so gradient descent pushes it up.
Each wrong token's logit gets a gradient equal to its predicted probability, so those are pushed
down. This clean form is also why frameworks provide a fused `cross_entropy(logits, target)` that
takes raw logits. It is more numerically stable than computing softmax and log separately.

### Checking gradients numerically

You can verify any analytic gradient with **finite differences**:
$\frac{\partial f}{\partial w_i} \approx \frac{f(\mathbf{w} + \epsilon \mathbf{e}_i) - f(\mathbf{w} - \epsilon \mathbf{e}_i)}{2\epsilon}$.
The central difference has error proportional to $\epsilon^2$, which makes it far more accurate
than the one-sided version.

```python
import numpy as np

X_IN, Y_TRUE = np.array([1.5, -2.0]), 0.5

def loss(w: np.ndarray) -> float:
    """Squared error of a tiny linear model: L(w) = (w·x - y)^2."""
    return float((w @ X_IN - Y_TRUE) ** 2)

def analytic_grad(w: np.ndarray) -> np.ndarray:
    return 2 * (w @ X_IN - Y_TRUE) * X_IN          # chain rule: 2(w·x - y) * x

def numerical_grad(f, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    g = np.zeros_like(w)
    for i in range(w.size):
        e = np.zeros_like(w)
        e[i] = eps
        g[i] = (f(w + e) - f(w - e)) / (2 * eps)   # central difference
    return g

w = np.array([0.3, 0.7])
print("analytic :", analytic_grad(w))
print("numerical:", numerical_grad(loss, w))
```

Expected output:

```text
analytic : [-4.35  5.8 ]
numerical: [-4.35  5.8 ]
```

Gradient checking is how the authors of autograd libraries test every operation. You will use it
when you implement custom layers, such as the LoRA layer in Chapter 8.

### Vanishing and exploding gradients

Because the chain rule *multiplies* local derivatives, gradients through deep stacks of layers can
shrink toward zero (vanishing) or grow without bound (exploding). The sigmoid's derivative never
exceeds 0.25, so twenty stacked sigmoids can scale a gradient by as little as $0.25^{20} \approx 10^{-12}$.
Modern architectures fight this with ReLU-family activations, careful initialization, normalization
layers, and above all **residual connections**, which give gradients a path that skips each layer.
Chapter 2 shows how these problems doomed long-range learning in recurrent networks and how the
transformer's design avoids them.

---

## 1.5 Machine Learning Fundamentals

### Learning paradigms

| Paradigm | What it learns from | Classic examples | Role in GenAI |
|----------|---------------------|------------------|---------------|
| **Supervised** | Inputs paired with labels | Spam filters, image classifiers | Fine-tuning on (prompt, response) pairs; classifiers and rerankers |
| **Unsupervised** | Inputs only, finding structure | Clustering, PCA | Clustering user queries, topic discovery, IVF vector indexes |
| **Self-supervised** | Labels derived from the data itself | Masked-word prediction, next-token prediction | **How every LLM is pretrained** |
| **Reinforcement learning** | Rewards from an environment | Game playing | RLHF, RL for reasoning models (Chapter 3) |

Self-supervised learning deserves emphasis because it is the reason LLMs exist. Labelled data is
expensive, but raw text is abundant. Next-token prediction turns any text into a supervised problem
for free: the input is the first $t$ tokens and the label is token $t+1$. A trillion tokens of text
becomes a trillion training examples. Everything an LLM "knows" is a by-product of getting better at
this one objective.

### Generalization: train, validation and test

The goal of learning is not to fit the training data. It is to perform well on data the model has
never seen. The standard discipline is to split data three ways:

- **Training set**: used to fit parameters.
- **Validation set**: used to choose hyperparameters and decide when to stop.
- **Test set**: touched once, at the end, to estimate real-world performance.

**Data leakage**, where information from the test set influences training, is the most common way to
fool yourself. In GenAI it takes new forms. Benchmark questions may appear in a model's pretraining
data (*contamination*, Chapter 3). Few-shot examples in a prompt may be copied from the eval set. A
fine-tuning dataset may contain near-duplicates of test items. Deduplicate across splits, and keep a
held-out set that nobody tunes against.

### Bias, variance, overfitting and regularization

A model **underfits** (high bias) when it is too simple to capture the pattern, and **overfits**
(high variance) when it memorizes noise in the training data. The symptoms are diagnostic: training
and validation loss both high means underfitting; training loss low but validation loss rising
means overfitting.

**Regularization** techniques push models toward simpler solutions:

- **Weight decay (L2 regularization)** penalizes large weights. In modern optimizers it is applied
  in a "decoupled" form (AdamW, Section 1.8).
- **Dropout** randomly zeroes activations during training so the network cannot rely on any single unit.
- **Early stopping** halts training when validation loss stops improving.
- **More and more diverse data** is the most effective regularizer of all.

> [!NOTE]
> Very large neural networks complicate the classical picture. Models with far more parameters than
> training examples often generalize *better* as they grow, a phenomenon studied under the name
> "double descent". For practical fine-tuning, the classical intuition still holds: a small
> dataset with many epochs overfits, so watch validation loss.

### Evaluation metrics for classification

LLM systems are full of classifiers: intent routers, guardrails, relevance judges, PII detectors. You
must choose metrics carefully.

| Metric | Formula | Use when |
|--------|---------|----------|
| Accuracy | (TP + TN) / all | Classes are balanced and errors cost the same |
| Precision | TP / (TP + FP) | False positives are expensive (blocking legitimate users) |
| Recall | TP / (TP + FN) | False negatives are expensive (missing a leaked secret) |
| F1 | $2PR / (P + R)$ | You need one number balancing precision and recall |
| ROC-AUC | Area under TPR-vs-FPR curve | Comparing rankers independently of the threshold |
| PR-AUC | Area under precision–recall curve | Positives are rare (most guardrail problems) |

**Calibration** is a separate property: a model is calibrated if, among the cases where it says
"80% confident", it is right about 80% of the time. Calibrated scores let you set thresholds that mean
something. LLM verbal confidence ("I am 90% sure") is generally poorly calibrated. Token
log-probabilities are better but still imperfect (Chapter 3).

### A classifier from scratch: logistic regression

Logistic regression is the simplest model that contains every idea of deep learning: a linear
function, a nonlinearity, a probabilistic output, a cross-entropy loss and gradient descent.

```python
import numpy as np

rng = np.random.default_rng(1)
n = 400
X0 = rng.normal(loc=[-1, -1], scale=1.0, size=(n // 2, 2))     # class 0 cluster
X1 = rng.normal(loc=[1, 1], scale=1.0, size=(n // 2, 2))       # class 1 cluster
X = np.vstack([X0, X1])
y = np.array([0] * (n // 2) + [1] * (n // 2))
idx = rng.permutation(n)
X, y = X[idx], y[idx]
X_train, X_test, y_train, y_test = X[:300], X[300:], y[:300], y[300:]

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))

w, b, lr = np.zeros(2), 0.0, 0.1
for step in range(500):
    p = sigmoid(X_train @ w + b)                        # predicted P(class = 1)
    grad_w = X_train.T @ (p - y_train) / len(y_train)   # gradient of mean binary cross-entropy
    grad_b = (p - y_train).mean()
    w -= lr * grad_w
    b -= lr * grad_b

pred = (sigmoid(X_test @ w + b) >= 0.5).astype(int)
tp = ((pred == 1) & (y_test == 1)).sum()
fp = ((pred == 1) & (y_test == 0)).sum()
fn = ((pred == 0) & (y_test == 1)).sum()
precision, recall = tp / (tp + fp), tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print(f"w={np.round(w, 3)}, b={b:.3f}")
print(f"accuracy={(pred == y_test).mean():.3f} precision={precision:.3f} "
      f"recall={recall:.3f} f1={f1:.3f}")
```

Expected output:

```text
w=[2.277 1.92 ], b=0.576
accuracy=0.930 precision=0.938 recall=0.918 f1=0.928
```

Notice the gradient `X_train.T @ (p - y_train)`. It is the same "prediction minus truth" pattern as
the softmax–cross-entropy gradient in Section 1.4, here for the two-class case. The learned weights
are both positive, matching the data: class 1 sits up and to the right. The model scores 93% accuracy
on held-out data, with precision and recall in balance because the classes are balanced.

### Unsupervised workhorses: k-means and PCA

**k-means clustering** partitions vectors into $k$ groups by alternating two steps: assign each
point to its nearest centroid, then move each centroid to the mean of its assigned points. It looks
like a textbook curiosity, but it is the core of the **IVF (inverted file) index** used by FAISS and
many vector databases (Chapter 5). It is also a practical analytics tool: clustering the embeddings
of thousands of user queries reveals what people actually ask your assistant.

**Principal component analysis (PCA)** finds the directions of greatest variance in data. It is SVD
applied to centred data. Engineers use it to project embeddings to 2-D for visualization and to
reduce dimensionality before storage.

> [!TIP]
> One of the highest-leverage analyses you can run on a production assistant is: embed a month of
> user queries, cluster them with k-means, and label each cluster by reading a few examples. The
> clusters tell you which intents are common, which are failing, and where to invest in retrieval
> or tools. It takes an afternoon and routinely changes roadmaps.

---

## 1.6 Neural Networks from First Principles

### The artificial neuron and the layer

A neuron computes a weighted sum of its inputs, adds a bias and applies a nonlinear **activation
function**: $y = \phi(\mathbf{w} \cdot \mathbf{x} + b)$. A **layer** is many neurons reading the
same input, which is exactly a matrix multiplication followed by an element-wise nonlinearity:
$\mathbf{h} = \phi(\mathbf{x} W + \mathbf{b})$. A **multilayer perceptron (MLP)** stacks such layers.

```mermaid
flowchart LR
    IN["Input x<br/>(B, 10)"] --> L1["Linear W1: 10→32<br/>+ GELU"]
    L1 --> H["Hidden h<br/>(B, 32)"]
    H --> L2["Linear W2: 32→3"]
    L2 --> LOG["Logits<br/>(B, 3)"]
    LOG --> SM["Softmax"]
    SM --> P["Class probabilities<br/>(B, 3), rows sum to 1"]
```
*Figure 1.5 — A two-layer MLP classifier with the tensor shape at every stage.*

The data flow is the same one you will see inside every transformer block. The input of shape
`(B, 10)` is projected to a wider hidden representation `(B, 32)`. A nonlinearity is applied
element-wise. A second projection maps to one logit per class `(B, 3)`, and softmax converts logits
into probabilities. In a transformer, the "MLP" or feed-forward sublayer does exactly this to every
token: expand from $d$ to roughly $4d$, apply a nonlinearity, project back to $d$.

### Why nonlinearity is essential

Without activation functions, stacking layers is pointless. Two linear layers collapse into one:
$(\mathbf{x}W_1)W_2 = \mathbf{x}(W_1 W_2)$, and $W_1W_2$ is just another matrix. Nonlinearities let
each layer bend the representation, so a deep network can carve out arbitrarily complex decision
boundaries. The **universal approximation theorem** states that a single wide-enough hidden layer
can approximate any continuous function on a bounded domain. Depth matters in practice because deep
networks represent many functions *exponentially more efficiently* than shallow ones, by composing
simple features into complex ones.

### Activation functions you will meet

| Activation | Formula | Notes |
|------------|---------|-------|
| Sigmoid | $\frac{1}{1+e^{-x}}$ | Squashes to (0, 1). Used for gates and binary outputs; saturates, causing vanishing gradients in deep stacks |
| Tanh | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | Zero-centred version of sigmoid; used in RNNs |
| ReLU | $\max(0, x)$ | Cheap, non-saturating for $x>0$; neurons can "die" if stuck at negative inputs |
| GELU | $x\,\Phi(x)$ | Smooth ReLU-like curve; the standard in BERT and GPT-2/3 |
| SiLU / Swish | $x\,\sigma(x)$ | Smooth and self-gated |
| SwiGLU | $(\mathbf{x}W) \odot \operatorname{SiLU}(\mathbf{x}V)$ | A *gated* feed-forward unit with an extra weight matrix; used in Llama-family and many modern LLMs (Chapter 3) |

Here $\Phi$ is the standard normal cumulative distribution function and $\odot$ is element-wise
multiplication.

### Initialization: keeping signals alive

If initial weights are too large, activations and gradients explode as they pass through layers. If
they are too small, they vanish. The fix is to choose the weight variance so that the variance of
activations stays roughly constant from layer to layer. **Xavier (Glorot)** initialization uses
$\operatorname{Var}(w) = \frac{2}{n_\text{in} + n_\text{out}}$ for tanh-like activations. **He**
initialization uses $\operatorname{Var}(w) = \frac{2}{n_\text{in}}$ for ReLU-family activations, whose
zeroed half halves the variance. Transformers add a further refinement: the output projections of
residual branches are often scaled down by a factor that depends on depth (GPT-2 used
$1/\sqrt{N}$ for $N$ residual layers), so that adding dozens of residual branches does not inflate
the residual stream at initialization.

### Implementation: a forward pass in NumPy

```python
import numpy as np

def gelu(x: np.ndarray) -> np.ndarray:
    # tanh approximation of GELU used by GPT-2
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

rng = np.random.default_rng(0)
B, d_in, d_hidden, n_classes = 4, 10, 32, 3
X = rng.normal(size=(B, d_in))
W1 = rng.normal(scale=np.sqrt(2 / d_in), size=(d_in, d_hidden))          # He initialization
b1 = np.zeros(d_hidden)
W2 = rng.normal(scale=np.sqrt(2 / d_hidden), size=(d_hidden, n_classes))
b2 = np.zeros(n_classes)

H = gelu(X @ W1 + b1)             # (4, 10) @ (10, 32) -> (4, 32)
logits = H @ W2 + b2              # (4, 32) @ (32, 3)  -> (4, 3)
probs = np.exp(logits - logits.max(axis=1, keepdims=True))
probs /= probs.sum(axis=1, keepdims=True)
print(H.shape, logits.shape, probs.sum(axis=1))
print(np.round(probs, 3))
```

Expected output:

```text
(4, 32) (4, 3) [1. 1. 1. 1.]
[[0.352 0.021 0.627]
 [0.024 0.954 0.022]
 [0.075 0.899 0.026]
 [0.016 0.968 0.016]]
```

The network is untrained, so these probabilities are meaningless. They are confident only because
random weights happen to produce large logits. The mechanics are what matter: every row of the
probability matrix sums to 1, and the softmax is taken along `axis=1`, the class dimension. Taking
softmax over the wrong axis (normalizing across the batch) is a classic bug that still produces
valid-looking numbers.

### Counting parameters

A linear layer from $d_\text{in}$ to $d_\text{out}$ has $d_\text{in} \times d_\text{out}$ weights
plus $d_\text{out}$ biases. The MLP `2 → 64 → 64 → 2` used in Section 1.7 has
$2 \cdot 64 + 64 + 64 \cdot 64 + 64 + 64 \cdot 2 + 2 = 4{,}482$ parameters. The same arithmetic scales to
LLMs. A transformer feed-forward block with $d = 4096$ and a $4\times$ expansion to 16,384 has two
matrices of $4096 \times 16384$, about **134 million parameters per layer**, and a 32-layer model has
32 of them. Chapter 3 turns this into a general formula for a model's parameter count, memory
footprint and compute cost.

---

## 1.7 Gradient Descent and Backpropagation

### The training loop

Training is the repetition of five steps until the model stops improving:

```mermaid
flowchart TD
    A["Sample a mini-batch<br/>(inputs, targets)"] --> B["Forward pass<br/>compute predictions"]
    B --> C["Compute loss<br/>e.g. cross-entropy"]
    C --> D["Backward pass<br/>gradients via chain rule"]
    D --> E["Optimizer step<br/>update weights"]
    E --> F{"Evaluation<br/>interval?"}
    F -- "no" --> A
    F -- "yes" --> G["Evaluate on validation set<br/>log metrics, checkpoint best model"]
    G --> H{"Converged or<br/>budget spent?"}
    H -- "no" --> A
    H -- "yes" --> I["Restore best checkpoint<br/>final test evaluation"]
```
*Figure 1.6 — The training loop. Fine-tuning an LLM in Chapter 8 follows exactly this structure, just with a larger model and a library managing the details.*

The forward pass turns inputs into predictions. The loss measures how wrong they are. The backward
pass computes the gradient of the loss with respect to every parameter. The optimizer turns
gradients into updates. Periodic evaluation on held-out data tells you whether the model is
generalizing or memorizing, and keeping the best checkpoint protects you from the late-training
degradation you will see in the example below.

### Gradient descent and its stochastic variants

Plain **gradient descent** computes the gradient over the entire dataset before each update, which
is accurate but far too slow for large datasets. **Stochastic gradient descent (SGD)** estimates the
gradient from a small random **mini-batch**. The estimate is noisy, but updates are cheap and
frequent, mini-batches map perfectly onto GPU parallelism, and the noise even helps the optimizer
escape poor regions of the loss landscape.

The **learning rate** $\eta$ is the single most important hyperparameter. Too large, and the loss
oscillates or diverges to `nan`. Too small, and training crawls or stalls. The rest of this
section and Section 1.8 are largely about choosing and scheduling it well.

### Backpropagation, step by step

Backpropagation computes all gradients in one backward sweep:

1. **Forward pass.** Compute every intermediate value and remember how each was produced (the
   computational graph from Section 1.4).
2. **Seed.** Set $\frac{\partial L}{\partial L} = 1$.
3. **Reverse topological order.** Visit nodes from the loss back to the inputs. At each node,
   multiply the incoming gradient by the node's *local* derivative and pass the result to each parent.
4. **Accumulate.** If a value feeds several downstream operations, its gradient is the *sum* of the
   gradients arriving along each path.

Each operation only needs to know its own local derivative. This modularity is what lets PyTorch
support thousands of operations: each one registers a forward function and a backward function.

### Simple implementation: an autograd engine in 60 lines

The following `Value` class is a scalar automatic-differentiation engine in the spirit of Andrej
Karpathy's micrograd. Building one is the best way to make backpropagation concrete.

```python
import math

class Value:
    """A scalar that remembers how it was computed, so it can backpropagate."""

    def __init__(self, data: float, parents: tuple["Value", ...] = (), op: str = ""):
        self.data, self.grad = float(data), 0.0
        self._parents, self._op = parents, op
        self._backward = lambda: None          # set by the operation that creates this node

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad              # d(a+b)/da = 1
            other.grad += out.grad             # d(a+b)/db = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad     # d(a*b)/da = b
            other.grad += self.data * out.grad     # d(a*b)/db = a
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t * t) * out.grad    # d tanh(x)/dx = 1 - tanh(x)^2
        out._backward = _backward
        return out

    def backward(self):
        # Topological sort: a node's gradient must be complete before it propagates further.
        order, seen = [], set()
        def build(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    build(p)
                order.append(v)
        build(self)
        self.grad = 1.0                            # dL/dL = 1
        for v in reversed(order):
            v._backward()

    __radd__ = __add__
    __rmul__ = __mul__

# A single neuron: y = tanh(w1*x1 + w2*x2 + b)
x1, x2 = Value(2.0), Value(-1.0)
w1, w2, b = Value(-0.5), Value(1.5), Value(0.8)
y = (w1 * x1 + w2 * x2 + b).tanh()
y.backward()
print(f"y={y.data:.4f}  dy/dw1={w1.grad:.4f}  dy/dw2={w2.grad:.4f}  dy/db={b.grad:.4f}")
```

Expected output:

```text
y=-0.9354  dy/dw1=0.2500  dy/dw2=-0.1250  dy/db=0.1250
```

These are the numbers we derived by hand from Figure 1.4. A few lines deserve explanation:

- **`self.grad += ...` rather than `=`.** A value can be used by several operations, as `x` is in
  `x * x`. Each use contributes a gradient, and the chain rule says to add them. Using `=` would
  silently keep only the last contribution, a bug that gives plausible but wrong gradients.
- **Closures.** Each `_backward` function captures `self`, `other` and `out` from the scope that
  created it, so the graph carries its own differentiation logic.
- **Topological sort.** `build` performs a depth-first traversal that appends a node only after all
  its parents. Reversing that order guarantees that, when a node propagates its gradient, every
  downstream contribution to that gradient has already arrived.

### Production-grade: PyTorch autograd

PyTorch does the same thing for tensors, with GPU kernels and thousands of operations:

```python
import torch

x = torch.tensor([2.0, -1.0])
w = torch.tensor([-0.5, 1.5], requires_grad=True)     # track gradients for w and b
b = torch.tensor(0.8, requires_grad=True)
y = torch.tanh(w @ x + b)
y.backward()
print(f"y={y.item():.4f}  dy/dw={[round(g, 4) for g in w.grad.tolist()]}  dy/db={b.grad.item():.4f}")
```

Expected output:

```text
y=-0.9354  dy/dw=[0.25, -0.125]  dy/db=0.1250
```

The results match the hand-built engine exactly. Now a complete, correct training loop. It trains a
small MLP on a two-class "moons" dataset, which runs in seconds on a CPU:

```python
import torch
from torch import nn
from sklearn.datasets import make_moons

torch.manual_seed(0)
X, y = make_moons(n_samples=2000, noise=0.2, random_state=0)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y)                                   # class indices (int64), as CrossEntropyLoss expects
X_train, y_train, X_val, y_val = X[:1600], y[:1600], X[1600:], y[1600:]

model = nn.Sequential(
    nn.Linear(2, 64), nn.GELU(),
    nn.Linear(64, 64), nn.GELU(),
    nn.Linear(64, 2),                                 # raw logits: no softmax here
)
opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()                       # applies log-softmax internally

for epoch in range(1, 201):
    model.train()                                     # enable training-mode behaviour (dropout etc.)
    perm = torch.randperm(len(X_train))               # reshuffle every epoch
    for i in range(0, len(X_train), 64):
        idx = perm[i:i + 64]
        logits = model(X_train[idx])
        loss = loss_fn(logits, y_train[idx])
        opt.zero_grad(set_to_none=True)               # clear gradients from the previous step
        loss.backward()                               # backpropagate
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()                                    # apply the AdamW update
    if epoch % 50 == 0:
        model.eval()                                  # evaluation-mode behaviour
        with torch.no_grad():                         # no graph construction during evaluation
            val_logits = model(X_val)
            val_loss = loss_fn(val_logits, y_val).item()
            val_acc = (val_logits.argmax(dim=1) == y_val).float().mean().item()
        print(f"epoch {epoch:3d}  train_loss={loss.item():.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")
```

Expected output (CPU; exact digits can differ slightly across PyTorch versions and hardware):

```text
epoch  50  train_loss=0.0866  val_loss=0.0937  val_acc=0.967
epoch 100  train_loss=0.0331  val_loss=0.0916  val_acc=0.970
epoch 150  train_loss=0.0797  val_loss=0.0945  val_acc=0.970
epoch 200  train_loss=0.0719  val_loss=0.1089  val_acc=0.967
```

Read the output critically, because it contains a lesson. The `train_loss` column is the loss of the
*last mini-batch* only, so it jumps around. Do not over-interpret single-batch losses. Validation
accuracy plateaus at about 97% by epoch 50, but **validation loss reaches its minimum around
epoch 100 and then climbs**. The model is becoming over-confident on the points it gets wrong, an
early symptom of overfitting that accuracy alone hides. In a real project you would checkpoint the
model whenever validation loss improves and restore the best checkpoint at the end. That habit
carries directly into LLM fine-tuning.

### Common mistakes

> [!WARNING]
> These bugs rarely raise errors. They produce models that train *worse*, so they survive into production:
>
> - **Forgetting `zero_grad()`.** PyTorch accumulates gradients across `backward()` calls by design
>   (useful for gradient accumulation). Forget to clear them and each step uses the sum of all past gradients.
> - **Applying softmax before `CrossEntropyLoss`.** The loss expects raw logits and applies log-softmax
>   itself. Softmaxing twice squashes gradients and slows learning dramatically.
> - **Forgetting `model.eval()` and `torch.no_grad()` for evaluation.** Dropout stays active (noisy
>   metrics), and autograd builds graphs you never use (wasted memory).
> - **Wrong target dtype or shape.** `CrossEntropyLoss` wants class indices of dtype `int64` with
>   shape `(B,)`, not one-hot floats with shape `(B, C)`, unless you deliberately pass probabilities.
> - **Early-stopping on the test set.** Selecting checkpoints by test performance leaks test
>   information into model selection. Use the validation set.

### Production considerations

- **Reproducibility.** Seed Python, NumPy and PyTorch, and log library versions, the data snapshot
  and the configuration with every run.
- **Checkpointing.** Save model *and optimizer* state, so interrupted runs can resume. Cloud GPUs are
  often pre-emptible.
- **Experiment tracking.** Log losses, learning rate and gradient norms to MLflow or Weights & Biases.
  A rising gradient norm is often the first warning of divergence.
- **Scale-up path.** The same loop extends to mixed precision (Section 1.8), gradient accumulation,
  and multi-GPU data parallelism (DDP/FSDP, Chapter 8).

---

## 1.8 Loss Functions and Optimizers

### Loss functions

| Loss | Formula (per example) | Typical use |
|------|----------------------|-------------|
| Mean squared error | $(y - \hat{y})^2$ | Regression, distillation of continuous outputs |
| Mean absolute error / Huber | $\lvert y - \hat{y}\rvert$ or a smooth blend | Regression robust to outliers |
| Binary cross-entropy | $-[y\log\hat{p} + (1-y)\log(1-\hat{p})]$ | Binary classifiers, multi-label tagging |
| Cross-entropy | $-\log \hat{p}_{y}$ | Multi-class classification; **language-model training** |
| Contrastive (InfoNCE) | Section 1.9 | Training embedding models and CLIP-style models |
| Margin ranking | $\max(0, m - s^+ + s^-)$ | Learning-to-rank, rerankers |
| KL divergence | $\sum p \log(p/q)$ | Knowledge distillation, RLHF/DPO regularization |

**Label smoothing** replaces one-hot targets with a mix such as 0.9 for the correct class and the
remaining 0.1 spread over the others. It discourages over-confident logits and often improves
calibration. It was used in the original transformer paper.

### Optimizers: from SGD to AdamW

**SGD** updates each parameter by the negative gradient scaled by the learning rate:
$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\,\mathbf{g}_t$. Its weakness shows up in loss landscapes that
are steep in some directions and shallow in others, which are common in deep networks. The learning
rate must be small enough not to overshoot along the steep directions, so progress along the
shallow directions crawls.

**Momentum** keeps a running velocity, $\mathbf{v}_{t+1} = \beta\mathbf{v}_t + \mathbf{g}_t$ and
$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\mathbf{v}_{t+1}$. Gradient components that point consistently
in the same direction accumulate speed, while oscillating components cancel out.

**RMSProp** divides each parameter's update by a running root-mean-square of its recent gradients,
giving every parameter its own effective learning rate.

**Adam** combines both ideas. It tracks a first moment $\mathbf{m}$ (momentum) and a second moment
$\mathbf{v}$ (squared gradients), corrects their bias toward zero in early steps, and updates

$$
\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon},
\qquad \hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}
$$

**AdamW** fixes how Adam handles weight decay. Adding an L2 penalty to the loss means the decay
term passes through Adam's adaptive scaling, so parameters with large historical gradients get
*less* regularization. AdamW instead applies weight decay directly to the weights, decoupled from
the gradient-based update: $\mathbf{w} \leftarrow \mathbf{w} - \eta(\hat{\mathbf{m}}/(\sqrt{\hat{\mathbf{v}}}+\epsilon) + \lambda\mathbf{w})$.
AdamW is the default optimizer for training and fine-tuning transformers.

```python
import numpy as np

def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
    # An elongated bowl: steep in w0, shallow in w1 (condition number 100).
    A = np.array([10.0, 0.1])
    return 0.5 * float((A * w**2).sum()), A * w

def run(optimizer, steps: int = 200, lr: float = 0.05) -> float:
    w, state = np.array([1.0, 1.0]), {}
    for t in range(1, steps + 1):
        _, g = loss_and_grad(w)
        w = optimizer(w, g, state, t, lr)
    return loss_and_grad(w)[0]

def sgd(w, g, s, t, lr):
    return w - lr * g

def momentum(w, g, s, t, lr, beta=0.9):
    s["v"] = beta * s.get("v", 0) + g
    return w - lr * s["v"]

def adam(w, g, s, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
    s["v"] = b2 * s.get("v", 0) + (1 - b2) * g * g
    m_hat, v_hat = s["m"] / (1 - b1**t), s["v"] / (1 - b2**t)     # bias correction
    return w - lr * m_hat / (np.sqrt(v_hat) + eps)

for name, opt in [("SGD", sgd), ("Momentum", momentum), ("Adam", adam)]:
    print(f"{name:9s} final loss after 200 steps: {run(opt):.2e}")
```

Expected output:

```text
SGD       final loss after 200 steps: 6.73e-03
Momentum  final loss after 200 steps: 1.84e-09
Adam      final loss after 200 steps: 4.09e-09
```

The result follows from the arithmetic. With learning rate 0.05, SGD shrinks the steep coordinate by
a factor of $1 - 0.05 \times 10 = 0.5$ per step (fast), but the shallow coordinate by only
$1 - 0.05 \times 0.1 = 0.995$ per step. After 200 steps the shallow coordinate is still at
$0.995^{200} \approx 0.37$, leaving a loss of $0.5 \times 0.1 \times 0.37^2 \approx 6.7 \times 10^{-3}$.
Momentum accumulates speed along the shallow but consistent direction. Adam divides each coordinate's
step by its own gradient scale, so both coordinates make progress at the same rate. Both drive the
loss six orders of magnitude lower than SGD with the same budget.

> [!NOTE]
> **Optimizer memory matters for fine-tuning.** Adam stores two extra numbers per parameter.
> Mixed-precision training with Adam is commonly budgeted at **16 bytes per parameter**: 2 for bf16
> weights, 2 for bf16 gradients, 4 for an fp32 master copy of the weights, and 4 + 4 for the fp32
> first and second moments. A 7B-parameter model therefore needs about 112 GB *before* counting
> activations, more than any single consumer GPU. This arithmetic is the reason parameter-efficient
> methods such as LoRA exist (Chapter 8).

### Learning-rate schedules

Two schedule components appear in nearly every transformer training recipe:

- **Warmup.** Linearly increase the learning rate from near zero over the first few hundred or
  thousand steps. Early in training, Adam's second-moment estimates are based on very few gradients
  and are unreliable, and randomly initialized (or newly attached) weights produce large, erratic
  gradients. Warmup prevents a few bad early steps from destabilizing the run.
- **Decay.** Reduce the learning rate over training, most commonly with a cosine curve down to a
  small fraction of the peak. Large steps help early exploration. Small steps let the model settle
  into a good minimum.

As a starting point, LoRA fine-tuning commonly uses peak learning rates on the order of $10^{-4}$,
and full fine-tuning rates around $10^{-5}$. Chapter 8 discusses how to tune these properly.

### Gradient clipping, batch size and accumulation

**Gradient clipping** rescales the gradient vector whenever its global norm exceeds a threshold
(1.0 is a common default). It is a cheap insurance policy against the occasional exploding batch.

**Batch size** trades gradient noise against memory. When the batch you want does not fit in GPU
memory, **gradient accumulation** runs several micro-batches, sums their gradients (that is, it
deliberately skips `zero_grad()` between them), and then takes one optimizer step. The effective
batch size is

$$
\text{effective batch} = \text{micro-batch size} \times \text{accumulation steps} \times \text{number of devices}
$$

### Mixed precision

Training in 32-bit floats is accurate but slow and memory-hungry. Modern training uses 16-bit
formats for most computation:

| Format | Sign / exponent / mantissa bits | Approximate max value | Notes |
|--------|------------------------------|----------------------|-------|
| FP32 | 1 / 8 / 23 | $3.4 \times 10^{38}$ | Full precision; master weights, optimizer states |
| FP16 | 1 / 5 / 10 | 65,504 | Small range; needs *loss scaling* to avoid gradient underflow |
| BF16 | 1 / 8 / 7 | $3.4 \times 10^{38}$ | Same range as FP32, less precision; the standard for LLMs on modern GPUs |
| FP8 (E4M3 / E5M2) | 1 / 4 / 3 and 1 / 5 / 2 | 448 / 57,344 | Used for inference and increasingly for training on recent GPUs |

BF16 keeps FP32's exponent range, so it almost never overflows or underflows and needs no loss
scaling. That is why it became the default for LLM work. Older GPUs such as the NVIDIA T4 (the free
Colab GPU) lack BF16 support, so the fine-tuning labs in Chapter 8 use FP16 with automatic loss
scaling on that hardware. Chapter 3 extends this table down to 8-bit and 4-bit *quantized*
formats used for inference.

---

## 1.9 Embeddings and Representation Learning

### From one-hot vectors to dense embeddings

The naive way to feed a token into a network is a **one-hot vector**: a vector of length $V$ (the
vocabulary size) with a single 1. One-hot vectors are enormous (a 100,000-token vocabulary means
100,000 dimensions per token) and carry no notion of similarity, because every pair of distinct
one-hot vectors is orthogonal: "cat" is exactly as far from "kitten" as from "carburettor".

An **embedding** replaces this with a dense, learned vector of a few hundred to a few thousand
dimensions. An embedding layer is a matrix $E \in \mathbb{R}^{V \times d}$, and looking up token
$i$ returns row $i$. Mathematically, the lookup equals multiplying a one-hot vector by $E$. In
practice frameworks index the row directly, which is far cheaper.

```python
import numpy as np

rng = np.random.default_rng(0)
vocab_size, d_model = 6, 4
E = rng.normal(size=(vocab_size, d_model))      # embedding table: one row per token
token_ids = np.array([3, 1, 3])
one_hot = np.eye(vocab_size)[token_ids]          # (3, 6)
print(np.allclose(one_hot @ E, E[token_ids]))    # lookup == one-hot matmul
```

Expected output:

```text
True
```

Embedding rows are ordinary parameters, trained by backpropagation like any other weight. In a
batch, only the rows of tokens that actually appear receive non-zero gradients, which is why
frameworks offer sparse-gradient options for very large vocabularies.

### Why learned embeddings capture meaning

The **distributional hypothesis**, often summarized by the linguist J. R. Firth's line "you shall
know a word by the company it keeps", says that words appearing in similar contexts have similar
meanings. When a model is trained to predict words from their context, words that are
interchangeable in context end up with similar embeddings, because similar vectors produce similar
predictions. Word2Vec (Chapter 2) exploits this directly. LLMs exploit it at vastly greater scale,
producing *contextual* embeddings in which the vector for "bank" differs between "river bank" and
"bank account".

More generally, every hidden layer of a trained network is a **learned representation**: a
transformation of the input into features useful for the training objective. The output of a
network's penultimate layer is itself an embedding of the input. **Transfer learning** works because
those representations, learned on a huge general task, are reusable for many narrower tasks.

### Contrastive learning: training embeddings for similarity

Embedding models used for search (Chapter 5) are trained so that matching pairs, such as a query and
a relevant passage, have high similarity and non-matching pairs have low similarity. The workhorse
objective is **InfoNCE**. For a batch of $B$ (query, positive document) pairs, every *other* document
in the batch serves as a negative:

$$
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(\operatorname{sim}(q_i, d_i)/\tau)}{\sum_{j=1}^{B} \exp(\operatorname{sim}(q_i, d_j)/\tau)}
$$

This is a cross-entropy loss over the batch in which the "correct class" for query $i$ is document
$i$. The temperature $\tau$ controls how sharply the loss focuses on the hardest negatives.

```python
import numpy as np

def info_nce(queries: np.ndarray, docs: np.ndarray, temperature: float = 0.05) -> float:
    """queries[i] should match docs[i]; every other doc in the batch is a negative."""
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    d = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    logits = (q @ d.T) / temperature                    # (B, B) cosine-similarity matrix
    logits -= logits.max(axis=1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return float(-np.mean(np.diag(log_probs)))          # correct pairs sit on the diagonal

rng = np.random.default_rng(3)
docs = rng.normal(size=(8, 32))
good_queries = docs + 0.1 * rng.normal(size=docs.shape)     # an encoder that aligns pairs
random_queries = rng.normal(size=docs.shape)                 # an encoder that has learned nothing
print(f"aligned encoder loss : {info_nce(good_queries, docs):.4f}")
print(f"random encoder loss  : {info_nce(random_queries, docs):.4f}  (ln 8 = {np.log(8):.4f} is chance)")
print(f"random encoder loss T=1: {info_nce(random_queries, docs, temperature=1.0):.4f}")
```

Expected output:

```text
aligned encoder loss : 0.0000
random encoder loss  : 4.8857  (ln 8 = 2.0794 is chance)
random encoder loss T=1: 2.1153
```

The aligned encoder's loss is effectively zero: each query is far more similar to its own document
than to the other seven. The random encoder is the instructive case. A uniform guess among 8
documents would cost $\ln 8 \approx 2.08$, but at temperature 0.05 the random encoder scores **4.89,
worse than chance**. A low temperature magnifies small random similarity differences into confident
wrong predictions, and cross-entropy punishes confident mistakes severely. At temperature 1.0 the same
random encoder lands near chance (2.12). Temperature is therefore a real hyperparameter of contrastive
training, and models such as CLIP learn it during training rather than fixing it.

### The geometry of embedding spaces

A few geometric facts shape how embeddings behave in production:

- **Normalization.** Most text embedding models are trained with cosine similarity, so their
  vectors are typically L2-normalized before indexing (Chapter 5).
- **Anisotropy.** Raw embeddings from language models tend to occupy a narrow cone rather than
  filling the space evenly, which compresses cosine similarities into a small range. Contrastive
  training spreads them out, which is one reason dedicated embedding models beat averaged LLM
  hidden states for retrieval.
- **Dimension versus cost.** More dimensions can store more distinctions, but every dimension costs
  memory and compute in the vector index. *Matryoshka* training (Chapter 5) produces embeddings
  whose first $k$ dimensions are themselves a usable smaller embedding.

---

## 1.10 Transformer Prerequisites Checklist

Chapter 2 assembles the transformer from parts you now understand. Before moving on, confirm that
you can explain each item below without notes.

| Concept | What you must be able to do | Used in Chapter 2 for |
|---------|-----------------------------|-----------------------|
| Batched matmul and shapes | Predict shapes of `(B, T, d) @ (d, d')` and `(B, T, d) @ (B, d, T)` | Q/K/V projections, attention scores |
| Softmax over the last axis | Implement a stable softmax with masking | Attention weights |
| Scaling by $\sqrt{d}$ | Explain why dot products grow with dimension | Scaled dot-product attention |
| Masking with $-\infty$ | Explain why masked logits become probability 0 | Causal and padding masks |
| Layer normalization / RMSNorm | Implement both; explain the difference | Every transformer sublayer |
| Residual connections | Explain why $x + f(x)$ helps gradient flow | Every transformer sublayer |
| Dropout | Explain train- versus eval-mode behaviour | Regularization |
| GELU / SwiGLU | Describe the feed-forward block | Position-wise MLP |
| Embedding lookup | Map token IDs to vectors | Token and position embeddings |
| Cross-entropy over the vocabulary | Compute next-token loss from logits | Language-model training |
| AdamW with warmup | Explain both components | Training the mini-GPT |

Two items deserve a quick implementation now, because they appear in every layer of every LLM.

**Layer normalization** normalizes each token's vector to zero mean and unit variance across its
features, then applies a learned scale $\gamma$ and shift $\beta$. **RMSNorm**, used by Llama-family
models, skips the mean subtraction and divides by the root-mean-square. It is slightly cheaper and
works as well in practice.

```python
import numpy as np

def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta

def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps)
    return gamma * x / rms

x = np.array([[1.0, 2.0, 3.0, 10.0]])
ln = layer_norm(x, gamma=np.ones(4), beta=np.zeros(4))
print("layernorm:", np.round(ln, 3), "mean", round(float(ln.mean()), 3), "std", round(float(ln.std()), 3))
print("rmsnorm:  ", np.round(rms_norm(x, gamma=np.ones(4)), 3))
```

Expected output:

```text
layernorm: [[-0.849 -0.566 -0.283  1.697]] mean 0.0 std 1.0
rmsnorm:   [[0.187 0.375 0.562 1.873]]
```

Both normalize *per token, across features* (`axis=-1`), never across the batch. That makes them
independent of batch size, a key reason transformers use layer normalization rather than batch
normalization.

**Residual connections** compute $\mathbf{y} = \mathbf{x} + f(\mathbf{x})$. The derivative is
$\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = I + \frac{\partial f}{\partial \mathbf{x}}$. The
identity term gives gradients a direct highway from the loss to early layers, however many layers
are stacked, which is what makes 100-layer transformers trainable.

---

## 1.11 Hands-On Labs

### Lab 1.1 — Vector similarity toolkit

**Goal:** build intuition for similarity search before Chapter 5 adds indexes and databases.

1. Implement `cosine_sim(A, B)`, `dot_sim(A, B)` and `euclidean_dist(A, B)` for whole matrices
   (`(n, d)` against `(m, d)`), fully vectorized with no Python loops.
2. Implement `top_k(query, matrix, k)` using `np.argpartition`, which finds the top $k$ in $O(n)$,
   followed by sorting only those $k$.
3. Embed 30 sentences across three topics with a local model:
   ```python
   from sentence_transformers import SentenceTransformer
   model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")   # 384-d, runs on CPU
   emb = model.encode(sentences, normalize_embeddings=True)
   ```
   Verify that dot product and cosine give identical rankings on normalized vectors, and that
   Euclidean distance gives the *same ordering*. Explain why using $\|a-b\|^2 = 2 - 2\cos(a,b)$
   for unit vectors.
4. Generate one million random 384-d float32 vectors. Measure memory (about 1.5 GB) and brute-force
   query latency. Estimate at what corpus size brute force stops meeting a 50 ms budget on your machine.

**Deliverable:** a short notebook with timings and a paragraph on when brute-force search is
perfectly adequate. For many internal tools with under a million vectors, it is.

### Lab 1.2 — Extend the autograd engine

1. Add `__neg__`, `__sub__`, `__pow__` (constant exponents), `__truediv__`, `exp()` and `relu()` to `Value`.
2. Build `Neuron`, `Layer` and `MLP` classes on top of `Value`, each with a `parameters()` method.
3. Train a `2 → 16 → 16 → 1` MLP on a small `make_moons` sample with a hinge or squared loss and plain SGD.
4. Check every gradient against PyTorch on random inputs: build the same computation with
   `torch.tensor(..., requires_grad=True)` and compare `.grad` values to within `1e-6`.

**Deliverable:** a test file that runs the gradient comparisons with `pytest`.

### Lab 1.3 — Training discipline in PyTorch

Train a small classifier on FashionMNIST (via `torchvision.datasets.FashionMNIST`, about 30 MB,
trainable on a CPU in minutes) with every production habit from this chapter: a train/validation
split, AdamW, linear warmup followed by cosine decay (`torch.optim.lr_scheduler.LambdaLR` or
`OneCycleLR`), gradient clipping, checkpointing on best validation loss, early stopping, and metrics
logged to CSV or MLflow.

**Deliverable:** loss and accuracy curves, and a one-paragraph diagnosis of whether the model under-
or over-fits, with evidence.

### Lab 1.4 — An evaluation-statistics helper you will reuse all course

You will report evaluation results in every project. Build the helper now:

```python
"""eval_stats.py — statistics helpers for LLM evaluation reports."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; well-behaved near 0 and 1, unlike p ± z·SE."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (center - half, center + half)


def bootstrap_ci(values: Sequence[float], metric: Callable[[np.ndarray], float] = np.mean,
                 n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile-bootstrap CI for any metric over per-item values."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    stats = np.array([metric(rng.choice(arr, size=arr.size, replace=True)) for _ in range(n_boot)])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(arr)), float(lo), float(hi)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                          seed: int = 0) -> tuple[float, float, float, float]:
    """Mean of (b - a) over the same test cases, its 95% CI, and P(diff <= 0) under resampling."""
    rng = np.random.default_rng(seed)
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi), float((boot_means <= 0).mean())


def mcnemar(a_correct: Sequence[int], b_correct: Sequence[int]) -> tuple[int, int, float]:
    """McNemar's test (continuity-corrected) for two systems graded on the same binary items."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    b_only = int((~a & b).sum())     # B right, A wrong
    a_only = int((a & ~b).sum())     # A right, B wrong
    if a_only + b_only == 0:
        return a_only, b_only, 1.0
    chi2 = (abs(b_only - a_only) - 1) ** 2 / (a_only + b_only)
    p_value = math.erfc(math.sqrt(chi2 / 2))   # survival function of chi-square with 1 dof
    return a_only, b_only, p_value


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 300
    difficulty = rng.uniform(size=n)                              # some items are harder
    a = (rng.uniform(size=n) > difficulty * 0.45).astype(int)     # baseline prompt
    u = rng.uniform(size=n)
    b = np.where(u < 0.12, 1, np.where(u > 0.96, 0, a))           # fixes ~12%, breaks ~4%
    print("A accuracy, Wilson 95% CI:", round(a.mean(), 3), np.round(wilson_interval(a.sum(), n), 3))
    print("B accuracy, Wilson 95% CI:", round(b.mean(), 3), np.round(wilson_interval(b.sum(), n), 3))
    diff, lo, hi, p_le0 = paired_bootstrap_diff(a, b)
    print(f"paired diff={diff:+.3f}  95% CI=({lo:+.3f}, {hi:+.3f})  P(diff<=0)={p_le0:.4f}")
    print("McNemar (A-only, B-only, p):", mcnemar(a, b))
```

Expected output:

```text
A accuracy, Wilson 95% CI: 0.77 [0.719 0.814]
B accuracy, Wilson 95% CI: 0.783 [0.733 0.826]
paired diff=+0.013  95% CI=(-0.013, +0.040)  P(diff<=0)=0.1875
McNemar (A-only, B-only, p): (6, 10, 0.45325470475373647)
```

Interpret this the way a careful engineer would. Prompt B scores 1.3 points higher, but the paired
confidence interval includes zero, and the systems disagree on only 16 of 300 items (B uniquely
right on 10, A uniquely right on 6). McNemar's test gives $p \approx 0.45$. **This evidence does not
support shipping B on quality grounds.** You need more test cases, or a reason to prefer B such as
lower cost or latency. Keep this file; Projects 1, 2 and 8 import it.

---

## 1.12 Knowledge Checkpoint

Answer each question before expanding the solution.

<details>
<summary><strong>1.</strong> Why does the dot product of two L2-normalized vectors equal their cosine similarity?</summary>

Cosine similarity is $\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}$. For unit vectors
both norms are 1, so the denominator disappears. This is why vector databases can use the cheaper
inner-product metric once embeddings are normalized.
</details>

<details>
<summary><strong>2.</strong> For a batch of 8 sequences of 2,048 tokens with 16 attention heads, what is the shape of the attention-score tensor, and how much memory does it take in FP16?</summary>

Shape `(8, 16, 2048, 2048)`, which is $8 \times 16 \times 2048^2 = 536{,}870{,}912$ elements. At 2 bytes
each that is about 1.07 GB, *per layer*. Materializing this tensor is exactly what memory-efficient
kernels such as FlashAttention avoid (Chapter 3).
</details>

<details>
<summary><strong>3.</strong> What happens to softmax as temperature approaches 0, and as it grows very large?</summary>

As $\tau \to 0$, all probability concentrates on the largest logit (equivalent to argmax, or greedy
decoding). As $\tau \to \infty$, the distribution approaches uniform. Temperature changes how
confident the distribution is, never the *order* of the tokens.
</details>

<details>
<summary><strong>4.</strong> A model assigns probability 0.25 to each of 4 possible tokens. What are its entropy and perplexity?</summary>

Entropy $= -4 \times 0.25 \ln 0.25 = \ln 4 \approx 1.386$ nats (exactly 2 bits). Perplexity
$= e^{1.386} = 4$: the model is as uncertain as a uniform choice among 4 tokens.
</details>

<details>
<summary><strong>5.</strong> What is the gradient of softmax followed by cross-entropy with respect to the logits?</summary>

$\mathbf{p} - \mathbf{y}$: predicted probabilities minus the one-hot target. The correct class's logit
receives $p_c - 1 \le 0$ (pushed up). Every other logit receives its own probability (pushed down).
</details>

<details>
<summary><strong>6.</strong> In the autograd engine, why do backward functions use <code>+=</code> to update gradients?</summary>

A value can feed several operations. By the multivariable chain rule, its total gradient is the sum
of the contributions along every path. Assignment would keep only the last contribution.
</details>

<details>
<summary><strong>7.</strong> Why is AdamW preferred over Adam with an L2 penalty?</summary>

With an L2 penalty, the decay gradient passes through Adam's per-parameter scaling, so parameters with
large historical gradients are regularized less. AdamW applies weight decay directly to the weights,
decoupled from the adaptive gradient step, which regularizes all weights consistently and generalizes better.
</details>

<details>
<summary><strong>8.</strong> Micro-batch size 4, gradient accumulation 8, two GPUs with data parallelism: what is the effective batch size?</summary>

$4 \times 8 \times 2 = 64$ examples per optimizer step.
</details>

<details>
<summary><strong>9.</strong> On a 200-question evaluation with 80% accuracy, is a 3-point improvement meaningful?</summary>

Not by itself. The standard error is about $\sqrt{0.8 \times 0.2 / 200} \approx 2.8$ points, so the 95%
interval is roughly ±5.5 points. Use a paired analysis on the same questions (paired bootstrap or
McNemar), add more test cases, or both.
</details>

<details>
<summary><strong>10.</strong> Why is k-means relevant to vector databases?</summary>

IVF indexes cluster the vectors with k-means and, at query time, search only the clusters whose
centroids are nearest to the query. This trades a little recall for a large speed-up (Chapter 5).
</details>

<details>
<summary><strong>11.</strong> Why is BF16 usually preferred to FP16 for training LLMs?</summary>

BF16 has the same 8-bit exponent as FP32, hence the same dynamic range, so gradients rarely overflow
or underflow and no loss scaling is needed. FP16 has more mantissa precision but a maximum value of
65,504, which makes training brittle without loss scaling.
</details>

---

## 1.13 Interview Questions

These are representative of the fundamentals portion of GenAI and ML engineering interviews. Practise
answering out loud in two to three minutes each.

**Q1. Explain backpropagation to a backend engineer who has never studied ML.** *(Easy)*
A network is a pipeline of simple functions. To improve it, we need to know how a tiny change to each
weight would change the final error. Backpropagation computes all of those sensitivities in a single
backward pass by applying the chain rule from the loss toward the inputs, reusing the intermediate
values computed in the forward pass. Each operation only needs its local derivative. A good analogy
is a request trace: the forward pass records the call graph, and the backward pass walks it in
reverse, attributing "blame" for the error to each component.
*Follow-ups:* Why reverse mode rather than forward mode? (One scalar output, many inputs.) What
happens to gradient memory if you never call `zero_grad()`?

**Q2. Why do neural networks need nonlinear activation functions?** *(Easy)*
A composition of linear maps is linear, so without nonlinearities a deep network collapses into a
single matrix and can only represent linear functions. Nonlinearities let layers compose features
hierarchically. Mention the practical choices (ReLU, GELU, SwiGLU in modern LLMs) and the
saturation problem of sigmoid/tanh.

**Q3. What is the bias–variance trade-off? Give an example from LLM work.** *(Medium)*
Bias is error from overly simple assumptions; variance is sensitivity to the particular training
sample. Example: fine-tuning a small model for 10 epochs on 300 examples drives training loss near
zero but generalizes poorly (high variance). Remedies include fewer epochs, LoRA with a smaller rank,
more data, early stopping on a validation set, and weight decay.

**Q4. Why is softmax paired with cross-entropy loss?** *(Medium)*
Softmax produces a valid categorical distribution. Cross-entropy is the negative log-likelihood of
the correct class under that distribution, so minimizing it is maximum-likelihood estimation.
Together they give the clean gradient $\mathbf{p} - \mathbf{y}$, and the fused implementation using
log-sum-exp is numerically stable.

**Q5. What is the vanishing gradient problem, and how do modern architectures avoid it?** *(Medium)*
Repeated multiplication of local derivatives smaller than 1 shrinks gradients exponentially with
depth (or with sequence length in RNNs), so early layers stop learning. Mitigations: ReLU-family
activations, careful initialization, normalization layers, gated architectures (LSTM), and above all
residual connections, which add an identity path to the gradient.
*Follow-up:* What is the opposite problem, and what is the standard defence? (Exploding gradients;
gradient clipping.)

**Q6. Adam or SGD — when would you choose each?** *(Medium)*
Adam (in practice AdamW) is the default for transformers: it handles poorly scaled, sparse and noisy
gradients, and it is robust to the learning-rate choice. SGD with momentum uses less memory (one state
per parameter instead of two) and is still common for some vision models, where it can generalize
slightly better with careful tuning. For LLM fine-tuning, AdamW or memory-saving variants such as
8-bit Adam are standard.

**Q7. What is an embedding, and how does a model learn one?** *(Easy)*
A dense vector representation in which geometric closeness reflects similarity of meaning or
function. An embedding layer is a lookup table trained by backpropagation as part of a larger
objective (next-token prediction, classification). Embedding models for search are trained
contrastively so that matching pairs score higher than in-batch negatives.

**Q8. How would you determine whether a prompt change actually improved answer quality?** *(Medium)*
Evaluate both versions on the same fixed, representative test set, with a grading method validated
against human judgments. Compute per-item differences and report a paired confidence interval
(paired bootstrap) or McNemar's test for binary grades. Check that the test set is large enough for
the effect size you care about. Then validate online with an A/B test on real traffic.
*Follow-up:* How many test cases do you need to detect a 3-point difference? (Work through the
standard-error formula.)

**Q9. For a PII-detection guardrail, would you optimize precision or recall?** *(Medium)*
It depends on the action taken. If detection triggers redaction before data leaves your system,
optimize recall: a missed SSN is costly, while over-redaction is cheap. If detection blocks a user
outright, false positives are costly, so precision matters more, or a human review step is needed.
Always consider the base rate (Section 1.3).

**Q10. What is the role of the learning-rate warmup?** *(Medium)*
In early training, Adam's second-moment estimates rely on few samples and gradients are large and
erratic. A short linear warmup keeps the first updates small, preventing early instability that can
permanently damage a run. It matters most at large batch sizes and high peak learning rates.

---

## 1.14 Exercises

1. **Gradient by hand.** Derive $\nabla_{\mathbf{w}}$ of the mean squared error
   $\frac{1}{n}\|X\mathbf{w} - \mathbf{y}\|^2$ for a linear model. Verify it numerically with
   central differences on random data.
2. **Masked softmax.** Implement `masked_softmax(logits, mask)` for logits of shape `(B, V)` and a
   boolean mask, setting masked positions to probability exactly 0. Test the edge case where an entire
   row is masked: what should happen, and how do production libraries handle it?
3. **Shift invariance.** Prove algebraically that $\operatorname{softmax}(\mathbf{z} + c) = \operatorname{softmax}(\mathbf{z})$
   for any scalar $c$, then show numerically why skipping the max-subtraction breaks for logits around 1,000.
4. **Brute-force limits.** Using float32, compute the memory and the floating-point operations for a
   brute-force cosine search of one query over 10 million 768-d vectors. Estimate the latency on a
   CPU sustaining 100 GFLOP/s, and use the result to argue for approximate indexes.
5. **Optimizer study.** Train the moons model from Section 1.7 with SGD, SGD+momentum, Adam and AdamW
   at learning rates of 1e-3, 1e-2 and 1e-1. Plot validation loss curves and summarize the
   sensitivity of each optimizer to the learning rate.
6. **Memory budgeting.** Using the 16-bytes-per-parameter rule, compute the memory to fully fine-tune
   1B, 3B and 8B parameter models with AdamW in mixed precision. Then compute the memory for frozen
   BF16 weights plus a LoRA adapter with 0.5% trainable parameters. Which fit on a 16 GB GPU?
7. **Base rates.** A hallucination detector flags 90% of hallucinated answers and 5% of correct ones.
   If 8% of answers are hallucinated, what fraction of flagged answers are actually hallucinated?
   What if a model upgrade cuts the hallucination rate to 2%?
8. **Eval decision.** Using `eval_stats.py`, simulate two prompt variants on 100, 300 and 1,000
   items with true accuracies of 0.78 and 0.81. For each size, how often does the paired test detect
   the improvement at $p < 0.05$? Write a recommendation on minimum eval-set size for your team.

---

## 1.15 References and Further Reading

**Foundational courses and books**
- 3Blue1Brown, *Essence of Linear Algebra* (visual intuition): https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab
- MIT 18.06 *Linear Algebra* (Gilbert Strang), MIT OpenCourseWare: https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* (free PDF): https://mml-book.github.io/
- Goodfellow, Bengio and Courville, *Deep Learning*: https://www.deeplearningbook.org/
- Zhang et al., *Dive into Deep Learning* (interactive, with PyTorch code): https://d2l.ai/
- Stanford CS229 *Machine Learning*: https://cs229.stanford.edu/
- Seeing Theory, a visual introduction to probability and statistics (Brown University): https://seeing-theory.brown.edu/

**Backpropagation and training**
- Andrej Karpathy, *micrograd*: https://github.com/karpathy/micrograd
- Andrej Karpathy, *Neural Networks: Zero to Hero* (video course): https://karpathy.ai/zero-to-hero.html
- Stanford CS231n notes on backpropagation: https://cs231n.github.io/optimization-2/
- PyTorch autograd tutorial: https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html

**Papers**
- Kingma and Ba, *Adam: A Method for Stochastic Optimization* (2014): https://arxiv.org/abs/1412.6980
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (AdamW, 2017): https://arxiv.org/abs/1711.05101
- He et al., *Delving Deep into Rectifiers* (He initialization, 2015): https://arxiv.org/abs/1502.01852
- Hendrycks and Gimpel, *Gaussian Error Linear Units (GELUs)* (2016): https://arxiv.org/abs/1606.08415
- Ba, Kiros and Hinton, *Layer Normalization* (2016): https://arxiv.org/abs/1607.06450
- Micikevicius et al., *Mixed Precision Training* (2017): https://arxiv.org/abs/1710.03740
- van den Oord, Li and Vinyals, *Representation Learning with Contrastive Predictive Coding* (InfoNCE, 2018): https://arxiv.org/abs/1807.03748
- Miller, *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations* (2024): https://arxiv.org/abs/2411.00640

---

**Next:** [Chapter 2 — Deep Learning and NLP](02_Deep_Learning_and_NLP.md), where these parts are
assembled into attention, the transformer, and a GPT you build from scratch.
