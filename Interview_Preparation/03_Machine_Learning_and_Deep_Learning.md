# Interview Preparation 03 — Machine Learning and Deep Learning

> **Questions M1–M20 and coding problems MC1–MC6** · Chapters 1, 2 and 3 (with §8.4 and §12.3) ·
> Roadmap weeks 1–6 · Difficulty: *(Easy)*, *(Medium)*, *(Hard)*
>
> These are representative questions of the kind asked in the machine learning part of GenAI
> interviews. None is attributed to a company. Numbers come from the course's runs, with the section that
> produced them, and from the coding problems below, whose outputs are the logs of the runs shown. Each
> coding solution was also checked against a reference library (PyTorch, scikit-learn or SciPy) in a test
> suite of 39 cases.

**How to use this file.** GenAI engineering interviews rarely ask for derivations, but they do probe
whether you understand what training and evaluation are doing, because fine-tuning, embeddings and
evaluation all rest on it. Answer each question aloud in about a minute, then read the model answer and
the follow-up. For the coding problems, implement from a blank file in NumPy, then compare.

The chapters' own interview sections cover backpropagation, activations, bias and variance, softmax with
cross-entropy, vanishing gradients, optimizers, embeddings and warmup (§1.13), and tokenization,
attention, normalization placement, RoPE and parameter counting (§2.16). This file covers the neighboring
topics without repeating them.

---

## Machine Learning Fundamentals (M1–M10)

**M1. How do you split data for a model you will fine-tune and evaluate?** *(Easy)*

Into training, validation and test sets: train on the first, choose settings and stopping points on the
second, and touch the test set once, at the end, so that its score is not tuned to. The split must follow
how the model will meet new data. Split by group when items are related, such as all questions from one
user or all chunks of one document, and by time when the model will see the future. Then deduplicate
across splits: TREC's training set contained 11 of its test questions verbatim (§8.8), which inflates
exactly the score you most want to trust.

- *Follow-up:* What if you have only 300 labeled examples? (Cross-validation for choosing settings, a
  small fixed test set reported with a confidence interval, and no repeated peeking at it.)
- **Go deeper:** §1.5, §8.8.

**M2. Training loss keeps falling, validation loss starts rising. What is happening, and what do you do?**
*(Easy)*

The model is starting to memorize its training set: it is overfitting. Keep the checkpoint with the best
validation score (early stopping), then reduce capacity or add constraints: weight decay, dropout, fewer
epochs, a lower LoRA rank, or more and more varied data. In Chapter 1's training-discipline lab,
validation loss was lowest at epoch 100 (0.0916) and rose to 0.1089 by epoch 200, while validation
accuracy barely moved. In fine-tuning, a training loss near zero says nothing about generalization: the
1,500-example TREC adapter ended at 0.005, and only the held-out test showed whether it had learned.

- *Follow-up:* Validation loss rises but validation accuracy holds. Which do you trust? (Both say
  something: the model is becoming overconfident on the examples it gets wrong, which hurts calibration
  before it hurts accuracy. Stop early if calibrated probabilities matter.)
- **Go deeper:** §1.5, §1.7, §8.10.

**M3. A fraud model is 91% accurate. Is it good?** *(Easy)*

Not necessarily: compare it with the base rate. If 9% of transactions are fraud, predicting "not fraud"
every time is 91% accurate and catches nothing. In MC2, on data with 9% positives in the test split, the
always-negative rule scored 0.910 and the trained model at the default threshold 0.917, with recall 0.222.
Report precision and recall for the class that matters, at the threshold you will use, or a threshold-free
summary such as average precision, and always the trivial baseline next to it.

- *Follow-up:* Which matters more for fraud, precision or recall? (Depends on costs: a missed fraud costs
  money, a false alarm costs a review or an annoyed customer. Put numbers on both and choose the threshold
  that minimizes expected cost.)
- **Go deeper:** §1.5 · MC2.

**M4. How do you choose a classification threshold?** *(Medium)*

From the costs of the two errors, on validation data, never on the test set. The default of 0.5 is only
right when the classes are balanced and errors cost the same. In MC2, lowering the threshold from 0.5 to
0.3 raised recall from 0.222 to 0.519 and F1 from 0.324 to 0.491; at 0.1, recall reached 0.815 but
precision fell to 0.237. For an LLM guardrail the same choice appears as a score cut-off: a PII detector
should favor recall, a filter that blocks answers should favor precision, and either should be set per
slice if slices behave differently.

- *Follow-up:* The class balance in production differs from training. (Probabilities shift with the prior;
  recalibrate on recent labeled data or adjust the threshold, and monitor precision and recall on a
  labeled sample.)
- **Go deeper:** §1.5, §11.16 · [Chapter 1](../01_Math_and_ML_Foundations.md), Q9.

**M5. ROC-AUC or PR-AUC for a rare positive class?** *(Medium)*

PR-AUC (average precision). ROC-AUC is the probability that a random positive outranks a random negative,
which does not depend on how rare positives are, so it stays high when most of what a user sees is false
alarms. In MC4 the same classifier quality gave ROC-AUC 0.853, 0.846 and 0.902 at 50%, 5% and 0.5%
positives, while average precision fell from 0.852 to 0.345 and 0.083. At 0.5% positives, most items
ranked near the top are negatives, and only average precision says so. Report ROC-AUC to compare models
across datasets and average precision to judge a product on rare events.

- *Follow-up:* Where does this matter in GenAI systems? (Hallucination or injection detectors and
  retrieval of rare relevant passages: positives are scarce, and ROC-AUC flatters the detector.)
- **Go deeper:** §1.5, §12.8 · MC4.

**M6. What is calibration, and why does it matter in LLM systems?** *(Medium)*

A model is calibrated when its confidence matches its accuracy: of the answers given with 80% confidence,
80% are right. Measure it with a reliability diagram and expected calibration error on held-out data; fix
it with temperature scaling or isotonic regression fitted on validation data. It matters whenever a score
drives a decision: abstaining below a confidence threshold, routing to a larger model, flagging a possible
hallucination. Token log-probabilities and confidence stated in words can both be miscalibrated, so
validate any confidence signal before acting on it.

- *Follow-up:* Does fine-tuning change calibration? (It can; training to near-zero loss makes a model
  overconfident, which is why M2's rising validation loss matters.)
- **Go deeper:** §3.5, §6.19 · [File 04](04_LLM_Architecture_and_Inference.md), Q16.

**M7. Logistic regression, gradient-boosted trees or a neural network?** *(Medium)*

For tabular data, gradient-boosted trees are the strong default, with logistic regression as a fast,
interpretable baseline. Neural networks win on unstructured data: text, images, audio. In LLM applications
the common pattern combines them: embed the text with a pretrained model and train a linear classifier on
the embeddings. It is cheap and quick, and often good enough. In §2.13 a linear probe on frozen BERT-Mini
features reached 0.719 on SST-2 in 24 s, and full fine-tuning 0.805 in 171 s. Start with the probe, and
fine-tune only if the gap matters.

- *Follow-up:* When would you call an LLM instead? (Few or no labels, many classes that change often, or
  inputs that need reasoning; then consider distilling its labels into a small model once volume grows,
  §8.9.)
- **Go deeper:** §2.13, §8.2 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q14.

**M8. What is data leakage? Give examples from LLM work.** *(Medium)*

Information at training or evaluation time that will not be available in real use, which makes scores look
better than they will be. Examples: test items in the training data, exactly or nearly, such as TREC's
"23rd" and "3rd" president questions; a benchmark the model saw during pretraining; normalization
statistics or a vocabulary fitted on all data before splitting; features computed from the future; and in
RAG evaluation, questions written by reading the very passages retrieval must find. In §12.3 a
nearest-neighbor model that copies labels scored 0.917 on near-duplicate test questions against 0.723 on
clean ones, so report both.

- *Follow-up:* How do you check a hosted model for contamination? (Fresh items written after its training
  cutoff, perturbed versions of public items, and private held-out sets.)
- **Go deeper:** §8.8, §12.3 · [File 06](06_Agents_Fine_Tuning_and_Evaluation.md), Q94.

**M9. How do k-means and PCA help when you work with embeddings?** *(Easy)*

K-means groups embeddings into clusters, which is a quick way to find the topics in thousands of user
queries or the clusters where a system fails. Choose k by where the within-cluster error stops falling
sharply: in MC5 it fell from 5,145.5 at three clusters to 1,981.7 at four, the true number, and then only
to 1,849.3 at five. PCA projects embeddings onto their main directions, for compression or a first look;
t-SNE and UMAP make better two-dimensional pictures, but they distort global distances, so do not read
cluster sizes or gaps from them.

- *Follow-up:* Why do k-means results vary between runs? (Random seeding finds different local minima;
  k-means++ seeding and several restarts, keeping the lowest error, reduce it. MC5's single run matched
  scikit-learn's best of ten only at k = 4.)
- **Go deeper:** §1.5, §1.9 · MC5.

**M10. One class is 1.6% of your data. What do you do?** *(Medium)*

First make the evaluation see it: per-class metrics, stratified splits, and enough test items for the rare
class to say something. TREC's abbreviation class is 1.6% of training data and 9 test questions; in §12.9
a candidate prompt dropped it from 8 of 9 to 0 of 9, a total collapse that the overall accuracy barely
showed and that was not even significant after correcting for multiple slices. Then improve the model:
collect or synthesize more examples, weight the class in the loss, oversample it, or tune its threshold
separately.

- *Follow-up:* Why not just oversample? (Duplicating a few examples invites memorizing them; check
  validation results on the rare class, and prefer new, varied examples.)
- **Go deeper:** §8.8, §12.9 · [File 06](06_Agents_Fine_Tuning_and_Evaluation.md), Q91.

---

## Deep Learning (M11–M20)

**M11. Batch normalization or layer normalization, and why do transformers use the latter?** *(Medium)*

Batch normalization normalizes each feature over the examples in a batch, so its output depends on the
batch and it needs running statistics at inference. That fits convolutional networks with large batches
and poorly fits variable-length sequences, small batches and token-by-token generation. Layer
normalization normalizes each token's vector over its own features, the same in training and inference.
Most recent LLMs use RMSNorm, which only rescales by the root mean square, without subtracting the mean,
which is cheaper and works as well in practice.

- *Follow-up:* Where does the normalization go in a block? (Before the attention and MLP sublayers,
  pre-norm, which keeps a clean residual path and trains more stably than post-norm.)
- **Go deeper:** §1.10, §2.9 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q7.

**M12. What does dropout do at training time and at inference?** *(Easy)*

During training it zeroes each activation with probability p and scales the survivors by 1/(1 − p), so
that the network cannot rely on any single unit and the expected activation is unchanged. At inference it
does nothing. That is why `model.eval()` matters: forgetting it leaves dropout active, and evaluation
results become noisy and lower. Large pretraining runs often use little or no dropout, because a single
pass over a huge dataset rarely overfits; fine-tuning on small data is where it helps, LoRA's own dropout
included.

- *Follow-up:* What else does `model.eval()` change? (Batch normalization switches to its running
  statistics; `torch.no_grad()` is separate and stops building the graph, which saves memory.)
- **Go deeper:** §1.5, §1.7.

**M13. Why does weight initialization matter?** *(Medium)*

Each layer multiplies its input by a weight matrix; if the weights are too large, activations and
gradients grow layer after layer, and if too small, they shrink to nothing. Initialization schemes pick
the scale that keeps the variance roughly constant: Xavier (Glorot) for tanh-like activations, He
(Kaiming) for ReLU. All-zero weights fail in another way: every unit in a layer computes the same thing
and gets the same update, so they never differ. LoRA starts its $B$ matrix at zero on purpose: the update
$BA$ is then zero, so training starts exactly at the pretrained model, while the random $A$ breaks the
symmetry.

- *Follow-up:* And biases? (Usually zero; there is no symmetry to break because the weights differ.)
- **Go deeper:** §1.6, §8.6.

**M14. Gradients explode, or the loss becomes NaN in half precision. What do you check?** *(Medium)*

Clip the gradient norm (the course's training loops use a maximum norm of 1.0), lower the learning rate or
add warmup, and look for bad data, such as empty targets or extreme values. In mixed precision, float16
has a narrow range: small gradients underflow to zero and large values overflow, so it needs dynamic loss
scaling. bfloat16 has float32's exponent range with less precision, so it rarely needs scaling and is the
usual choice on hardware that supports it. The master weights and optimizer state stay in float32, which
is why full mixed-precision training costs about 16 bytes per parameter (§8.4).

- *Follow-up:* How do you find the step where it breaks? (Log the loss, gradient norm and learning rate
  every step, and check for infinite or NaN values; PyTorch's anomaly detection finds the operation, at a
  large speed cost.)
- **Go deeper:** §1.8, §8.4.

**M15. A fine-tuning run diverges in its first hundred steps. Walk through your checks.** *(Medium)*

First the learning rate: a value copied from the wrong recipe is the usual cause. Adapter training needs
larger rates than full fine-tuning (the course's LoRA runs used 2e-4, where full fine-tuning typically
uses around 2e-5), and a full fine-tune at a LoRA rate diverges. Then warmup, gradient clipping and
precision (M14). Then the data: render a few examples through the chat template and check the loss mask,
the labels and the end-of-turn token. A quick sanity test is to overfit ten examples: if the loss cannot
reach near zero on them, the bug is in the pipeline, not the settings.

- *Follow-up:* The loss falls but the model outputs garbage. (Usually a template or mask mismatch between
  training and inference, or a missing end-of-turn token in the trained tokens.)
- **Go deeper:** §8.3, §8.10 · [File 06](06_Agents_Fine_Tuning_and_Evaluation.md), Q70.

**M16. How does a contrastive embedding model learn?** *(Medium)*

It sees pairs that should be close, a query and its relevant passage, and treats the other passages in the
batch as negatives. The InfoNCE loss is a softmax cross-entropy over the similarities: pick the true
partner out of the batch, with a temperature that sharpens the softmax. Larger batches give more negatives
for free, and hard negatives (passages that look relevant but are not) teach the fine distinctions.
Chapter 1's toy run made the scale concrete: a perfectly aligned encoder reached loss 0.0000, while a
random one scored 4.8857 at temperature 0.05, far above the ln 8 = 2.0794 of guessing among eight
candidates.

- *Follow-up:* Why would a random encoder score worse than chance? (A low temperature amplifies its random
  similarities into confident wrong choices; at temperature 1 the same encoder scored 2.1153, near
  chance.)
- **Go deeper:** §1.9, §5.1.

**M17. Why is attention quadratic, and what does FlashAttention change?** *(Hard)*

Each of T tokens attends to every earlier token, so each head computes a T × T matrix of scores: compute
and, in a naive implementation, memory grow with T². FlashAttention computes exactly the same result in
tiles that fit in the GPU's fast on-chip memory, with a running softmax, so the full score matrix never
exists in main memory. Memory becomes linear in T and wall-clock time drops severalfold because memory
traffic drops, but the arithmetic is still quadratic. In practice you get it through PyTorch's
`scaled_dot_product_attention` or a serving engine.

- *Follow-up:* What is the separate memory cost during generation? (The KV cache, which grows linearly
  with context length and batch size and usually limits how many requests a GPU serves at once.)
- **Go deeper:** §2.7, §3.9, §3.11 · MC3.

**M18. What is knowledge distillation?** *(Medium)*

Training a smaller student model to imitate a larger teacher. The classic form trains on the teacher's
temperature-softened output probabilities, which carry more information than hard labels: which wrong
answers are nearly right. For LLMs, the common form is sequence-level: the teacher labels or answers real
inputs and the student is fine-tuned on those outputs. The student cannot beat its teacher on the
teacher's errors: in §8.9 a student trained on the teacher's labels scored 0.620 against the teacher's
0.656, while the same student trained on gold labels reached 0.914.

- *Follow-up:* How do you make distillation data trustworthy? (Check the teacher against a gold sample
  first, keep only confident or verified labels, and evaluate the student on gold labels.)
- **Go deeper:** §8.9 · [File 06](06_Agents_Fine_Tuning_and_Evaluation.md), Q72.

**M19. What is a mixture-of-experts layer, and what does it cost?** *(Hard)*

It replaces the single MLP of a transformer block with many expert MLPs and a router that sends each token
to a few of them, top-k, weighted by the router's scores. A model can then hold many more parameters while
spending only the active experts' compute per token. The costs: every expert must sit in memory, the
router must be trained to balance load (usually with an auxiliary loss) or some experts idle while others
overflow, and serving needs expert parallelism and batching across experts, so latency and memory planning
follow the total parameter count, not the active one.

- *Follow-up:* An MoE model has 400B total and 17B active parameters. How much GPU memory do its weights
  need in 16-bit precision? (All 400B: about 800 GB, though each token's compute is closer to a 17B dense
  model.)
- **Go deeper:** §3.2 (mixture-of-experts layers), §11.11.

**M20. What does gradient checkpointing trade?** *(Medium)*

Activation memory for compute. Backpropagation needs every layer's activations from the forward pass, and
that memory grows with batch size, sequence length and depth. Checkpointing stores only some of them and
recomputes the rest during the backward pass, which costs about 20 to 30% more compute for a large cut in
activation memory. It is usually on in QLoRA training (PEFT's `prepare_model_for_kbit_training` turns it
on by default), because once weights and optimizer state are small, activations become the largest term.

- *Follow-up:* What else reduces activation memory? (Smaller micro-batches with gradient accumulation,
  shorter sequences or packing, and FlashAttention for the attention scores.)
- **Go deeper:** §8.4, §8.7 · [File 06](06_Agents_Fine_Tuning_and_Evaluation.md), Q68.

---

## Coding from Scratch (MC1–MC6)

ML coding rounds ask for small, exact implementations in NumPy, judged on numerical care (stable softmax,
correct shapes) and on how you check the result. Each solution below was compared with a reference
implementation; the tests are summarized after MC6.

**MC1. Softmax cross-entropy and its gradient.** *(Easy)* · `mc1_cross_entropy.py`

Implement the mean cross-entropy loss of a batch of logits and its gradient, without overflow for large
logits, and check the gradient numerically.

```python
import numpy as np


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)  # exp never overflows
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean loss over the batch, and its gradient with respect to the logits."""
    n = len(targets)
    logp = log_softmax(logits)
    loss = -logp[np.arange(n), targets].mean()
    grad = np.exp(logp)                    # softmax probabilities
    grad[np.arange(n), targets] -= 1.0     # p - one_hot(y)
    return float(loss), grad / n


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    logits, targets = rng.normal(size=(4, 5)) * 3, np.array([0, 3, 3, 1])
    loss, grad = cross_entropy(logits, targets)
    numeric = np.zeros_like(logits)
    for idx in np.ndindex(*logits.shape):   # central differences, one logit at a time
        step = np.zeros_like(logits)
        step[idx] = 1e-5
        numeric[idx] = (cross_entropy(logits + step, targets)[0]
                        - cross_entropy(logits - step, targets)[0]) / 2e-5
    print(f"loss {loss:.4f}; max gradient error {np.abs(grad - numeric).max():.1e}")
    print(f"huge logits: {cross_entropy(np.array([[1000.0, 0.0]]), np.array([1]))[0]:.1f} (no overflow)")
```

Output from our run:

```text
loss 3.6319; max gradient error 3.4e-11
huge logits: 1000.0 (no overflow)
```

Subtracting the row maximum leaves the softmax unchanged and keeps `exp` from overflowing; computing the
log-softmax directly avoids taking the log of a probability that underflowed to zero. The gradient
$p - \text{one\_hot}(y)$ is the most important gradient in deep learning (§1.4), and the
central-difference check agrees to 3.4e-11.

**MC2. Logistic regression and thresholds.** *(Medium)* · `mc2_logistic_regression.py`

Train logistic regression with gradient descent on data with 10% positives, then report precision, recall
and F1 at several thresholds.

```python
import numpy as np


def fit(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 2000,
        l2: float = 1e-3) -> tuple[np.ndarray, float]:
    """Logistic regression by full-batch gradient descent on the mean log loss plus L2 on w."""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)   # the same p - y as softmax cross-entropy
        b -= lr * (p - y).mean()
    return w, b


def scores(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int((pred & y).sum())
    precision = tp / max(pred.sum(), 1)
    recall = tp / max(y.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return precision, recall, f1


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    n_pos, n_neg = 100, 900                                  # 10% positives
    X = np.vstack([rng.normal(1.2, 1, (n_pos, 2)), rng.normal(0, 1, (n_neg, 2))])
    y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    idx = rng.permutation(len(y))
    train, test = idx[:700], idx[700:]
    w, b = fit(X[train], y[train])
    p = 1 / (1 + np.exp(-(X[test] @ w + b)))
    for threshold in (0.5, 0.3, 0.2, 0.1):
        pred = (p >= threshold).astype(int)
        precision, recall, f1 = scores(y[test], pred)
        print(f"threshold {threshold:.1f}: accuracy {(pred == y[test]).mean():.3f}  "
              f"precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}")
    print(f"always 'negative': accuracy {(y[test] == 0).mean():.3f}")
```

Output from our run:

```text
threshold 0.5: accuracy 0.917  precision 0.600  recall 0.222  F1 0.324
threshold 0.3: accuracy 0.903  precision 0.467  recall 0.519  F1 0.491
threshold 0.2: accuracy 0.867  precision 0.367  recall 0.667  F1 0.474
threshold 0.1: accuracy 0.747  precision 0.237  recall 0.815  F1 0.367
always 'negative': accuracy 0.910
```

The default threshold looks accurate and misses most positives; the always-negative rule is nearly as
accurate. M3 and M4 discuss what to do about it. In a real project, choose the threshold on a validation
split, not on the test split used here for brevity.

**MC3. Causal multi-head self-attention.** *(Medium)* · `mc3_attention.py`

Implement multi-head self-attention with a causal mask in NumPy and check it against PyTorch.

```python
import numpy as np


def causal_attention(x: np.ndarray, wq, wk, wv, wo, heads: int) -> np.ndarray:
    """Multi-head self-attention with a causal mask; x has shape (sequence, d_model)."""
    t, d = x.shape
    dh = d // heads
    split = lambda m: m.reshape(t, heads, dh).transpose(1, 0, 2)    # (heads, t, dh)
    q, k, v = split(x @ wq), split(x @ wk), split(x @ wv)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(dh)                 # (heads, t, t)
    scores = np.where(np.tril(np.ones((t, t), bool)), scores, -np.inf)  # no looking ahead
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    out = (weights @ v).transpose(1, 0, 2).reshape(t, d)            # concatenate the heads
    return out @ wo


if __name__ == "__main__":
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(0)
    t, d, h = 6, 16, 4
    x = rng.normal(size=(t, d))
    wq, wk, wv, wo = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
    ours = causal_attention(x, wq, wk, wv, wo, heads=h)

    to_heads = lambda m: torch.tensor(x @ m).reshape(t, h, d // h).transpose(0, 1)
    ref = F.scaled_dot_product_attention(to_heads(wq), to_heads(wk), to_heads(wv), is_causal=True)
    ref = ref.transpose(0, 1).reshape(t, d).numpy() @ wo
    print(f"max difference from PyTorch: {np.abs(ours - ref).max():.1e}")
    x2 = x.copy()
    x2[-1] += 10                                    # change only the last token
    changed = np.abs(causal_attention(x2, wq, wk, wv, wo, h) - ours).max(axis=1) > 1e-12
    print("outputs changed by editing the last token:", changed.astype(int))
```

Output from our run:

```text
max difference from PyTorch: 2.8e-16
outputs changed by editing the last token: [0 0 0 0 0 1]
```

The mask sets future positions to −∞ before the softmax, so their weights are exactly zero. The second
check is the property the mask exists for: changing the last token changes only the last output.

**MC4. ROC-AUC and average precision.** *(Medium)* · `mc4_auc.py`

Compute ROC-AUC from ranks and average precision from a sorted list, and show how each responds to class
imbalance.

```python
import numpy as np
from scipy.stats import rankdata


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """P(a random positive outranks a random negative), ties counting one half (Mann-Whitney U)."""
    ranks = rankdata(score)                      # average ranks for ties
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Mean of the precision at the rank of each positive (scores assumed distinct)."""
    order = np.argsort(-score)
    hits = y[order]
    precision_at_k = np.cumsum(hits) / np.arange(1, len(y) + 1)
    return float(precision_at_k[hits == 1].mean())


if __name__ == "__main__":
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(0)
    for positives in (5000, 500, 50):                   # out of 10,000: 50%, 5%, 0.5%
        y = np.r_[np.ones(positives, int), np.zeros(10_000 - positives, int)]
        score = rng.normal(loc=1.5 * y)                 # the same classifier quality each time
        print(f"positives {positives / 100:>4.1f}%: ROC-AUC {roc_auc(y, score):.3f} "
              f"(sklearn {roc_auc_score(y, score):.3f})   average precision "
              f"{average_precision(y, score):.3f} (sklearn {average_precision_score(y, score):.3f})")
```

Output from our run:

```text
positives 50.0%: ROC-AUC 0.853 (sklearn 0.853)   average precision 0.852 (sklearn 0.852)
positives  5.0%: ROC-AUC 0.846 (sklearn 0.846)   average precision 0.345 (sklearn 0.345)
positives  0.5%: ROC-AUC 0.902 (sklearn 0.902)   average precision 0.083 (sklearn 0.083)
```

ROC-AUC uses the Mann–Whitney identity: the sum of the positives' ranks, minus its minimum possible value,
over the number of positive–negative pairs. Ties get average ranks, so a tied pair counts one half. The
scores are equally informative at every prevalence; only average precision shows how many false alarms
surround the rare positives (M5).

**MC5. K-means with k-means++ seeding.** *(Medium)* · `mc5_kmeans.py`

```python
import numpy as np


def kmeans(X: np.ndarray, k: int, rng: np.random.Generator, iters: int = 100) -> tuple[np.ndarray, float]:
    """Lloyd's algorithm with k-means++ seeding; returns labels and inertia."""
    centers = [X[rng.integers(len(X))]]
    for _ in range(k - 1):                               # k-means++: far points are likelier seeds
        d2 = ((X[:, None] - np.array(centers)[None]) ** 2).sum(-1).min(1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    centers = np.array(centers)
    for _ in range(iters):
        labels = ((X[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[labels == j].mean(0) if (labels == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    inertia = float(((X - centers[labels]) ** 2).sum())
    return labels, inertia


if __name__ == "__main__":
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(0)
    true_centers = np.array([[0, 0], [5, 5], [0, 6], [6, 0]])
    X = np.vstack([rng.normal(c, 1.0, (250, 2)) for c in true_centers])
    for k in (2, 3, 4, 5, 6):
        _, inertia = kmeans(X, k, rng)
        ref = KMeans(k, n_init=10, random_state=0).fit(X).inertia_
        print(f"k={k}: inertia {inertia:8.1f}   sklearn best of 10 runs {ref:8.1f}")
```

Output from our run:

```text
k=2: inertia   9738.4   sklearn best of 10 runs   9688.2
k=3: inertia   5145.5   sklearn best of 10 runs   5024.2
k=4: inertia   1981.7   sklearn best of 10 runs   1981.7
k=5: inertia   1849.3   sklearn best of 10 runs   1785.2
k=6: inertia   1631.0   sklearn best of 10 runs   1579.8
```

The data has four clusters. The error falls steeply up to k = 4 and slowly after it, the "elbow" of M9.
One run with k-means++ seeding matched scikit-learn's best of ten runs at k = 4, and landed in slightly
worse local minima elsewhere, which is why libraries restart several times.

**MC6. Confidence intervals and paired tests for evaluations.** *(Medium)* · `mc6_eval_stats.py`

Implement the Wilson interval for an accuracy and McNemar's test for two systems scored on the same items.

```python
import math

from scipy.stats import binomtest, chi2


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for an accuracy: stays inside [0, 1] and works near 0 and 1."""
    p = correct / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value: under no difference, each discordant item is a coin flip."""
    n, k = only_a + only_b, min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar_corrected(only_a: int, only_b: int) -> float:
    """Chi-square approximation with continuity correction (the version in the course's eval_stats)."""
    statistic = (abs(only_a - only_b) - 1) ** 2 / (only_a + only_b)
    return float(chi2.sf(statistic, df=1))


if __name__ == "__main__":
    for correct, n in [(487, 500), (500, 500), (3, 40)]:
        lo, hi = wilson(correct, n)
        ref = binomtest(correct, n).proportion_ci(method="wilson")
        p = correct / n
        se = math.sqrt(p * (1 - p) / n)
        print(f"{correct}/{n}: Wilson [{lo:.3f}, {hi:.3f}] (scipy [{ref.low:.3f}, {ref.high:.3f}]); "
              f"normal approximation [{p - 1.96 * se:.3f}, {p + 1.96 * se:.3f}]")
    for a, b in [(7, 12), (3, 197), (4, 246)]:
        print(f"discordant {a} vs {b}: McNemar p, corrected chi-square {mcnemar_corrected(a, b):.2g}, "
              f"exact {mcnemar_exact(a, b):.2g} (scipy {binomtest(a, a + b).pvalue:.2g})")
```

Output from our run:

```text
487/500: Wilson [0.956, 0.985] (scipy [0.956, 0.985]); normal approximation [0.960, 0.988]
500/500: Wilson [0.992, 1.000] (scipy [0.992, 1.000]); normal approximation [1.000, 1.000]
3/40: Wilson [0.026, 0.199] (scipy [0.026, 0.199]); normal approximation [-0.007, 0.157]
discordant 7 vs 12: McNemar p, corrected chi-square 0.36, exact 0.36 (scipy 0.36)
discordant 3 vs 197: McNemar p, corrected chi-square 2.1e-42, exact 1.7e-54 (scipy 1.7e-54)
discordant 4 vs 246: McNemar p, corrected chi-square 1.9e-52, exact 1.8e-67 (scipy 1.8e-67)
```

The normal approximation fails exactly where evaluations live: at 500 of 500 it claims certainty, and at 3
of 40 its interval goes below zero. Wilson's interval stays inside [0, 1]; 487 of 500 gives [0.956,
0.985], the interval reported for the 1,500-example adapter in §8.10. McNemar's test uses only the items
on which the two systems disagree. The course's tables report the continuity-corrected chi-square version;
the exact binomial version agrees in the middle (0.36 for 7 against 12, the loss-mask comparison of §8.3)
and differs only in the far tail, where both say the same thing.

**The tests.** `test_code03.py` (39 cases) compares MC1's loss, gradient and log-softmax with PyTorch on
random logits; MC3 with PyTorch's `scaled_dot_product_attention` on five random inputs; MC4 with
scikit-learn's `roc_auc_score`, including tied scores, and `average_precision_score`; MC6 with SciPy's
Wilson interval and binomial test; and checks that MC2 separates two clusters and MC5 recovers three
well-separated ones.

---

## Self-Check

| Topic | You are ready when you can… | Questions |
|---|---|---|
| Data and evaluation | Split without leakage, read a learning curve, compare against the base rate | M1–M3, M8 |
| Metrics | Choose a threshold from costs; pick ROC-AUC or average precision; explain calibration | M4–M6 |
| Model choice | Defend a probe, trees or fine-tuning for a given task | M7 |
| Unsupervised tools | Use k-means and PCA on embeddings and explain the elbow | M9 |
| Imbalance | Evaluate and improve a rare class | M10 |
| Training mechanics | Explain normalization, dropout, initialization, precision and divergence checks | M11–M15 |
| Representation | Explain contrastive training and distillation | M16, M18 |
| Efficiency | Explain FlashAttention, mixture of experts and checkpointing with memory numbers | M17, M19, M20 |
| Coding | Implement MC1–MC6 from a blank file and check each against a reference | MC1–MC6 |
