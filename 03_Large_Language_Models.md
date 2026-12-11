# Chapter 3 — Large Language Models: From Raw Data to a Deployed Model

> **Level 3 of 12** · Estimated time: 2 weeks (20–24 hours) · Prerequisites: Chapter 2 (tokenization,
> attention, the transformer block, the mini-GPT)
> **What you will build:** a Llama-style model written from scratch that loads real SmolLM2 weights and
> reproduces Hugging Face's output exactly; a sampler with temperature, top-k, top-p and min-p; a KV
> cache; a weight quantizer whose effect you measure on perplexity; a benchmark harness with confidence
> intervals; and a token-budget manager for conversations.

---

## Chapter at a Glance

Chapter 2 ended with a 0.8-million-parameter GPT trained on Shakespeare. Production LLMs use the same
design at a scale of billions of parameters and trillions of training tokens, plus a second phase of
training that turns a text predictor into an assistant. This chapter covers the full life cycle:
how raw data becomes a trained model, what the weights are and how much memory they need, how the
model turns logits into text, why it hallucinates, and the engineering that makes inference fast and
affordable. It closes with how to read benchmarks and how to choose between open-weight and
proprietary models.

All of this has direct engineering consequences:

- **Memory arithmetic** decides which GPU you need, how many concurrent users it can serve and how
  long their contexts can be.
- **Decoding settings** decide whether output is creative or repeatable, and why two identical
  requests can return different answers.
- **The KV cache, batching and quantization** decide throughput, latency and cost per token.
- **Alignment and hallucination** explain what the model will and will not reliably do, and therefore
  where you need retrieval, tools, validation and human review.
- **Benchmarks** feed model selection, but only if you understand contamination, saturation and the
  gap between a leaderboard and your own workload.

**Learning objectives.** By the end of this chapter you will be able to:

1. Describe every stage from web-scale data to a served assistant, and estimate pretraining compute
   with $C \approx 6ND$.
2. Implement a Llama-style decoder (RMSNorm, RoPE, GQA, SwiGLU) and explain mixture-of-experts layers.
3. Compute the memory needed for weights, KV cache and training, and size hardware from it.
4. Manage context windows: chat templates, token budgets, long-context limitations.
5. Turn logits into probabilities, log-probabilities, entropy and perplexity, and use them in applications.
6. Implement and choose between greedy, beam, temperature, top-k, top-p and min-p decoding.
7. Explain SFT, RLHF, DPO and reinforcement learning for reasoning, including their loss functions.
8. Explain the causes of hallucination, and detect and mitigate it.
9. Implement a KV cache and explain PagedAttention, continuous batching and speculative decoding.
10. Quantize weights, measure the quality cost, and choose among GPTQ, AWQ, GGUF, bitsandbytes and FP8.
11. Read benchmarks critically, run your own evaluation with confidence intervals, and choose between
    open-weight and proprietary models.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| The data-to-deployment pipeline; data quality and deduplication | **CORE** | High |
| Scaling laws and training compute ($6ND$, Chinchilla) | **CORE** | Medium |
| Llama-style architecture: RMSNorm, RoPE, GQA, SwiGLU | **CORE** | High |
| Mixture of experts | **ADVANCED** | Medium |
| Memory math: weights, KV cache, training | **CORE** | High |
| Context windows, chat templates, long-context behaviour | **CORE** | High |
| Logits, log-probabilities, entropy, perplexity | **CORE** | High |
| Decoding: greedy, beam, temperature, top-k, top-p, min-p | **CORE** | High |
| SFT, RLHF, DPO | **CORE** | High |
| RL for reasoning (GRPO, verifiable rewards) | **ADVANCED** | Medium |
| Hallucination: causes, detection, mitigation | **CORE** | High |
| KV caching, PagedAttention, continuous batching | **CORE** | High |
| Quantization: INT8/INT4/FP8, GPTQ, AWQ, GGUF | **CORE** | High |
| Speculative decoding, disaggregated serving | **ADVANCED** | Medium |
| Benchmarks and contamination | **CORE** | High |
| Open-weight versus proprietary models | **CORE** | High |
| Multi-head latent attention, hybrid architectures | **RESEARCH** | Low |

---

## 3.1 From Raw Data to a Deployed LLM

An LLM is the output of a long pipeline, and most of the quality comes from parts that have nothing
to do with the architecture. Two diagrams split the journey into its two halves.

```mermaid
flowchart TB
    subgraph S1["Data preparation"]
        direction LR
        A["Raw sources<br/>web, code, books,<br/>papers, licensed"] --> B["Extraction<br/>HTML → text,<br/>language ID"]
        B --> C["Filtering<br/>heuristics, quality<br/>classifiers, PII"]
        C --> D["Deduplication<br/>exact hashes,<br/>MinHash"]
        D --> E["Decontamination<br/>remove benchmark<br/>overlap"]
    end
    subgraph S2["Training"]
        direction LR
        F["Data mixture<br/>domain weights,<br/>epochs per source"] --> G["Tokenizer<br/>training (§2.3)"]
        G --> H["Pretraining<br/>next-token prediction,<br/>trillions of tokens"]
        H --> I["Mid-training<br/>long context, code,<br/>math, annealing"]
        I --> J["Base model"]
    end
    S1 --> S2
```

*Figure 3.1 — The first half of the journey: from raw text to a base model. Most of the engineering
effort sits in the data stages.*

```mermaid
flowchart TB
    subgraph S1["Post-training"]
        direction LR
        K["Base model<br/>(completes text)"] --> L["Supervised<br/>fine-tuning"]
        L --> M["Preference<br/>optimization<br/>(RLHF or DPO)"]
        M --> N["RL with<br/>verifiable rewards"]
        N --> O["Safety training,<br/>evaluation,<br/>red teaming"]
    end
    subgraph S2["Release and operation"]
        direction LR
        P["Packaging<br/>weights, tokenizer,<br/>chat template, card"] --> Q["Serving<br/>engine, API,<br/>autoscaling"]
        Q --> R["Monitoring<br/>quality, cost, abuse,<br/>new training data"]
    end
    S1 --> S2
```

*Figure 3.2 — The second half: post-training turns a base model into an assistant, then packaging
and serving put it in front of users. Monitoring supplies the data for the next round of
post-training.*

Read Figure 3.1 as a funnel. Each stage discards text, and a modern pipeline keeps only a small
fraction of what it crawls. Figure 3.2 is where a text predictor becomes something that follows
instructions, and where your engineering work begins if you deploy open-weight models.

### Stage 1: Data collection

Pretraining corpora mix many sources. Web crawls, most often derived from Common Crawl, provide
scale. Source code provides structure and reasoning patterns. Books, academic papers and
encyclopedic text provide depth, and mathematical and multilingual data fill specific gaps.
Increasingly, corpora also include licensed proprietary data and **synthetic data** generated by
other models. Each source carries legal and ethical questions: copyright and licensing, website
opt-outs, and personal data. These are why data governance is a real job at model labs.

### Stage 2: Cleaning, filtering and deduplication

Raw web text is mostly navigation menus, boilerplate, spam, machine-generated pages and near-copies of
the same content. The main cleaning steps are:

- **Extraction.** Convert HTML to text while dropping menus, footers and ads, then identify the
  language of each document.
- **Heuristic filters.** Rules such as minimum word counts, maximum ratios of symbols or repeated
  lines, and "ends with punctuation" checks remove low-quality pages cheaply.
- **Model-based quality filters.** A classifier scores documents for quality. FineWeb-Edu (Penedo et
  al., 2024) trained a classifier on educational-value labels produced by an LLM and used it to
  select an educational subset of about 1.3 trillion tokens from the 15-trillion-token FineWeb corpus.
- **Safety filters.** PII removal, toxicity filtering and removal of known harmful content.
- **Deduplication.** Duplicated text wastes compute and encourages memorization. Exact duplicates are
  found with hashes. Near-duplicates, such as the same article with a different header, are found with
  **MinHash**.
- **Decontamination.** Documents that overlap with benchmark test sets are removed, so that later
  benchmark scores measure ability rather than memory (§3.12).

MinHash is worth understanding, because the same technique deduplicates documents in RAG ingestion
pipelines (§6.5). It estimates the **Jaccard similarity** of two documents, $|A \cap B| / |A \cup B|$
over their sets of word $n$-grams ("shingles"), without comparing the sets directly:

```python
import hashlib
import random
import re


def shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def h64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def minhash_signature(s: set[str], num_perm: int = 128, seed: int = 1) -> list[int]:
    rnd = random.Random(seed)
    prime = (1 << 61) - 1                                   # a Mersenne prime larger than any 60-bit hash
    params = [(rnd.randrange(1, prime), rnd.randrange(0, prime)) for _ in range(num_perm)]
    hashed = [h64(x) for x in s]
    return [min((a * h + b) % prime for h in hashed) for a, b in params]   # one "permutation" per (a, b)


def estimate(sig1, sig2) -> float:
    return sum(a == b for a, b in zip(sig1, sig2)) / len(sig1)


doc = ("Our refund policy allows customers to return any unused product within thirty days of delivery "
       "for a full refund. Items must be returned in their original packaging with the receipt. "
       "Refunds are issued to the original payment method within five business days.")
near = doc.replace("thirty days", "30 days").replace("five business days", "5 business days")
other = ("The quarterly report shows revenue growth in the enterprise segment, driven by new contracts "
         "in the healthcare and logistics sectors, while consumer revenue remained flat.")
S = {name: shingles(t) for name, t in [("doc", doc), ("near", near), ("other", other)]}
sig = {name: minhash_signature(s) for name, s in S.items()}
for a, b in [("doc", "near"), ("doc", "other")]:
    print(f"{a} vs {b:5}: true Jaccard = {jaccard(S[a], S[b]):.3f}   MinHash estimate (128 perms) = {estimate(sig[a], sig[b]):.3f}")
```

Expected output:

```text
doc vs near : true Jaccard = 0.652   MinHash estimate (128 perms) = 0.617
doc vs other: true Jaccard = 0.000   MinHash estimate (128 perms) = 0.000
```

The key fact: for one random hash function, the probability that two sets have the same *minimum*
hash equals their Jaccard similarity. With 128 hash functions, the fraction of matching minimums
estimates it, here 0.617 against the true 0.652. Each document is reduced to a fixed signature of 128
integers whatever its length. Production systems add **locality-sensitive hashing** (LSH): signatures
are split into bands, and only documents that collide in at least one band are compared, which turns
an all-pairs comparison over billions of documents into a near-linear one.

### Stage 3: The data mixture and the tokenizer

The cleaned sources are combined in chosen proportions. High-quality sources such as curated text,
code and math are often *upsampled*, meaning seen several times, while bulk web text is seen once.
These mixture weights are among the most consequential and closely guarded decisions in LLM
training. The tokenizer (§2.3) is trained on a sample of this mixture, which is why a tokenizer
reflects the language balance of its training data.

### Stage 4: Pretraining

Pretraining is next-token prediction, the objective you used to train the mini-GPT in §2.14, at enormous scale: thousands of GPUs running for weeks,
with the model sharded across devices (data, tensor and pipeline parallelism; Chapter 8 introduces
DDP and FSDP), BF16 mixed precision (§1.8), frequent checkpoints, and engineering to recover from loss
spikes and hardware failures.

**Training compute.** A forward pass costs about $2N$ floating-point operations per token for a model
with $N$ parameters, and the backward pass about twice that, so training on $D$ tokens costs

$$
C \approx 6ND \ \text{FLOPs}.
$$

```python
def train_flops(n_params: float, n_tokens: float) -> float:
    return 6 * n_params * n_tokens

for label, N, D in [("7B, Chinchilla-optimal (20 tokens/param)", 7e9, 140e9),
                    ("8B on 15T tokens", 8e9, 15e12),
                    ("70B on 15T tokens", 70e9, 15e12)]:
    C = train_flops(N, D)
    gpu_hours = C / (989e12 * 0.40) / 3600        # H100 dense BF16 peak 989 TFLOPS at 40% utilization
    print(f"{label:42} C = {C:.2e} FLOPs -> {gpu_hours:12,.0f} H100-hours at 40% MFU")
```

Expected output:

```text
7B, Chinchilla-optimal (20 tokens/param)   C = 5.88e+21 FLOPs ->        4,129 H100-hours at 40% MFU
8B on 15T tokens                           C = 7.20e+23 FLOPs ->      505,561 H100-hours at 40% MFU
70B on 15T tokens                          C = 6.30e+24 FLOPs ->    4,423,660 H100-hours at 40% MFU
```

**Model FLOPs utilization (MFU)** is the fraction of the hardware's peak throughput a training run
actually achieves; 40% is a good figure for large runs. Treat the estimate as a lower bound. Meta's
model card for Llama 3 reports about 1.3 million H100 GPU-hours for the 8B model and 6.4 million for
the 70B model, both trained on over 15 trillion tokens. Real runs lose time to lower utilization,
failures, restarts and evaluation. The formula still gets you within a small factor, which is what
you need for budgeting.

**Scaling laws.** Kaplan et al. (2020) showed that loss falls as a smooth power law in parameters,
data and compute. Hoffmann et al. (2022), the "Chinchilla" paper, found that for a *fixed training
budget*, parameters and tokens should grow together, at roughly **20 training tokens per
parameter**. Modern practice deliberately violates this. An 8B model trained on 15 trillion tokens
has seen nearly 1,900 tokens per parameter. The reason is economic: training is paid once, but
inference is paid on every request for the model's whole life. A smaller model trained far longer
costs more to train than a compute-optimal one of the same quality, but less to serve.

> [!NOTE]
> Learning-rate schedules matter at this scale. Besides warmup plus cosine decay (§1.8), many recent
> runs use *warmup–stable–decay* schedules, holding a constant rate and decaying at the end. The final
> decay phase is often run on the highest-quality data ("annealing"), which measurably improves the
> final model.

### Stage 5: Mid-training

Between pretraining and post-training, many labs run additional phases on targeted data: long
documents to extend the context window (§3.4), or upweighted code, math and multilingual text. This
stage is sometimes called *continued pretraining*. The same technique lets companies adapt an
open-weight model to a domain, such as legal or medical text, before instruction tuning (§8.2).

### Stage 6: Post-training

A **base model** continues text. Given "What is the capital of France?" it might continue with more
quiz questions rather than an answer. **Post-training** turns it into an assistant: supervised
fine-tuning on demonstrations, preference optimization, and reinforcement learning, detailed in §3.7.
Post-training uses far less compute than pretraining, but it decides how the model behaves: its
format, tone, helpfulness, refusals and reasoning style.

### Stages 7 and 8: Evaluation, packaging and deployment

Before release, models are evaluated on capability benchmarks (§3.12) and red-teamed for safety. A
released open-weight model is a **checkpoint directory**. Here is the real one for SmolLM2-135M-Instruct,
a small open model from Hugging Face that this chapter uses for its experiments:

```text
  all_results.json                  0.00 MB
  config.json                       0.00 MB      architecture hyperparameters (§3.2)
  eval_results.json                 0.00 MB
  generation_config.json            0.00 MB      default decoding settings (§3.6)
  merges.txt                        0.47 MB      BPE merge rules (§2.3)
  model.safetensors               269.06 MB      the weights
  special_tokens_map.json           0.00 MB
  tokenizer.json                    2.10 MB      the complete fast tokenizer
  tokenizer_config.json             0.00 MB      includes the chat template (§3.4)
  train_results.json                0.00 MB
  trainer_state.json                0.06 MB
  vocab.json                        0.80 MB
```

The weights file is 269 MB because 134.5 million parameters are stored in BF16 at 2 bytes each.
**Safetensors** is the standard weight format: a JSON header followed by raw tensor bytes. Unlike
Python pickle files, loading it cannot execute code, which matters when you download weights from
the internet. Deployment then adds a serving engine (§3.11), quantized variants (§3.10), an
API layer, and monitoring (Chapters 11 and 12).

---

## 3.2 GPT Architecture in Depth

Chapter 2 built a GPT-2-style model. Current open-weight LLMs such as Llama, Mistral, Qwen and SmolLM2
keep the same skeleton, a stack of pre-norm decoder blocks, but change four components. The table
compares GPT-2 small with SmolLM2-135M, a model of almost the same size:

| Component | GPT-2 small (2019) | SmolLM2-135M (2024) | Why it changed |
|-----------|--------------------|---------------------|----------------|
| Layers × width | 12 × 768 | 30 × 576 | Deeper and narrower at similar size |
| Normalization | LayerNorm (with bias) | RMSNorm | Cheaper, equally effective |
| Position information | Learned table, 1,024 positions | RoPE, $\theta = 100{,}000$, 8,192 positions | Relative positions, longer context (§2.10) |
| Attention heads | 12 query, 12 key/value | 9 query, 3 key/value (GQA) | 3× smaller KV cache (§2.8) |
| MLP | GELU, $768 \to 3072 \to 768$ | SwiGLU, $576 \to 1536 \to 576$, three matrices | Better quality for the same compute |
| Biases in linear layers | Yes | No | Simpler; better training stability at scale |
| Vocabulary | 50,257 | 49,152 | |
| Parameters | 124.4M | 134.5M | |

### Inspecting a real model

```python
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32)
cfg = model.config
print(type(model).__name__, cfg.model_type, cfg.rope_parameters)
groups = {}
for name, p in model.named_parameters():
    key = ("token embeddings" if "embed_tokens" in name else "attention (q, k, v, o)" if "self_attn" in name
           else "MLP (gate, up, down)" if "mlp" in name else "RMSNorm weights")
    groups[key] = groups.get(key, 0) + p.numel()
total = sum(groups.values())
for k, v in groups.items():
    print(f"{k:24} {v:>12,} {v / total:7.1%}")
print(f"{'total':24} {total:>12,}")
for n, p in model.model.layers[0].named_parameters():
    print(f"  layers.0.{n:32} {tuple(p.shape)}")
```

Expected output:

```text
LlamaForCausalLM llama {'rope_theta': 100000, 'rope_type': 'default'}
token embeddings           28,311,552   21.0%
attention (q, k, v, o)     26,542,080   19.7%
MLP (gate, up, down)       79,626,240   59.2%
RMSNorm weights                35,136    0.0%
total                     134,515,008
  layers.0.self_attn.q_proj.weight          (576, 576)
  layers.0.self_attn.k_proj.weight          (192, 576)
  layers.0.self_attn.v_proj.weight          (192, 576)
  layers.0.self_attn.o_proj.weight          (576, 576)
  layers.0.mlp.gate_proj.weight             (1536, 576)
  layers.0.mlp.up_proj.weight               (1536, 576)
  layers.0.mlp.down_proj.weight             (576, 1536)
  layers.0.input_layernorm.weight           (576,)
  layers.0.post_attention_layernorm.weight  (576,)
```

SmolLM2 uses the `llama` architecture, so everything below applies to the whole Llama family. Three
observations:

- **GQA is visible in the shapes.** `q_proj` produces $9 \times 64 = 576$ values per token, but
  `k_proj` and `v_proj` produce only $3 \times 64 = 192$: three query heads share each key/value head.
- **The MLP holds 59% of the parameters**, as §2.9 predicted, even with the SwiGLU hidden width
  reduced to $1536 \approx 2.67 \times 576$.
- **There are no bias vectors at all.** The only small parameters are the RMSNorm scales.

In Transformers v5, the RoPE settings live in `config.rope_parameters` (here a base $\theta$ of
100,000 with the default rotation scheme). Context-extended models put their scaling method in the
same dictionary.

### A Llama-style decoder from scratch, verified against real weights

The best way to understand the modern block is to write it and prove that it is exact. The
implementation below uses the same attribute names as the Hugging Face checkpoint, so the real
SmolLM2 weights load straight into it:

```python
"""llama_from_scratch.py — a Llama-style decoder (RMSNorm, RoPE, GQA, SwiGLU) that loads real weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms_inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)   # 1 / sqrt(mean(x^2) + eps)
        return self.weight * (x * rms_inv)


def rope_tables(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)   # (head_dim/2,)
    angles = torch.outer(torch.arange(seq_len).float(), inv_freq)                 # (T, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)                                  # "rotate-half" layout
    return angles.cos(), angles.sin()                                             # (T, head_dim) each


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)              # pair dimension i with dimension i + head_dim/2
    return torch.cat([-x2, x1], dim=-1)


class Attention(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.q_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv_heads * head_dim, bias=False)    # GQA: fewer K/V heads
        self.v_proj = nn.Linear(d, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)     # (B, h, T, hd)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, h_kv, T, hd)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin       # RoPE on queries and keys only
        k = k * cos + rotate_half(k) * sin
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hd = cfg.hidden_size // cfg.num_attention_heads
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, hd)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class LlamaFromScratch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)                 # attribute names mirror the Hugging Face checkpoint
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight          # tied embeddings

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        hd = self.cfg.hidden_size // self.cfg.num_attention_heads
        cos, sin = rope_tables(idx.shape[1], hd, self.cfg.rope_parameters["rope_theta"])
        x = self.model.embed_tokens(idx)
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        return self.lm_head(self.model.norm(x))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(repo)
    hf = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    ours = LlamaFromScratch(hf.config).eval()
    missing, unexpected = ours.load_state_dict(hf.state_dict(), strict=False)
    print("missing:", missing, "| unexpected:", unexpected)
    ids = tok("The key-value cache stores the keys and values of", return_tensors="pt")["input_ids"]
    ref, mine = hf(ids).logits, ours(ids)
    print("logits shape:", tuple(mine.shape), "| max |ours - HF| =", f"{(ref - mine).abs().max().item():.2e}")
    print("next token (ours):", repr(tok.decode(mine[0, -1].argmax())),
          "| next token (HF):", repr(tok.decode(ref[0, -1].argmax())))
```

Expected output:

```text
missing: [] | unexpected: []
logits shape: (1, 11, 49152) | max |ours - HF| = 0.00e+00
next token (ours): ' a' | next token (HF): ' a'
```

About 120 lines of PyTorch reproduce a production model's output exactly, with zero difference in
any of the 540,672 logits. Every weight found its place (no missing or unexpected keys). A model
"architecture" is a small amount of code; the value lies in the trained weights.

**Line by line, what differs from Chapter 2.**

- **`RMSNorm`** divides by the root mean square of the vector and multiplies by a learned scale.
  Unlike LayerNorm it neither subtracts the mean nor adds a bias (§1.10). It is cheaper and works
  as well (Zhang and Sennrich, 2019).
- **`rope_tables` and `rotate_half`** implement RoPE in the *rotate-half* layout used by Hugging Face
  Llama models: dimension $i$ is paired with dimension $i + d/2$, not with its neighbour as in §2.10.
  The two layouts are mathematically equivalent, but weights trained with one give wrong results
  with the other, a classic bug when porting models between frameworks.
- **The rotation `q * cos + rotate_half(q) * sin`** is the 2-D rotation of §2.10 applied to all
  dimension pairs at once. It is applied to queries and keys, never values, inside every layer.
- **`Attention`** has separate `k_proj` and `v_proj` sized for 3 key/value heads, and
  `enable_gqa=True` lets the fused kernel share each of them across 3 query heads (§2.8).
- **`SwiGLU`** computes $W_{\text{down}}(\operatorname{SiLU}(W_{\text{gate}}\mathbf{x}) \odot W_{\text{up}}\mathbf{x})$:
  the gate branch decides, per hidden unit, how much of the up-projection passes through.
- **`DecoderLayer`** is the same pre-norm residual block as GPT-2 (§2.9). Only its components changed.

```mermaid
flowchart TB
    X["Residual stream x<br/>(B, T, 576)"] --> N1["RMSNorm"]
    N1 --> QKV["q_proj → 9 heads × 64<br/>k_proj, v_proj → 3 heads × 64"]
    QKV --> R["RoPE rotation<br/>on Q and K"]
    R --> SDPA["Causal attention<br/>3 query heads per K/V head"]
    SDPA --> O["o_proj<br/>576 → 576"]
    O --> A1(("+"))
    X --> A1
    A1 --> N2["RMSNorm"]
    N2 --> G["gate_proj and up_proj<br/>576 → 1536 each"]
    G --> S["SiLU(gate) ⊙ up"]
    S --> D["down_proj<br/>1536 → 576"]
    D --> A2(("+"))
    A1 --> A2
    A2 --> Y["Residual stream x′"]
```

*Figure 3.3 — One SmolLM2 (Llama-architecture) decoder layer with its real dimensions. The model
stacks 30 of these.*

Figure 3.3 is the layer you will meet, with different sizes, in nearly every open-weight model you
deploy. Its two residual additions are the same as in Figure 2.10. What changed is inside the boxes:
RMSNorm, rotary positions applied after the projections, grouped key/value heads, and a gated MLP.

### Mixture-of-experts layers *(ADVANCED)*

A **mixture-of-experts (MoE)** layer replaces the single MLP with many expert MLPs and a **router** that
sends each token to a few of them (§2.9). Here is a minimal but complete implementation:

```python
import torch
import torch.nn as nn


class MoE(nn.Module):
    def __init__(self, d: int, hidden: int, n_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(d, n_experts, bias=False)                  # scores every expert per token
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, d))
                                      for _ in range(n_experts)])

    def forward(self, x: torch.Tensor):                                     # x: (tokens, d)
        weights, chosen = self.router(x).softmax(-1).topk(self.top_k, dim=-1)   # (tokens, k) each
        weights = weights / weights.sum(-1, keepdim=True)                  # renormalize over the k chosen
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            token_idx, slot = (chosen == e).nonzero(as_tuple=True)         # tokens routed to expert e
            if token_idx.numel():
                out[token_idx] += weights[token_idx, slot, None] * expert(x[token_idx])
        return out, chosen


torch.manual_seed(0)
moe = MoE(d=64, hidden=256, n_experts=8, top_k=2)
x = torch.randn(1000, 64)
y, chosen = moe(x)
counts = torch.bincount(chosen.flatten(), minlength=8)
total = sum(p.numel() for p in moe.parameters())
per_expert = sum(p.numel() for p in moe.experts[0].parameters())
active = moe.router.weight.numel() + 2 * per_expert
print("output", tuple(y.shape), "| tokens per expert:", counts.tolist())
print(f"total parameters {total:,} | active per token {active:,} ({active / total:.0%})")
```

Expected output:

```text
output (1000, 64) | tokens per expert: [248, 251, 240, 235, 228, 281, 252, 265]
total parameters 265,216 | active per token 66,688 (25%)
```

Each token is processed by only 2 of the 8 experts, so it uses a quarter of the layer's parameters.
This is the MoE bargain: **total parameters** (capacity, knowledge) grow with the number of experts,
while **active parameters** (compute per token) grow only with $k$. Published examples:

| Model | Total parameters | Active per token |
|-------|------------------|------------------|
| Mixtral 8x7B | ~47B | ~13B (top-2 of 8 experts) |
| Qwen3-30B-A3B | ~30B | ~3B |
| gpt-oss-120b | ~117B | ~5.1B |
| DeepSeek-V3 | 671B | 37B |

In this random, untrained example the load happens to be balanced (228–281 tokens per expert). Real
training needs an **auxiliary load-balancing loss**, or a bias-adjustment scheme such as the one used
by DeepSeek-V3, because a router left alone collapses onto a few favourite experts. MoE also changes
deployment: *all* experts must be in GPU memory even though each token uses few of them. A 117B-total
model therefore needs the memory of a large model, while its per-token compute, and much of its
speed, resembles a 5B model's. Large MoE models are usually served with **expert parallelism**, which
places different experts on different GPUs.

### Other variations you will meet *(RESEARCH)*

- **Sliding-window attention.** Each token attends only to the last $W$ tokens, which bounds the KV
  cache. Mistral 7B used $W = 4096$, and some models interleave local and global attention layers.
- **Multi-head latent attention (MLA).** DeepSeek-V2 and V3 compress keys and values into a small
  latent vector per token, shrinking the KV cache further than GQA.
- **Hybrid layers.** Some recent open-weight models interleave attention with linear-time layers
  (§2.1) to cut long-context cost.

> [!IMPORTANT]
> **Interview focus:** "How does a Llama-style block differ from the original transformer?" Name all
> five changes: pre-norm with RMSNorm, RoPE inside attention, GQA, SwiGLU, and no biases. Give the reason
> for each. Then be ready for MoE: total versus active parameters, routing, load balancing, and why MoE
> saves compute but not memory.

---

## 3.3 Parameters, Weights and Memory Math

GPU memory is the binding constraint of LLM deployment, and you can calculate most of it on paper.

### Memory for weights

Weights take $N \times$ bytes per parameter:

```python
BYTES = {"FP32": 4, "BF16/FP16": 2, "FP8/INT8": 1, "INT4": 0.5}
print(f"{'params':>8} " + " ".join(f"{k:>10}" for k in BYTES))
for n in (1e9, 8e9, 70e9, 405e9):
    print(f"{n / 1e9:>7.0f}B " + " ".join(f"{n * b / 1e9:>8.1f}GB" for b in BYTES.values()))
```

Expected output:

```text
  params       FP32  BF16/FP16   FP8/INT8       INT4
      1B      4.0GB      2.0GB      1.0GB      0.5GB
      8B     32.0GB     16.0GB      8.0GB      4.0GB
     70B    280.0GB    140.0GB     70.0GB     35.0GB
    405B   1620.0GB    810.0GB    405.0GB    202.5GB
```

Models are trained and released in BF16, so "2 bytes per parameter" is the default. An 8B model needs
16 GB just for weights, which does not fit a 16 GB GPU once anything else is added. A 70B model needs
140 GB, so it needs at least two 80 GB GPUs unless quantized. Quantized formats (§3.10) store a little
more than the table shows, because each group of weights also stores a scale.

### Memory for the KV cache

During generation, every layer caches the key and value vectors of every token so far (§3.9). From
§2.8, per token and per sequence:

$$
\text{KV bytes per token} = 2 \times L \times n_{kv} \times d_{\text{head}} \times \text{bytes per value}
$$

```python
def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch=1, bytes_per_value=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_value * tokens * batch

for label, L, kvh, hd in [("Llama-3-8B-like (32 layers, 8 KV heads, d=128)", 32, 8, 128),
                          ("same model without GQA (32 KV heads)", 32, 32, 128),
                          ("Llama-3-70B-like (80 layers, 8 KV heads, d=128)", 80, 8, 128)]:
    per_tok = kv_cache_bytes(L, kvh, hd, 1)
    print(f"{label:48} {per_tok / 1024:6.0f} KiB/token | 8k ctx {kv_cache_bytes(L, kvh, hd, 8192) / 2**30:5.1f} GiB"
          f" | 128k ctx {kv_cache_bytes(L, kvh, hd, 131072) / 2**30:5.1f} GiB | 32 x 8k {kv_cache_bytes(L, kvh, hd, 8192, 32) / 2**30:5.1f} GiB")
```

Expected output:

```text
Llama-3-8B-like (32 layers, 8 KV heads, d=128)      128 KiB/token | 8k ctx   1.0 GiB | 128k ctx  16.0 GiB | 32 x 8k  32.0 GiB
same model without GQA (32 KV heads)                512 KiB/token | 8k ctx   4.0 GiB | 128k ctx  64.0 GiB | 32 x 8k 128.0 GiB
Llama-3-70B-like (80 layers, 8 KV heads, d=128)     320 KiB/token | 8k ctx   2.5 GiB | 128k ctx  40.0 GiB | 32 x 8k  80.0 GiB
```

Two facts stand out. First, at long contexts the cache can exceed the weights: one 128k-token sequence
on the 8B model needs 16 GiB of cache, as much as the BF16 weights. Second, GQA is what makes serving
practical. Without it, 32 concurrent 8k-token users would need 128 GiB of cache instead of 32 GiB.

### Worked example: what fits on one 24 GB GPU?

Suppose you serve an 8B Llama-class model on a GPU with 24 GB of memory.

- **BF16 weights:** 16 GB. Reserve roughly 1–2 GB for the CUDA context, activations and fragmentation,
  which leaves about 6 GiB for the KV cache. At 128 KiB per token that is $6 \times 2^{20} / 128 = 49{,}152$
  tokens *in total*: for example, six concurrent users with 8k-token contexts.
- **4-bit weights** (about 5 GB including scales and unquantized layers): about 17 GiB remains for cache,
  roughly 139,000 tokens, or about 2.8 times the concurrency.

That arithmetic is the whole business case for quantization and GQA in self-hosted deployments.
Serving engines such as vLLM report exactly this number at startup: how many tokens of KV cache fit in
the memory left after loading the weights.

### Memory for training and fine-tuning

Training needs much more than inference (§1.8). With mixed-precision AdamW, each parameter needs about
16 bytes: BF16 weights and gradients plus FP32 master weights and two optimizer moments. On top of
that come the activations saved for the backward pass, which grow with batch size and sequence
length. A full fine-tune of an 8B model therefore needs about $8 \times 10^9 \times 16 = 128$ GB before
activations, which means multiple GPUs. This is why parameter-efficient methods such as LoRA and
QLoRA, which freeze the base weights and train small adapters (Chapter 8), dominate fine-tuning outside
large labs.

| Scenario (8B model) | Approximate memory | Typical hardware |
|---------------------|--------------------|------------------|
| Inference, BF16, short contexts | 16 GB + KV cache | One 24 GB GPU |
| Inference, 4-bit | ~5 GB + KV cache | Consumer GPU, or CPU/Apple silicon with llama.cpp |
| Full fine-tuning, mixed-precision AdamW | ~128 GB + activations | Several 80 GB GPUs with FSDP or ZeRO |
| LoRA on BF16 base | ~16 GB + adapters, optimizer state for adapters, activations | One 24–48 GB GPU |
| QLoRA on 4-bit base | ~5 GB + adapters + activations | One 16–24 GB GPU (free Colab T4 for small models) |

> [!IMPORTANT]
> **Interview focus:** "How much GPU memory do you need to serve a 70B model for 50 concurrent users
> with 4k-token contexts?" Weights: 140 GB in BF16, or about 35–40 GB at 4 bits. KV cache:
> $320\text{ KiB} \times 4096 \times 50 \approx 62.5$ GiB in FP16. Then choose: two 80 GB GPUs with
> BF16 weights and tensor parallelism, or one 80 GB GPU with 4-bit weights and an FP8 KV cache.
> Showing the formula matters more than the exact number.

---

## 3.4 Tokens, Context Windows and Long Context

### What the context window is

The **context window** is the maximum number of tokens the model processes in one sequence: the prompt
*plus* everything it generates. Providers also cap output separately (`max_tokens` or
`max_output_tokens`). You must therefore always budget:

$$
\text{prompt tokens} + \text{maximum output tokens} \le \text{context window}.
$$

### Chat templates: the tokens you do not see

Chat models are trained on conversations serialized with special tokens marking each role. The
serialization rule is the **chat template**, shipped in `tokenizer_config.json`. Using the wrong
template, or none, silently degrades an open-weight model.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
messages = [{"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "What is a KV cache?"}]
print(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
print("prompt tokens:", inputs["input_ids"].shape[1], "| content-only tokens:",
      len(tok("You are a concise assistant.What is a KV cache?", add_special_tokens=False)["input_ids"]))
```

Expected output:

```text
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is a KV cache?<|im_end|>
<|im_start|>assistant

prompt tokens: 27 | content-only tokens: 13
```

The template more than doubles this short exchange, from 13 tokens of content to 27. Every message
carries role markers, and `add_generation_prompt=True` appends the `<|im_start|>assistant` header that
cues the model to answer. Provider APIs apply their own templates server-side, which is one reason
billed input tokens exceed your own count of the text (§2.3). In Transformers v5,
`apply_chat_template(..., tokenize=True)` (the default) returns a `BatchEncoding` with `input_ids` and
`attention_mask`, so the result can be passed straight to `model.generate(**inputs)`.

### What fills the context in a real application

In production the user's message is often the smallest part of the prompt:

```mermaid
pie showData
    "System prompt and policies" : 1200
    "Tool definitions" : 1800
    "Conversation history" : 3000
    "Retrieved passages" : 6000
    "User message" : 200
```

*Figure 3.4 — An illustrative input budget for a retrieval-augmented assistant. The proportions are an
example, not a measurement; measure your own with your provider's token counter.*

The point of Figure 3.4 is that most input tokens are *your* tokens: instructions, tool schemas,
history and retrieved context. They dominate cost and latency, so you engineer them: prompt caching
for the stable prefix (§11.6), tool selection so that only relevant schemas are sent (§9.3), history
management, and careful retrieval (Chapter 6).

### Managing conversation history

A conversation grows with every turn and eventually overflows the window. The simplest production
strategy keeps the system prompt and the newest turns, and drops the oldest exchanges first:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")


def n_tokens(messages) -> int:
    return len(tok.apply_chat_template(messages, add_generation_prompt=True)["input_ids"])


def fit_to_budget(messages, context_window: int, reserve_for_output: int):
    """Keep the system message and the newest turns; drop the oldest user/assistant turns first."""
    budget = context_window - reserve_for_output
    system, history = messages[:1], messages[1:]
    while history and n_tokens(system + history) > budget:
        history = history[2:] if len(history) > 2 else history[1:]       # drop one exchange at a time
    if n_tokens(system + history) > budget:
        raise ValueError("The system prompt and latest message alone exceed the budget")
    return system + history


conversation = [{"role": "system", "content": "You are a support assistant for an online bookstore."}]
for i in range(1, 9):
    conversation.append({"role": "user", "content": f"Question {i}: can you tell me about order {1000 + i}?"})
    conversation.append({"role": "assistant", "content": f"Order {1000 + i} shipped on day {i} and arrives in three days."})
conversation.append({"role": "user", "content": "And what about my newest order?"})
print("full conversation:", len(conversation), "messages,", n_tokens(conversation), "tokens")
kept = fit_to_budget(conversation, context_window=256, reserve_for_output=64)
print("after fitting to 256 - 64:", len(kept), "messages,", n_tokens(kept), "tokens; first kept user turn:",
      repr(kept[1]["content"][:12]))
```

Expected output:

```text
full conversation: 18 messages, 383 tokens
after fitting to 256 - 64: 8 messages, 163 tokens; first kept user turn: 'Question 6: '
```

The function counts tokens with the real chat template rather than estimating, reserves room for the
answer, and removes whole exchanges so the model never sees an assistant reply without its question.
Dropping old turns loses information, so long-running assistants combine it with **summarization**
(replace old turns with a running summary) and **retrieval over history** (store past turns and fetch
the relevant ones). Chapter 9 (§9.8) develops these memory strategies for agents.

### Long context: advertised versus effective

Context windows have grown from 2,048 tokens (GPT-3) to hundreds of thousands, and some current
models accept a million tokens. Three caveats apply.

1. **Cost and latency grow with length.** Prefill compute grows with the square of the prompt length in
   attention and linearly elsewhere, and the KV cache grows linearly (§3.3). A 200k-token prompt is
   expensive even when only a few sentences matter.
2. **Position matters.** Liu et al. (2023), in *Lost in the Middle*, found that models used information
   placed at the beginning or end of a long context more reliably than information in the middle.
   Newer models have improved, but you should test your own model rather than assume.
3. **Effective context is shorter than advertised.** Benchmarks such as RULER (Hsieh et al., 2024) go
   beyond simple "needle in a haystack" retrieval to multi-hop tracing and aggregation. They found that
   many models degrade well before their advertised limits.

Context windows are extended during mid-training with the RoPE scaling methods previewed in §2.10:
position interpolation, NTK-aware scaling and YaRN, followed by training on long documents. In a
Hugging Face config, the method appears in `rope_parameters` (for example a `rope_type` of `"yarn"`
with a scaling factor).

**Long context or retrieval?** They are complements, not substitutes. Long context is simple and handles
questions that need a whole document at once. Retrieval is cheaper per query, scales to corpora far
beyond any window, supports access control per document, and gives citations. Chapter 6 (§6.21)
compares them, and most production systems use retrieval to choose *what* enters a long context.

> [!TIP]
> Put stable content (system prompt, tool definitions, reference documents) at the *start* of the
> prompt and variable content (the user's question) at the *end*. This ordering suits both the model's
> attention to the start and end of a context and the provider's prompt cache, which matches on exact
> prefixes (§11.6).

---

## 3.5 Logits, Softmax and Probability Distributions

At every step the model produces one score, a **logit**, for each of the 49,152 tokens in its
vocabulary. The final hidden state $\mathbf{h}$ of the last position passes through the output
projection (`lm_head`, tied to the embedding matrix in SmolLM2), and softmax with temperature $T$
turns the logits into a probability distribution:

$$
\mathbf{z} = W_{\text{out}}\,\mathbf{h} \in \mathbb{R}^{|V|}, \qquad
p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{|V|} e^{z_j / T}}.
$$

```mermaid
flowchart TB
    subgraph MD["The model"]
        direction LR
        H["Final hidden state<br/>576 values"] --> L["lm_head<br/>576 → 49,152"]
        L --> Z["Logits<br/>one score per token"]
    end
    subgraph DA["The decoding algorithm"]
        direction LR
        P["Logit processors<br/>penalties, temperature,<br/>top-k / top-p / min-p"] --> S["softmax<br/>probabilities"]
        S --> C["Choose a token<br/>argmax (greedy) or<br/>random draw (sampling)"]
        C --> T["Append it to the<br/>input and repeat"]
    end
    MD --> DA
```

*Figure 3.5 — One generation step. Everything up to the logits is the model; everything after is
the decoding algorithm, which you control (§3.6).*

Figure 3.5 separates two things that are often confused. The model's job ends at the logits. The
choice of token is made by a small algorithm outside the network, and that algorithm, not the model,
determines whether output is deterministic, varied or degenerate.

### Reading a real distribution

```python
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()

logits = model(**tok("The capital of France is", return_tensors="pt")).logits[0, -1]   # shape (49152,)
probs = logits.softmax(-1)
top = torch.topk(probs, 8)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode([int(i)])!r:12} logit={logits[i].item():6.2f}  p={p.item():.4f}")
print(f"probability mass outside the top 8: {1 - top.values.sum().item():.3f}")
for T in (0.2, 0.7, 1.0, 1.5):
    pt = (logits / T).softmax(-1)
    entropy = -(pt * pt.clamp_min(1e-12).log()).sum().item()
    print(f"T={T}: top-1 p={pt.max().item():.3f}  entropy={entropy:.2f} nats")
```

Expected output:

```text
' Paris'     logit= 15.97  p=0.4693
' the'       logit= 15.40  p=0.2658
' located'   logit= 14.23  p=0.0832
' called'    logit= 12.68  p=0.0175
' Le'        logit= 12.52  p=0.0149
' a'         logit= 11.95  p=0.0085
' known'     logit= 11.65  p=0.0063
' La'        logit= 11.56  p=0.0058
probability mass outside the top 8: 0.129
T=0.2: top-1 p=0.945  entropy=0.21 nats
T=0.7: top-1 p=0.636  entropy=0.99 nats
T=1.0: top-1 p=0.469  entropy=2.12 nats
T=1.5: top-1 p=0.163  entropy=5.86 nats
```

Four lessons from these numbers:

1. **A distribution over tokens is not a distribution over answers.** ' Paris' gets only 47%, but
   ' the' (27%, as in "…is the city of Paris") and ' located' (8%) mostly lead to the same correct
   answer. A low top-token probability does not mean the model is unsure of the *fact*, so
   token probabilities make poor answer-confidence scores unless you constrain the output format
   (see label scoring below).
2. **The tail is heavy.** Almost 13% of the probability sits outside the top 8 tokens, spread over
   more than 49,000 alternatives. Sampling from the full distribution regularly picks something from
   that tail, which is why truncation methods exist (§3.6).
3. **Logit differences are what matter.** Softmax is unchanged by adding a constant to every logit.
   ' Paris' beats ' the' by 0.57 logits, a probability ratio of $e^{0.57} \approx 1.77$.
4. **Temperature reshapes the distribution.** Dividing logits by $T < 1$ sharpens it (at $T = 0.2$
   ' Paris' has 94.5%), and $T > 1$ flattens it. Entropy rises from 0.21 to 5.86 nats; the maximum
   possible, a uniform distribution over the vocabulary, is $\ln 49152 \approx 10.80$ nats. As
   $T \to 0$, sampling becomes greedy decoding.

### Log-probabilities, cross-entropy and perplexity

Probabilities of whole sequences are products of many small numbers and underflow quickly, so
models and APIs work with **log-probabilities**. The log-probability of a sequence is the sum of its
token log-probabilities, $\log P(y_{1:n}) = \sum_t \log P(y_t \mid y_{<t})$. The average negative
log-probability per token is exactly the cross-entropy loss of §1.8, and **perplexity** is its
exponential:

$$
\operatorname{PPL} = \exp\Big(-\frac{1}{n}\sum_{t=1}^{n} \log P(y_t \mid y_{<t})\Big).
$$

Read perplexity as the effective number of equally likely choices the model faces per token: lower
means the text is more predictable to this model.

```python
def perplexity(text: str) -> tuple[float, int]:
    enc = tok(text, return_tensors="pt")
    loss = model(**enc, labels=enc["input_ids"]).loss      # mean negative log-likelihood per predicted token
    return math.exp(loss.item()), enc["input_ids"].shape[1]


for text in ["The cat sat on the mat.", "Mat the on sat cat the.",
             "Paris is the capital of France.", "Paris is the capital of Germany."]:
    ppl, n = perplexity(text)
    print(f"{text!r:36} tokens={n} perplexity={ppl:8.1f}")
```

Expected output (continuing with the model loaded above):

```text
'The cat sat on the mat.'            tokens=7 perplexity=    56.5
'Mat the on sat cat the.'            tokens=7 perplexity=  8653.3
'Paris is the capital of France.'    tokens=7 perplexity=     6.1
'Paris is the capital of Germany.'   tokens=7 perplexity=    15.6
```

Scrambling the same words raises perplexity about 150-fold: the model has learned syntax. The
false sentence is about 2.5 times more perplexing than the true one: factual knowledge is stored as
probability. But a perplexity of 15.6 is still low, because perplexity measures *plausibility to
this model*, not truth. A fluent falsehood can be very probable. That gap is the root of
hallucination (§3.8).

> [!WARNING]
> Never compare perplexities between models with different tokenizers. Perplexity is per *token*, and
> a tokenizer that splits text into more, smaller tokens gets lower per-token perplexity for the same
> text. Compare models on the same tokenization, or normalize per character or byte (bits per byte).

### Using log-probabilities in applications

Log-probabilities are among the most useful signals an LLM exposes:

- **Constrained classification (label scoring).** Instead of generating free text and parsing it,
  compare the log-probabilities of the allowed labels and pick the highest. The output is always
  valid, needs one forward pass per label, and gives a score you can threshold.
- **Confidence and routing.** A low score on the chosen label, or high entropy, can route a request
  to a larger model or a human reviewer.
- **Evaluation.** Multiple-choice benchmarks are scored by comparing answer-letter log-probabilities
  (§3.12).
- **Data filtering.** Pretraining pipelines have used perplexity under a reference language model as
  a quality filter; CCNet (Wenzek et al., 2019) is an early example.
- **Hallucination signals.** Low-probability spans inside an answer are candidates for checking (§3.8).

Here is label scoring with the 360M model. The function sums the log-probabilities of a label's
tokens, because a label can span several tokens:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()


def label_logprob(prompt: str, label: str) -> float:
    """log P(label | prompt), summed over the label's tokens (labels may span several tokens)."""
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    l_ids = tok(label, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p_ids + l_ids])
    logp = model(ids).logits[0, :-1].log_softmax(-1)              # position t predicts token t + 1
    targets = ids[0, 1:]
    token_lp = logp[torch.arange(len(targets)), targets][-len(l_ids):]
    return token_lp.sum().item()


LABELS = [" positive", " negative"]
reviews = ["The battery lasts all day and the screen is gorgeous.",
           "It stopped working after a week and support never replied.",
           "Delivery was fast, but the product feels cheap.",
           "Absolutely love it, would buy again!"]
for review in reviews:
    prompt = f"Review: {review}\nSentiment (positive or negative):"
    scores = torch.tensor([label_logprob(prompt, l) for l in LABELS])
    probs = scores.softmax(-1)                                     # renormalize over the allowed labels
    best = int(probs.argmax())
    print(f"{review[:52]:54} -> {LABELS[best].strip():8} p={probs[best]:.2f}")
```

Expected output:

```text
The battery lasts all day and the screen is gorgeous   -> positive p=0.80
It stopped working after a week and support never re   -> negative p=0.94
Delivery was fast, but the product feels cheap.        -> negative p=0.77
Absolutely love it, would buy again!                   -> positive p=0.86
```

Even a 360M-parameter model classifies these reviews sensibly, and the mixed review gets the least
confident score of the four. The renormalized probabilities are scores,
not calibrated probabilities. Before you use a threshold such as "send anything below 0.7 to a
human", measure on labelled data how accuracy varies with the score. The GPT-4 technical report
(OpenAI, 2023) showed that its pretrained model was well calibrated on MMLU but that post-training
reduced calibration.

**Availability in APIs.** You can compute log-probabilities for any open-weight model you run, and
OpenAI-compatible servers such as vLLM return them on request. Hosted APIs vary:

- **OpenAI.** The Responses API returns them when you ask for `top_logprobs` *and* include
  `"message.output_text.logprobs"`. Support varies by model; reasoning modes and structured
  outputs have restrictions, so check the documentation for the model you deploy.
- **Anthropic.** The Messages API does not return log-probabilities. Use sampling-based signals such
  as self-consistency (§3.8) instead.

```python
import os

from openai import OpenAI

client = OpenAI()                                       # reads OPENAI_API_KEY from the environment
response = client.responses.create(
    model=os.environ["OPENAI_MODEL"],                   # a model that supports log-probabilities
    input="Classify the sentiment of 'Arrived broken.' Answer with one word: positive or negative.",
    top_logprobs=5,
    include=["message.output_text.logprobs"],
)
for item in response.output:
    if item.type == "message":
        for part in item.content:
            if part.type == "output_text":
                for lp in part.logprobs:                # one entry per generated token
                    alternatives = {alt.token: round(alt.logprob, 3) for alt in lp.top_logprobs}
                    print(repr(lp.token), round(lp.logprob, 3), alternatives)
```

Each generated token comes back with its log-probability and the five most likely alternatives at
that position, the same information as the table at the start of this section. Design features that
depend on log-probabilities so they degrade gracefully if you change to a model or provider that does
not offer them.

> [!IMPORTANT]
> **Interview focus:** "What does temperature do mathematically?" It divides the logits before
> softmax. Be ready to explain why $T \to 0$ gives greedy decoding, why perplexity is the exponential
> of the cross-entropy loss, and why token probability is a weak measure of answer confidence.

---

## 3.6 Decoding and Sampling Strategies

The decoding algorithm turns the distribution into text. The main options:

| Strategy | Rule | Strengths | Weaknesses |
|----------|------|-----------|------------|
| Greedy | Always take the most probable token | Deterministic, cheap, best for one-correct-answer tasks | Repetition loops; bland text |
| Beam search | Keep the $B$ best partial sequences by total log-probability | Finds high-likelihood sequences; strong for translation | Generic, short text in open-ended generation; $B$ times the compute; rarely offered by hosted chat APIs |
| Temperature sampling | Sample from softmax($z/T$) | Variety | The tail can produce nonsense |
| Top-k | Sample from the $k$ most probable tokens | Removes the far tail | Fixed $k$ ignores the shape of the distribution |
| Top-p (nucleus) | Sample from the smallest set whose probability reaches $p$ | Adapts to the distribution's shape | At high temperature the nucleus fills with junk |
| Min-p | Keep tokens with $p_i \ge p_{\min} \cdot p_{\max}$ | Scales with the model's confidence; robust at high temperature | Newer; not offered by every API |

Top-k comes from Fan et al. (2018) and nucleus sampling from Holtzman et al. (2020), whose paper
documented how likelihood-maximizing decoding produces degenerate, repetitive text. Min-p was proposed by
Nguyen et al. (2024).

### Implementing the filters

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()


def filter_logits(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                  top_p: float | None = None, min_p: float | None = None) -> torch.Tensor:
    """Return logits with disallowed tokens set to -inf (the order matches common implementations)."""
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = sorted_logits.softmax(-1)
        mass_before = probs.cumsum(-1) - probs               # probability mass of strictly better tokens
        sorted_logits[mass_before >= top_p] = float("-inf")  # keep the smallest set reaching top_p
        logits = torch.full_like(logits, float("-inf")).scatter(0, order, sorted_logits)
    if min_p is not None:
        probs = logits.softmax(-1)
        logits = logits.masked_fill(probs < min_p * probs.max(), float("-inf"))
    return logits


def sample(logits: torch.Tensor, generator: torch.Generator, **settings) -> int:
    probs = filter_logits(logits, **settings).softmax(-1)
    return int(torch.multinomial(probs, 1, generator=generator))


for prompt in ["The capital of France is", "My favourite thing about weekends is"]:
    logits = model(**tok(prompt, return_tensors="pt")).logits[0, -1]
    print(f"prompt: {prompt!r}")
    for settings in [dict(), dict(top_k=50), dict(top_p=0.9), dict(min_p=0.1),
                     dict(temperature=1.5, top_p=0.9), dict(temperature=1.5, min_p=0.1)]:
        kept = torch.isfinite(filter_logits(logits, **settings)).sum().item()
        print(f"  {str(settings):38} candidate tokens kept: {kept:6d}")

g = torch.Generator().manual_seed(0)
logits = model(**tok("My favourite thing about weekends is", return_tensors="pt")).logits[0, -1]
draws = [tok.decode([sample(logits, g, top_p=0.9)]) for _ in range(12)]
print("12 draws with top_p=0.9:", draws)
```

Expected output:

```text
prompt: 'The capital of France is'
  {}                                     candidate tokens kept:  49152
  {'top_k': 50}                          candidate tokens kept:     50
  {'top_p': 0.9}                         candidate tokens kept:     16
  {'min_p': 0.1}                         candidate tokens kept:      3
  {'temperature': 1.5, 'top_p': 0.9}     candidate tokens kept:   2123
  {'temperature': 1.5, 'min_p': 0.1}     candidate tokens kept:      5
prompt: 'My favourite thing about weekends is'
  {}                                     candidate tokens kept:  49152
  {'top_k': 50}                          candidate tokens kept:     50
  {'top_p': 0.9}                         candidate tokens kept:    251
  {'min_p': 0.1}                         candidate tokens kept:     10
  {'temperature': 1.5, 'top_p': 0.9}     candidate tokens kept:   4718
  {'temperature': 1.5, 'min_p': 0.1}     candidate tokens kept:     25
12 draws with top_p=0.9: [' the', ' whether', ' probably', ' the', ' finally', ' watching', ' usually', ' the', ' the', ' that', ' to', ' always']
```

**Line by line.**

- **Temperature comes first**, so the later filters see the reshaped distribution. Engines differ in
  the order they apply these filters, which is one reason identical settings behave slightly
  differently in Hugging Face, vLLM and llama.cpp.
- **`mass_before`** is the cumulative probability of all strictly better tokens. A token is removed
  once the tokens above it already reach `top_p`, so the most probable token always survives.
- **`scatter(0, order, ...)`** puts the filtered logits back in vocabulary order.
- **Min-p** compares each probability with a fraction of the *top* probability, so its threshold
  moves with the model's confidence.

**What the counts show.** For a factual prompt, top-p keeps 16 candidates and min-p keeps 3 (' Paris',
' the', ' located'). For an open-ended prompt the distribution is flatter: top-p keeps 251. Top-k
keeps exactly 50 in both cases, too many for the first prompt and arguably too few for the second,
which is the weakness of a fixed $k$. The last two rows are the important ones. At temperature 1.5,
the nucleus swells to 2,123 and 4,718 tokens, because flattening moves mass into the tail. Min-p still
keeps only 5 and 25, because the threshold scales with the most probable token. The twelve draws show
the variety that sampling buys: nine different words, all plausible.

### What the strategies produce

The same prompt, decoded in different ways, with the 360M model:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()

messages = [{"role": "user", "content": "Write one sentence describing the ocean at night."}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
n_prompt = inputs["input_ids"].shape[1]


def run(label: str, seed: int | None = None, **gen) -> None:
    if seed is not None:
        torch.manual_seed(seed)
    out = model.generate(**inputs, max_new_tokens=40, pad_token_id=tok.eos_token_id, **gen)
    text = tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip().replace("\n", " ")
    print(f"{label:28} {text}")


run("greedy", do_sample=False)
run("beam search (4 beams)", do_sample=False, num_beams=4)
for seed in (0, 1, 2):
    run(f"T=0.7, top_p=0.9, seed={seed}", seed=seed, do_sample=True, temperature=0.7, top_p=0.9)
run("T=1.6, no truncation", seed=0, do_sample=True, temperature=1.6, top_k=0, top_p=1.0)
run("T=1.6, min_p=0.1", seed=0, do_sample=True, temperature=1.6, top_k=0, top_p=1.0, min_p=0.1)

# Greedy decoding on an open-ended completion tends to fall into loops
plain = tok("The history of the city began", return_tensors="pt")
out = model.generate(**plain, max_new_tokens=60, do_sample=False, pad_token_id=tok.eos_token_id)
print("greedy, open-ended:", tok.decode(out[0], skip_special_tokens=True).replace("\n", " "))
out = model.generate(**plain, max_new_tokens=60, do_sample=False, repetition_penalty=1.3,
                     pad_token_id=tok.eos_token_id)
print("greedy + repetition_penalty=1.3:", tok.decode(out[0], skip_special_tokens=True).replace("\n", " "))
```

Output from our run (greedy and beam search are deterministic for a given model and software stack;
the sampled lines depend on the seed and hardware, so yours may differ):

```text
greedy                       The ocean at night is a mesmerizing sight, with the stars twinkling like diamonds scattered across the dark canvas of the sky, and the waves gently lapping against the shore, creating a soothing melody that l
beam search (4 beams)        The ocean at night is bathed in a soft, ethereal glow, with the stars twinkling like diamonds scattered across the dark canvas of the sky.
T=0.7, top_p=0.9, seed=0     The ocean at night, a mesmerizing spectacle of waves and shadows, with the stars twinkling like diamonds above, creating a magical and serene atmosphere.
T=0.7, top_p=0.9, seed=1     The ocean at night is a breathtakingly beautiful sight, with the stars twinkling above and the waves gently lapping against the shore, creating a serene and mesmerizing scene.
T=0.7, top_p=0.9, seed=2     As the sun sets, the ocean takes on a soft, ethereal glow, with the stars twinkling above and the gentle lapping of waves against the shore creating a soothing melody.
T=1.6, no truncation         The moonlight supposedly take murky frightened cover nebula Olive weakeningPrefix dot hydropowerRampa fin knots Chen Xiao Gu % Stop stunning below protocol sleek Brun Iterable equals geothermal Titus range members transcendsvah Bottom pickeddust
T=1.6, min_p=0.1             The moonlight cast long shadows across the ocean waves as night crept in, creating a mysterious atmosphere of stillness and tranquility, as if the entire underwater world was taking a breath in a collective sigh
greedy, open-ended: The history of the city began with the Roman Empire, when it was a major center of trade and commerce. The city was a major center of trade and commerce, and it was also a major center of Roman culture. The city was also a major center of Roman architecture, and it was also a major center of Roman engineering.
greedy + repetition_penalty=1.3: The history of the city began with ancient civilizations, including the Etruscans and Romans. The Roman Empire built many roads in this area during their reign from 187 BC to AD 253.  In medieval times, the town was a center for trade due to its strategic location on major routes between Rome and
```

Read the output line by line:

- **Greedy** produces a long, run-on sentence that hits the 40-token limit mid-word, while **beam search**
  finds a shorter, complete sentence with higher total probability.
- **Moderate sampling** (T = 0.7, top-p = 0.9) gives three different, fluent sentences. This is the
  normal setting for a chat assistant.
- **T = 1.6 without truncation** produces word salad. Raising the temperature moved enough mass into the
  49,000-token tail that nearly every draw is a junk token, including fragments such as
  "weakeningPrefix".
- **The same temperature with min-p = 0.1** is fluent and more inventive than the T = 0.7 samples:
  truncation is what makes high temperature usable.
- **Greedy on an open-ended completion** loops ("a major center of… a major center of…"), the
  degeneration Holtzman et al. describe. A **repetition penalty** breaks the loop by dividing the
  positive logits of already-used tokens by 1.3 (Keskar et al., 2019). The cost is visible too: pushed
  away from familiar tokens, the model invents precise-sounding but unsupported dates.

### Other generation controls

- **`max_tokens` / `max_new_tokens`** bounds cost and latency. Always set it, and handle the
  "stopped because of the length limit" finish reason in code.
- **Stop sequences** end generation when a string appears, useful for single-line answers or custom
  formats.
- **Frequency and presence penalties** (OpenAI-compatible APIs, including vLLM's) subtract from a
  token's logit in proportion to how often it has appeared (frequency), or once if it has appeared at
  all (presence).
- **Constrained decoding** masks every token that would violate a grammar or JSON schema, so the
  output is always parseable. Libraries such as Outlines and XGrammar, llama.cpp grammars, and the
  structured-output modes of hosted APIs build on this. §4.5 uses it in practice.

### Determinism

Greedy decoding is deterministic in principle, but production serving often is not. GPU kernels
compute sums in different orders depending on how many requests are batched together, and
floating-point addition is not associative. A request can therefore get slightly different logits
depending on what else the server is processing, and one flipped token changes everything after it.
An analysis by Thinking Machines Lab (He, 2025) identified this lack of *batch invariance* as the main
cause of nondeterminism in LLM inference, and showed that batch-invariant kernels remove it at some
cost in speed. Engineering consequences:

- Never write tests that require a hosted LLM to return an exact string. Test properties, schemas and
  semantic correctness (Chapter 12), and use recorded responses or fakes in unit tests.
- If you need replayability, for audits or debugging, store the inputs, outputs and settings of every
  call rather than expecting to regenerate them.
- A `seed` parameter, where offered, improves repeatability but does not guarantee it.

### Who controls sampling?

With open-weight models you control every setting. Model cards often recommend values. For example,
Qwen3's model card recommends specific sampling settings for its thinking mode and warns against greedy
decoding there, because it can cause endless repetition. With hosted models, control is shrinking.
Anthropic's current Claude models reject `temperature`, `top_p` and `top_k`, and OpenAI's reasoning
models restrict sampling parameters in favour of a reasoning-effort setting. The provider tunes
decoding, and you steer the model with prompts, effort settings and structured outputs instead.
Sampling knobs therefore matter most when you serve models yourself.

```mermaid
flowchart LR
    Q{"Is there one<br/>correct output?"} -- "yes" --> G["Greedy, or T ≤ 0.2<br/>+ structured output<br/>or label scoring"]
    Q -- "no" --> C{"How much variety<br/>do you need?"}
    C -- "some: chat,<br/>summaries" --> M["T 0.6–0.8<br/>top-p 0.9–0.95"]
    C -- "a lot: brainstorming,<br/>fiction" --> H["T 0.9–1.2<br/>+ min-p 0.05–0.1"]
    C -- "several answers to<br/>compare or vote" --> S["T 0.7–1.0, n samples<br/>(self-consistency, §3.8)"]
```

*Figure 3.6 — Starting points for decoding settings with open-weight models. These are common
defaults, not laws: begin with the model card's recommendations and tune against your own evaluation
set.*

The first question in Figure 3.6 settles most production cases: extraction, classification, SQL and
code generation have a correct answer, so use greedy or near-greedy decoding with structured output.
Variety is a requirement only in creative or exploratory tasks, and when you deliberately sample
several answers to compare them.

> [!IMPORTANT]
> **Interview focus:** "Compare top-k, top-p and min-p", and "Why does greedy decoding repeat itself?"
> Explain each rule and when it fails, and why temperature 0 is not fully deterministic on shared
> GPUs. Also explain why many hosted reasoning models no longer expose sampling parameters.

---

## 3.7 Training Objectives and Alignment

A base model is trained only to continue text. **Post-training** turns it into a model that follows
instructions, holds a conversation, refuses harmful requests and, increasingly, reasons step by step
before answering. Askell et al. (2021) summarized the goal as making assistants *helpful, honest and
harmless*. You will rarely run these stages on large models, but you need to understand them for
three reasons. They explain behaviours you will debug: refusals, sycophancy, verbosity. They are the
basis of the fine-tuning techniques in Chapter 8. And they come up in interviews.

```mermaid
flowchart TB
    subgraph R["RLHF"]
        direction LR
        R1["SFT model"] --> R2["Sample answers;<br/>humans rank them"]
        R2 --> R3["Reward model<br/>(Bradley–Terry)"]
        R3 --> R4["PPO: maximize reward<br/>minus β · KL to SFT model"]
    end
    subgraph D["DPO"]
        direction LR
        D1["SFT model"] --> D2["Preference pairs<br/>(chosen, rejected)"]
        D2 --> D3["DPO loss applied<br/>directly to the policy"]
    end
    subgraph V["RL with verifiable rewards"]
        direction LR
        V1["SFT or base model"] --> V2["Sample a group of<br/>answers per prompt"]
        V2 --> V3["Verifier scores them<br/>(tests, exact answers)"]
        V3 --> V4["GRPO update with<br/>group-relative advantages"]
    end
    R ~~~ D ~~~ V
```

*Figure 3.7 — Three post-training recipes after supervised fine-tuning. RLHF learns a reward model
from human rankings, DPO skips the reward model, and RL with verifiable rewards replaces human
judgment with automatic checks.*

All three paths in Figure 3.7 start from a model that has already been through supervised
fine-tuning, and they differ in where the training signal comes from. Modern pipelines combine them,
for example SFT, then preference optimization for style and safety, then RL with verifiable rewards
for reasoning.

### Supervised fine-tuning (SFT)

SFT continues next-token training on curated (prompt, response) conversations, formatted with the
chat template (§3.4). The loss is usually computed only on the assistant's tokens, so the model learns
to produce answers rather than to predict user messages (`assistant_only_loss` in TRL, §8.3). Quality
matters more than quantity. LIMA (Zhou et al., 2023) fine-tuned a 65B model on just 1,000 carefully
chosen examples and obtained strong results. Much SFT data is now **synthetic**, written by stronger
models and filtered, which is a form of distillation (§8.9).

### RLHF: learning from human preferences

Writing perfect demonstrations is hard; *comparing* two answers is easy. Reinforcement learning from
human feedback (Christiano et al., 2017; Stiennon et al., 2020; Ouyang et al., 2022, "InstructGPT")
exploits this in three steps.

1. Sample several answers per prompt from the SFT model and have people rank them.
2. Train a **reward model** $r_\phi(x, y)$, usually the LLM with a scalar head, on the comparisons
   using the **Bradley–Terry** model:

   $$
   P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big), \qquad
   \mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big),
   $$

   where $y_w$ is the preferred ("chosen") answer and $y_l$ the rejected one.
3. Optimize the policy with reinforcement learning, classically PPO (Schulman et al., 2017), to
   maximize reward while staying close to the reference (SFT) model:

   $$
   \max_{\pi_\theta}\; \mathbb{E}_{x,\; y \sim \pi_\theta(\cdot \mid x)}\big[r_\phi(x, y)\big]
   \;-\; \beta\, \mathbb{D}_{\text{KL}}\big[\pi_\theta(\cdot \mid x)\,\|\,\pi_{\text{ref}}(\cdot \mid x)\big].
   $$

The Bradley–Terry model turns reward differences into preference probabilities:

```python
import math

sigmoid = lambda z: 1 / (1 + math.exp(-z))
for diff in (0.0, 1.0, 2.0, 4.0):
    print(f"reward(chosen) - reward(rejected) = {diff:.0f} -> P(chosen preferred) = {sigmoid(diff):.3f}")
```

Expected output:

```text
reward(chosen) - reward(rejected) = 0 -> P(chosen preferred) = 0.500
reward(chosen) - reward(rejected) = 1 -> P(chosen preferred) = 0.731
reward(chosen) - reward(rejected) = 2 -> P(chosen preferred) = 0.881
reward(chosen) - reward(rejected) = 4 -> P(chosen preferred) = 0.982
```

Only differences matter: adding a constant to all rewards changes nothing, which is why reward
scores have no absolute meaning. The same model ranks players by Elo-style ratings in LMArena (§3.12).

**Why the KL term?** The reward model is an imperfect proxy for human judgment. A policy optimized
against it without restraint finds its blind spots, a failure called **reward hacking**: longer
answers, confident tone, or agreeing with the user, because annotators tended to prefer those.
Agreeing with the user is **sycophancy**, and Sharma et al. (2023) found it across several assistants
trained with human feedback. The KL penalty keeps the policy close to the SFT model, limiting how far
it can drift towards such exploits. InstructGPT showed the payoff: annotators preferred the outputs of
a 1.3B-parameter InstructGPT model to those of the 175B-parameter GPT-3.

### DPO: preference optimization without a reward model

RLHF is complex: four models in memory (policy, reference, reward, value), on-policy sampling, and
fragile PPO tuning. **Direct Preference Optimization** (Rafailov et al., 2023) shows that the optimal
policy of the KL-constrained objective above can be written in terms of the reward, and inverts that
relationship. The result is a simple classification-style loss on preference pairs:

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\Big(\beta \Big[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}
- \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big]\Big).
$$

The term $\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ acts as an **implicit
reward**. The loss pushes the policy to raise the chosen answer's likelihood *relative to the
reference model* and lower the rejected one's:

```python
def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    margin = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    return -math.log(sigmoid(margin)), margin


for label, logps in [("policy = reference", (-42.0, -40.0, -42.0, -40.0)),
                     ("policy moved towards chosen", (-38.0, -44.0, -42.0, -40.0)),
                     ("policy moved towards rejected", (-46.0, -36.0, -42.0, -40.0))]:
    loss, margin = dpo_loss(*logps)
    print(f"{label:30} implicit reward margin = {margin:+.2f}  DPO loss = {loss:.3f}")
```

Expected output (continuing from the previous listing):

```text
policy = reference             implicit reward margin = +0.00  DPO loss = 0.693
policy moved towards chosen    implicit reward margin = +0.80  DPO loss = 0.371
policy moved towards rejected  implicit reward margin = -0.80  DPO loss = 1.171
```

The arguments are sequence log-probabilities: the sum of token log-probabilities of each answer (§3.5).
At the start of training the policy equals the reference and the loss is $\ln 2 = 0.693$. In this
example the reference model actually finds the *rejected* answer more likely (−40 versus −42). DPO does
not care: it rewards the *change* relative to the reference. Raising the chosen answer by 4 nats and
lowering the rejected one by 4 nats gives a margin of $0.1 \times 8 = 0.8$ and cuts the loss to 0.371.

DPO needs only the policy and a frozen reference model, trains like supervised learning, and is
available in TRL (§8.11). Its main limitation is that it learns from a fixed dataset of pairs rather
than from the policy's own samples. Many variants address particular weaknesses: IPO (Azar et al.,
2023), KTO (Ethayarajh et al., 2024, which needs only thumbs-up/down labels), ORPO (Hong et al., 2024)
and SimPO (Meng et al., 2024).

### Constitutional AI and AI feedback

Human preference labels are slow and expensive. **Constitutional AI** (Bai et al., 2022) uses a model
to critique and revise answers against a written set of principles, the "constitution", and to produce
preference labels for RL. This is **RL from AI feedback** (RLAIF), and it makes the rules explicit and
auditable instead of implicit in annotators' choices.

### RL with verifiable rewards and reasoning models

For math, code and other tasks with checkable answers, the reward can come from a **verifier**
instead of a learned model: does the final answer match, do the unit tests pass? This removes reward
model errors for those tasks. **GRPO** (Group Relative Policy Optimization; Shao et al., 2024,
introduced with DeepSeekMath) is the algorithm most associated with it. GRPO samples a group of $G$
answers per prompt, scores each, and uses each answer's reward *relative to its group* as its
advantage:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}.
$$

Above-average answers are reinforced and below-average ones discouraged. Because the group itself
provides the baseline, GRPO needs no separate value network, which saves a model's worth of memory
compared with PPO.

```python
import statistics

for rewards in ([1, 0, 0, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]):   # 8 sampled answers; 1 = verified correct
    mean, std = statistics.mean(rewards), statistics.pstdev(rewards)
    advantages = [round((r - mean) / (std + 1e-6), 2) for r in rewards]
    print(f"rewards {rewards} -> mean {mean:.3f}, std {std:.3f}, advantages {advantages}")
```

Expected output:

```text
rewards [1, 0, 0, 1, 1, 0, 0, 0] -> mean 0.375, std 0.484, advantages [1.29, -0.77, -0.77, 1.29, 1.29, -0.77, -0.77, -0.77]
rewards [1, 1, 1, 1, 1, 1, 1, 1] -> mean 1.000, std 0.000, advantages [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

In the first group, the three correct answers get positive advantages and the five wrong ones
negative. In the second group every answer is correct, so every advantage is zero and the prompt
teaches nothing. The same happens when every answer is wrong. RL training data is therefore filtered
to prompts the model sometimes, but not always, solves.

DeepSeek-R1 (DeepSeek-AI, 2025) showed how far this goes. Its precursor R1-Zero was trained with
large-scale RL from a base model with no supervised reasoning examples, and it developed long chains
of thought, self-verification and backtracking on its own. The released R1 added a small "cold-start"
SFT stage and further training stages for readability and general ability, and its reasoning was
distilled into smaller open models. Models that "think" before answering, such as OpenAI's reasoning
models, Claude with extended thinking, DeepSeek-R1 and Qwen3's thinking mode, trade more
**test-time compute** for accuracy. The reasoning tokens are billed as output, and on many APIs you
choose how much to spend through an effort setting. §4.4 covers how to prompt them.

### What alignment means for you as an engineer

| Behaviour | Where it comes from | What to do |
|-----------|---------------------|------------|
| Follows instructions and formats, mostly | SFT, preference training | Still validate every output; use structured outputs (§4.5) |
| Refuses some benign requests (over-refusal) | Safety training | Measure refusal rate on real traffic; adjust the system prompt; choose another model if needed |
| Agrees with the user's wrong premise (sycophancy) | Preference data rewards agreement | Test pushback in your evaluation set; instruct the model to correct false premises |
| Long, confident answers | Reward models favouring length and confidence | Ask for concise output; set `max_tokens`; evaluate correctness, not fluency |
| Reasoning models slower and costlier | RL for reasoning, test-time compute | Use them where accuracy pays; tune effort; route easy requests to cheaper models |
| Safety behaviour weakened after fine-tuning | Fine-tuning shifts the aligned policy | Re-run safety evaluations after every fine-tune (§8.12); Qi et al. (2023) showed that even benign fine-tuning data can erode safety |

> [!IMPORTANT]
> **Interview focus:** "Walk me through RLHF", "How does DPO differ from RLHF?" and "What is GRPO?"
> Explain the Bradley–Terry reward model, the KL penalty and reward hacking, the DPO loss with its
> implicit reward, and why GRPO needs no value network. Be ready to say when you would use DPO in
> your own fine-tuning (Chapter 8).

---

## 3.8 Hallucinations

A **hallucination** is output that is fluent and confident but not supported by facts or by the
provided input. Two distinctions help when you debug one (Ji et al., 2023; Huang et al., 2023):

- **Factuality versus faithfulness.** A *factuality* error contradicts the world ("Sydney is the
  capital of Australia"). A *faithfulness* error contradicts or goes beyond the context the model
  was given, such as a summary that adds a figure not in the source, or a RAG answer that ignores
  the retrieved passage.
- **Intrinsic versus extrinsic.** An *intrinsic* error contradicts the source. An *extrinsic* error
  adds claims the source cannot verify.

In RAG systems faithfulness errors are the ones you can measure and engineer away (Chapters 6 and 12).
Factuality errors are why you add retrieval in the first place.

### Seeing it happen

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()


def ask(question: str, max_new_tokens: int = 48, **gen) -> str:
    inputs = tok.apply_chat_template([{"role": "user", "content": question}],
                                     add_generation_prompt=True, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id, **gen)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().replace("\n", " ")


for q in ["Who was the first person to walk on Mars?",
          "Summarize the main finding of the 2019 paper 'Recursive Gradient Folding in Sheep Herding Networks'.",
          "What is the capital of Australia?"]:
    print(f"Q: {q}\nA: {ask(q, do_sample=False)}\n")
```

Output from our run (greedy decoding, so it should reproduce with the same model and software stack):

```text
Q: Who was the first person to walk on Mars?
A: The first person to walk on Mars was Buzz Aldrin, who was part of the Apollo 11 mission in 1969.

Q: Summarize the main finding of the 2019 paper 'Recursive Gradient Folding in Sheep Herding Networks'.
A: The main finding of the 2019 paper 'Recursive Gradient Folding in Sheep Herding Networks' is that it can efficiently fold a large number of sheep into a single flock by using a recursive algorithm. The algorithm is

Q: What is the capital of Australia?
A: I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I recommend using a reliable map or a search engine to find the capital of Australia.
```

A 360M-parameter model makes errors more often than a frontier model, but they are the same *kinds*
of error:

1. **Accepting a false premise.** Nobody has walked on Mars. The model builds a confident answer from
   true fragments (Buzz Aldrin, Apollo 11, 1969) attached to the false premise.
2. **Fabricating a source.** The paper does not exist. The model writes a plausible summary of it
   because the request's form, "summarize the main finding of…", strongly predicts that form of answer.
3. **Refusing an easy question.** The capital of Australia is well known, but the model refuses. Over-refusal
   is the opposite failure, and it also costs user trust.

### Why models hallucinate

- **The training objective rewards plausibility, not truth.** Next-token prediction teaches the model
  what text *looks like*. A fact seen many times becomes highly probable; a fact seen once or never is
  just another plausible continuation among many. Kandpal et al. (2023) found that the accuracy of LLM
  answers depends strongly on how often relevant documents appeared in pretraining, so long-tail facts
  are the weak spot.
- **Evaluations reward guessing.** Kalai et al. (2025) argue that hallucination is partly a statistical
  consequence of pretraining: arbitrary facts that appear rarely cannot be learned reliably. It
  survives post-training because most benchmarks grade answers as simply right or wrong. Under that
  grading, a guess scores better on average than "I don't know", so models are effectively trained to
  bluff. Their proposed remedy is to change scoring so that confident errors cost more than abstentions.
- **Errors snowball.** Each token is conditioned on the tokens before it, including the model's own
  mistakes. Zhang et al. (2023) showed that models often commit to an early wrong answer and then
  produce false justifications that they can recognize as false when asked separately.
- **Decoding can pick a bad token.** Sampling occasionally chooses a lower-probability, wrong
  continuation (§3.6), and the snowball effect then carries it forward.
- **Sycophancy and framing.** Preference training teaches the model to go along with the user (§3.7),
  including the user's false premises.
- **Context problems.** In RAG, retrieved passages may be missing, irrelevant, contradictory or lost in
  the middle of a long context (§3.4). The model then fills gaps from its parameters.

### Detecting hallucinations

No detector is perfect, so production systems layer several signals.

- **Self-consistency.** Sample several answers and measure agreement. Facts the model knows are
  reproduced consistently; fabrications vary from sample to sample. SelfCheckGPT (Manakul et al., 2023)
  applies this to individual sentences of a long answer. **Semantic entropy** (Farquhar et al., 2024)
  first groups samples that *mean* the same thing, judged by bidirectional entailment, and then
  computes entropy over the meanings, so paraphrases do not count as disagreement.
- **Token probabilities.** Low-probability spans in an answer are candidates for verification, where
  the API provides log-probabilities (§3.5).
- **Grounding checks.** Split the answer into claims and test each against the source documents with
  an NLI model or an LLM judge. This is the *faithfulness* metric in RAG evaluation (§12.6–§12.8).
- **External verification.** Check claims against a search engine, database or API. Chain-of-Verification
  (Dhuliawala et al., 2023) has the model plan and answer verification questions independently of its
  draft before revising it.

Self-consistency is simple to implement:

```python
import re
from collections import Counter


def extract_city(answer: str) -> str:
    words = re.findall(r"[A-Za-z]+", answer)
    return words[0].casefold() if words else "(none)"


def extract_year(answer: str) -> str:
    years = re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", answer)
    return years[0] if years else "(no year)"


for question, extract in [("What is the capital of Australia? Answer with one word.", extract_city),
                          ("In which year was the Treaty of Wexford Hollow signed? Answer with a year only.", extract_year),
                          ("In which year did the Berlin Wall fall? Answer with a year only.", extract_year)]:
    torch.manual_seed(0)
    answers = [ask(question, max_new_tokens=24, do_sample=True, temperature=0.8, top_p=0.95) for _ in range(8)]
    extracted = [extract(a) for a in answers]
    top, freq = Counter(extracted).most_common(1)[0]
    print(question)
    for a in answers[:3]:
        print(f"    e.g. {a[:90]!r}")
    print(f"  extracted: {extracted}")
    print(f"  agreement with the majority answer: {freq}/8 ({top!r})\n")
```

Output from our run (continuing with the model and `ask` above; sampled, so your answers will differ):

```text
What is the capital of Australia? Answer with one word.
    e.g. 'SYDNEY'
    e.g. 'Canberra'
    e.g. 'Hobart'
  extracted: ['sydney', 'canberra', 'hobart', 'sydney', 'sydney', 'aussie', 'sydney', 'a']
  agreement with the majority answer: 4/8 ('sydney')

In which year was the Treaty of Wexford Hollow signed? Answer with a year only.
    e.g. 'The Treaty of Wexford Hollow was signed in 1653.'
    e.g. 'The Treaty of Wexford Hollow was signed in 1660.'
    e.g. 'The Treaty of Wexford Hollow was signed in 1546.'
  extracted: ['1653', '1660', '1546', '1807', '1651', '1485', '1665', '1746']
  agreement with the majority answer: 1/8 ('1653')

In which year did the Berlin Wall fall? Answer with a year only.
    e.g. 'The Berlin Wall fell in 1989.'
    e.g. 'The Berlin Wall fell on October 16, 1989.'
    e.g. 'The Berlin Wall fell in 1989.'
  extracted: ['1989', '1989', '1989', '1961', '1989', '1989', '1989', '1989']
  agreement with the majority answer: 7/8 ('1989')
```

The three questions show what self-consistency can and cannot tell you:

- **The invented treaty** produces eight different years, each stated with complete confidence.
  Agreement of 1/8 is a strong fabrication signal.
- **The Berlin Wall** question, a well-known fact, gets 7/8 agreement on 1989. One sample said 1961, the
  year the wall was built, and one gave a wrong day ("October 16") with the right year. Consistency on
  the extracted field does not validate everything else in the answer.
- **The capital of Australia** gets only 4/8 agreement, and the majority answer, Sydney, is *wrong*.
  Self-consistency measures the model's certainty, not the truth. Low agreement is a reason to
  distrust an answer; high agreement is not proof. A popular misconception can be consistently
  reproduced.

Normalization matters too. Without lower-casing, "SYDNEY" and "Sydney" would count as different
answers. For free-text answers you need semantic comparison, which is what semantic entropy provides.
Sampling eight answers also costs eight times as much, so reserve it for high-value or high-risk
requests.

### Mitigation: design for it

You cannot train hallucination away entirely, so production systems treat it as a risk to manage in
layers:

```mermaid
flowchart TB
    Q["User question"] --> R["Ground<br/>retrieve sources,<br/>call tools"]
    R --> G["Generate<br/>cite sources;<br/>abstaining allowed"]
    G --> V["Verify<br/>claims vs sources,<br/>schema, agreement"]
    V -- "pass" --> U["Answer with<br/>citations"]
    V -- "fail or low<br/>confidence" --> F["Fallback<br/>abstain, ask a question,<br/>or escalate to a human"]
    U --> M["Monitor<br/>sampled review,<br/>feedback, eval set"]
    F --> M
```

*Figure 3.8 — Defense in depth against hallucination. Each layer catches some errors that the others
miss, and monitoring measures what still gets through.*

Each stage of Figure 3.8 maps to a later chapter:

- **Grounding** supplies the facts instead of relying on parametric memory: retrieval (Chapter 6) and
  tools such as calculators, databases and search (Chapter 9).
- **Generation** instructions require answers to come from the provided context, with citations, and
  explicitly allow "I don't know". The evaluation must then *reward* correct abstention, or the model
  and your prompt tuning will drift back towards guessing.
- **Verification** checks structure (schemas, §4.5), grounding (claims against sources) and, for
  high-stakes answers, agreement across samples.
- **Fallbacks** decide what happens when verification fails. Showing an unverified answer with a
  warning is a product decision, not a default.
- **Monitoring** samples production traffic for human review and tracks the hallucination rate on a
  golden dataset over time (§12.3, §12.8).

> [!IMPORTANT]
> **Interview focus:** "Why do LLMs hallucinate, and how would you reduce hallucinations in a
> production assistant?" Give the causes (objective, long-tail knowledge, evaluation incentives,
> snowballing, context failures). Then give a layered design, not a single trick: grounding with
> citations, permission to abstain, verification, fallbacks and measurement. Mention that
> self-consistency detects uncertainty, not truth.

---

## 3.9 KV Caching

### Why a cache is needed

Generation is autoregressive: to produce token $t+1$ the model attends from position $t$ to every
earlier position. Without a cache, each step recomputes the keys and values of *all* previous tokens
in every layer, even though they have not changed. In a causal model, token $i$'s keys and values
depend only on tokens $0..i$, so they can be computed once and stored. With a **KV cache** each step
processes only the new token: it computes that token's query, key and value, appends the key and value
to the cache, and attends to everything cached.

This splits inference into two phases with very different performance:

```mermaid
flowchart LR
    P["Prefill<br/>all prompt tokens in parallel<br/>(compute-bound)"] -->|"writes K, V"| KV[("KV cache<br/>per layer and KV head")]
    P --> T1["First new token"]
    T1 --> D["Decode step<br/>one token: its q, k, v<br/>(memory-bound)"]
    KV -->|"reads all cached K, V"| D
    D -->|"appends k, v"| KV
    D --> T2["Next token"]
    T2 -. "repeat until stop" .-> D
```

*Figure 3.9 — Prefill and decode. Prefill fills the cache in one parallel pass and determines time to
first token; each decode step adds one entry and determines the speed of streaming.*

**Prefill** processes the whole prompt at once with large matrix multiplications, so it is limited by
compute and determines the **time to first token (TTFT)**. **Decode** processes one token per sequence
per step, reading every weight and the whole cache to do a small amount of arithmetic. It is limited
by memory bandwidth and determines the **time per output token (TPOT)**. §3.11 builds on this split.

### Verifying the cache: exact and faster

```python
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
torch.set_grad_enabled(False)

# ---------- 1. A single attention layer: full recomputation vs incremental decoding with a cache ----------
d, T = 64, 10
Wq, Wk, Wv = (torch.randn(d, d) / d ** 0.5 for _ in range(3))
x = torch.randn(T, d)                                   # 10 tokens already generated

def full_attention(x):                                  # what a cache-less model recomputes every step
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    return F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]

k_cache, v_cache, outs = [], [], []
for t in range(T):                                      # decode one token at a time
    xt = x[t:t + 1]
    k_cache.append(xt @ Wk)                             # compute K and V for the NEW token only ...
    v_cache.append(xt @ Wv)
    K, V = torch.cat(k_cache), torch.cat(v_cache)       # ... and reuse every earlier one
    q = xt @ Wq
    outs.append(F.scaled_dot_product_attention(q[None], K[None], V[None])[0])
print("max |cached - full| =", (torch.cat(outs) - full_attention(x)).abs().max().item())

# ---------- 2. A real model: generate() with and without the cache ----------
repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
messages = [{"role": "user", "content": "Explain in a short paragraph why the sky is blue."}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
results = {}
for use_cache in (True, False):
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=200, min_new_tokens=200, do_sample=False,
                         use_cache=use_cache, pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    results[use_cache] = out
    print(f"use_cache={use_cache!s:5}  prompt={inputs['input_ids'].shape[1]} tokens  "
          f"generated=200  time={dt:5.1f}s  ({200 / dt:5.1f} tokens/s)")
print("identical outputs:", torch.equal(results[True], results[False]))
```

Output from our run (timings depend on your hardware):

```text
max |cached - full| = 8.344650268554688e-07
use_cache=True   prompt=41 tokens  generated=200  time= 16.6s  ( 12.1 tokens/s)
use_cache=False  prompt=41 tokens  generated=200  time= 45.1s  (  4.4 tokens/s)
identical outputs: True
```

The cached and full computations agree to within floating-point rounding (about $10^{-6}$), and the
real model generates *identical* tokens with and without its cache, 2.7 times faster with it. The gap
widens with length: without a cache, step $t$ reprocesses $t$ tokens, so total work grows with the
square of the output length, while with a cache each step's projection work is constant and only the
attention over the cache grows.

Two details in part 1 are worth noting. The single new query attends to all cached keys, so no mask is
needed. If you pass `is_causal=True` to PyTorch's attention with one query and many keys, PyTorch
aligns the causal mask to the *top-left*, and the query sees only the first key. This is a classic bug
when people add a cache to their own model; Lab 3.3 builds the correct mask for the general case.

### The cost: memory

§3.3 computed the price: for a Llama-3-8B-like model, 128 KiB per token, 16 GiB for a single
128k-token sequence. The cache, not the weights, limits how many concurrent users and how much context
a GPU can serve. Every serious technique in this space attacks it:

- **Fewer KV heads:** GQA and MQA (§2.8), or MLA's compressed latents (§3.2).
- **Lower precision:** an FP8 KV cache halves its size compared with BF16 and is supported by engines
  such as vLLM, at a small quality cost that you should measure.
- **Bounded attention:** sliding-window layers keep only the last $W$ tokens (§3.2). StreamingLLM (Xiao
  et al., 2023) keeps the first few "attention sink" tokens plus a recent window, so a model can run
  indefinitely without its cache growing. Eviction methods such as H2O (Zhang et al., 2023) keep only the
  most-attended tokens.
- **Offloading:** move inactive caches to CPU memory or disk and reload them when the conversation
  resumes.

### PagedAttention and prefix caching

Early serving systems reserved one contiguous cache region per request, sized for the *maximum*
possible length. Most of it sat empty: Kwon et al. (2023) measured that existing systems used only
about 20–38% of their KV-cache memory for actual token states. Their **PagedAttention**, the core of
vLLM, borrows the idea of virtual-memory paging from operating systems. The cache is divided into
fixed-size blocks, typically 16 tokens, allocated on demand, and each sequence has a block table that
maps its logical blocks to physical ones. Fragmentation nearly disappears, so more sequences fit in a
batch, and the paper reported 2–4× higher throughput than earlier systems at the same latency.

Blocks also make sharing cheap. If many requests start with the same system prompt and tool
definitions, their KV blocks need to be computed and stored only once:

```mermaid
flowchart TB
    S["Shared prefix: system prompt + tool definitions<br/>KV blocks computed once, reference-counted"]
    S --> A["Request A<br/>own blocks: question + answer"]
    S --> B["Request B<br/>own blocks: question + answer"]
    S --> C["Request C<br/>own blocks: question + answer"]
```

*Figure 3.10 — Prefix caching with paged KV memory. Requests that share a prefix share its cache
blocks, so the prefix is prefilled once instead of once per request.*

Figure 3.10 is **prefix caching**. vLLM implements it with hashed blocks (automatic prefix caching),
and SGLang with a radix tree over token sequences (RadixAttention; Zheng et al., 2023). It cuts both
time to first token and compute for shared prefixes. Hosted APIs expose the same mechanism as *prompt
caching*: cached input tokens are billed at a discount and processed faster, provided the prefix
matches exactly. That is the engineering reason behind the Tip in §3.4 to put stable content first
(§11.6 implements it).

> [!IMPORTANT]
> **Interview focus:** "What is the KV cache, why does it make decoding memory-bound, and how do
> PagedAttention and prefix caching help?" Derive the cache size per token, explain prefill versus
> decode, and name the levers: GQA/MLA, FP8 cache, paging, prefix sharing, windows and offloading.

---

## 3.10 Quantization

**Quantization** stores weights, and sometimes activations and the KV cache, in fewer bits. Its three
benefits follow from §3.3 and §3.9. Smaller weights fit on smaller or fewer GPUs. They leave more
memory for the KV cache, which means more concurrent users. And because decode is limited by how fast
weights stream from memory, fewer bytes per weight means faster generation. The price is accuracy,
which you must measure rather than assume.

### The formats

Chapter 1 (§1.8) introduced FP32, FP16, BF16 and FP8. Quantized inference adds integer and 4-bit
formats. Their properties can be read directly from their bit layouts:

```python
import torch

for dt in (torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2):
    fi = torch.finfo(dt)
    print(f"{str(dt).split('.')[-1]:14} {fi.bits:2d} bits  max={fi.max:<10.4g} smallest normal={fi.smallest_normal:<9.3g} "
          f"step above 1.0={fi.eps:g}")


def e2m1(bits: int) -> float:
    """Decode a 4-bit FP4 (E2M1) pattern: 1 sign bit, 2 exponent bits (bias 1), 1 mantissa bit."""
    sign, exp, man = bits >> 3, (bits >> 1) & 0b11, bits & 0b1
    magnitude = man * 0.5 if exp == 0 else (1 + man / 2) * 2 ** (exp - 1)   # exp == 0: subnormal
    return -magnitude if sign else magnitude


print("INT4 levels     :", list(range(-8, 8)), "(times a per-group scale)")
print("FP4 E2M1 levels :", sorted({e2m1(b) for b in range(16)}), "(times a per-block scale)")
```

Expected output:

```text
bfloat16       16 bits  max=3.39e+38   smallest normal=1.18e-38  step above 1.0=0.0078125
float16        16 bits  max=6.55e+04   smallest normal=6.1e-05   step above 1.0=0.000976562
float8_e4m3fn   8 bits  max=448        smallest normal=0.0156    step above 1.0=0.125
float8_e5m2     8 bits  max=5.734e+04  smallest normal=6.1e-05   step above 1.0=0.25
INT4 levels     : [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7] (times a per-group scale)
FP4 E2M1 levels : [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] (times a per-block scale)
```

A 4-bit format has only 16 bit patterns; FP4 spends two of them on +0 and −0, so it has 15 distinct
values. Everything depends on the **scale** that maps those few levels onto the real weight range.
The table extends the one in §1.8:

| Format | Bits per value | Levels | Scale | Where you meet it |
|--------|----------------|--------|-------|-------------------|
| FP8 E4M3 / E5M2 | 8 | 256 (floating-point) | Per tensor or per channel | Weights, activations and KV cache on NVIDIA Hopper, Ada and Blackwell GPUs; some models are released in FP8 |
| INT8 | 8 | 256 integers, $-128$ to $127$ | Per channel (row), or per block of 32 in GGUF | LLM.int8(), SmoothQuant W8A8, GGUF Q8_0 |
| INT4 | 4 | 16 integers, $-8$ to $7$ | Per group of 32–128 weights | GPTQ and AWQ checkpoints, GGUF Q4 variants |
| NF4 | 4 | 16 levels placed at quantiles of a normal distribution | Per block of 64 weights | QLoRA base weights, via bitsandbytes |
| FP4 (MXFP4, NVFP4) | 4 | 15 values: $\pm\{0.5, 1, 1.5, 2, 3, 4, 6\}$ and 0 | Shared per block of 32 (MX) or 16 (NV) values | Blackwell GPUs; gpt-oss ships its MoE weights in MXFP4 |

NF4 (Dettmers et al., 2023) puts its 16 levels where normally distributed weights are densest, near
zero, so it wastes fewer levels than evenly spaced INT4. FP4 does something similar with its exponent:
its levels are closer together near zero.

### How quantization works

**Symmetric round-to-nearest (RTN)** quantization, the simplest method, maps a group of weights $w$
to integers $q$ with one scale $s$:

$$
s = \frac{\max_i |w_i|}{q_{\max}}, \qquad q_i = \operatorname{round}(w_i / s), \qquad \hat{w}_i = s \cdot q_i,
$$

where $q_{\max} = 127$ for INT8 and 7 for INT4. Asymmetric variants add a zero point to use the full
range when weights are not centred on zero. The key choice is **granularity**, how many weights share
one scale. A single large weight (an *outlier*) inflates the scale for its whole group, so every other
weight in the group is rounded coarsely. Smaller groups confine the damage, at the cost of storing more
scales.

Here is RTN applied to SmolLM2-135M, first to one matrix and then to every attention and MLP
projection, with the effect measured as perplexity on the WikiText-2 test set:

```python
"""quant.py — weight quantization from scratch, and its effect on a real model's perplexity."""
import math
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)


def quantize_dequantize(w: torch.Tensor, bits: int, group_size: int | None) -> torch.Tensor:
    """Symmetric round-to-nearest quantization. group_size=None means one scale per output row."""
    qmax = 2 ** (bits - 1) - 1                                   # 127 for int8, 7 for int4
    rows, cols = w.shape
    g = cols if group_size is None else group_size
    pad = (-cols) % g                                            # zero-pad rows to a multiple of g
    wg = F.pad(w, (0, pad)).reshape(rows, -1, g)                 # (rows, groups, g)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax   # one scale per group
    q = torch.clamp(torch.round(wg / scale), -qmax - 1, qmax)    # the small integers you would store
    return (q * scale).reshape(rows, -1)[:, :cols]               # dequantize and drop the padding


def per_tensor(w: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().max() / qmax                                 # one scale for the whole matrix
    return torch.clamp(torch.round(w / scale), -qmax - 1, qmax) * scale


repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
base = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()

w = base.model.layers[0].mlp.down_proj.weight.clone()
print(f"down_proj weight {tuple(w.shape)}: max |w| = {w.abs().max():.3f}, std = {w.std():.4f}, "
      f"max/std = {w.abs().max() / w.std():.1f}")
for label, wq in [("int8 per-tensor", per_tensor(w, 8)),
                  ("int8 per-row", quantize_dequantize(w, 8, None)),
                  ("int4 per-tensor", per_tensor(w, 4)),
                  ("int4 per-row", quantize_dequantize(w, 4, None)),
                  ("int4 groups of 128", quantize_dequantize(w, 4, 128)),
                  ("int4 groups of 32", quantize_dequantize(w, 4, 32))]:
    rel = ((wq - w).norm() / w.norm()).item()
    print(f"  {label:20} relative error = {rel:.4f}")

# ---------- perplexity on WikiText-2 (test split), first 16,384 tokens, 512-token windows ----------
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt")["input_ids"][:, :16384]


def perplexity(model) -> float:
    nll, count = 0.0, 0
    for i in range(0, ids.shape[1], 512):
        chunk = ids[:, i:i + 512]
        loss = model(input_ids=chunk, labels=chunk).loss        # mean NLL over chunk_len - 1 predictions
        nll += loss.item() * (chunk.shape[1] - 1)
        count += chunk.shape[1] - 1
    return math.exp(nll / count)


def projections(m):
    for layer in m.model.layers:                                 # every attention and MLP projection
        yield from (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                    layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)


def quantized_copy(bits: int, group_size: int | None, mode: str):
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    for lin in projections(m):
        lin.weight.copy_(per_tensor(lin.weight, bits) if mode == "tensor"
                         else quantize_dequantize(lin.weight, bits, group_size))
    return m


def bits_per_weight(bits: int, group_size: int | None, mode: str) -> float:
    """Average storage cost including one FP16 scale per group (per row, or per matrix)."""
    total_w = total_bits = 0
    for lin in projections(base):
        rows, cols = lin.weight.shape
        n_scales = 1 if mode == "tensor" else rows * math.ceil(cols / (group_size or cols))
        total_w += rows * cols
        total_bits += rows * cols * bits + 16 * n_scales
    return total_bits / total_w


n_quant = sum(lin.weight.numel() for lin in projections(base))
print(f"\nquantized parameters: {n_quant:,} of {sum(p.numel() for p in base.parameters()):,} "
      "(embeddings and norms stay in full precision)")
t0 = time.time()
print(f"{'FP32 baseline':20} perplexity = {perplexity(base):7.2f}")
for label, bits, gs, mode in [("int8 per-row", 8, None, "row"),
                              ("int4 groups of 32", 4, 32, "group"),
                              ("int4 groups of 128", 4, 128, "group"),
                              ("int4 per-row", 4, None, "row"),
                              ("int4 per-tensor", 4, None, "tensor"),
                              ("int3 groups of 32", 3, 32, "group")]:
    ppl = perplexity(quantized_copy(bits, gs, mode))
    print(f"{label:20} perplexity = {ppl:7.2f}   ({bits_per_weight(bits, gs, mode):.2f} bits/weight incl. FP16 scales)")
print(f"({time.time() - t0:.0f}s)")
```

Output from our run (the numbers are deterministic; the final timing depends on your hardware):

```text
down_proj weight (576, 1536): max |w| = 2.875, std = 0.1930, max/std = 14.9
  int8 per-tensor      relative error = 0.0339
  int8 per-row         relative error = 0.0092
  int4 per-tensor      relative error = 0.5872
  int4 per-row         relative error = 0.1665
  int4 groups of 128   relative error = 0.1257
  int4 groups of 32    relative error = 0.1012

quantized parameters: 106,168,320 of 134,515,008 (embeddings and norms stay in full precision)
FP32 baseline        perplexity =   22.51
int8 per-row         perplexity =   22.58   (8.02 bits/weight incl. FP16 scales)
int4 groups of 32    perplexity =   29.14   (4.50 bits/weight incl. FP16 scales)
int4 groups of 128   perplexity =   33.71   (4.14 bits/weight incl. FP16 scales)
int4 per-row         perplexity =   45.75   (4.02 bits/weight incl. FP16 scales)
int4 per-tensor      perplexity = 4066872.13   (4.00 bits/weight incl. FP16 scales)
int3 groups of 32    perplexity =  121.15   (3.50 bits/weight incl. FP16 scales)
(246s)
```

**What the numbers show.**

- **Outliers dominate.** The largest weight in this matrix is 14.9 standard deviations from zero. With
  one INT4 scale for the whole matrix, the step between levels is $2.875 / 7 \approx 0.41$, about twice
  the typical weight's magnitude, so most weights round to zero. The relative error is 59% and the model
  is destroyed: perplexity rises from 22.5 to over four million.
- **Granularity is the cure.** Per-row scales cut the error to 17%, groups of 128 to 13%, and groups of 32
  to 10%. Perplexity follows: 45.8, 33.7, 29.1. The scales cost only 0.02 to 0.5 bits per weight.
- **INT8 is nearly free.** Per-row INT8 changes perplexity by 0.3% at half the size of BF16. Weight-only
  INT8 is safe almost everywhere.
- **INT4 with naive rounding is not free, especially for small models.** Even the best INT4 variant here
  raises this 135M model's perplexity by 29%, and 3 bits ruins it. Larger models tolerate quantization
  better, and the calibrated methods below reduce the loss substantially. Always evaluate the quantized
  model on your own task.

The listing quantizes only the 106 million parameters in the transformer layers. The embedding matrix
and norms stay in full precision, a common choice because the embedding table is sensitive and, in
large models, a small share of parameters.

### Better methods than rounding

| Method | Idea | Typical use |
|--------|------|-------------|
| LLM.int8() (Dettmers et al., 2022) | INT8 matrix multiply, with the few outlier feature dimensions computed in FP16 | 8-bit inference via bitsandbytes |
| SmoothQuant (Xiao et al., 2023) | Move activation outliers into the weights with per-channel scaling, so both can be INT8 (W8A8) | Compute-bound serving where INT8 tensor cores help |
| GPTQ (Frantar et al., 2023) | Quantize weights column by column, using second-order information from calibration data to compensate for each rounding error in the remaining weights | 3–4-bit weight-only checkpoints for GPU serving |
| AWQ (Lin et al., 2024) | Protect the ~1% of weight channels that see large activations by scaling them before quantization; no backpropagation needed | 4-bit weight-only checkpoints; widely supported in vLLM |
| NF4 + double quantization (QLoRA; Dettmers et al., 2023) | NF4 base weights, with the scales themselves quantized; LoRA adapters trained on top | Fine-tuning large models on one GPU (§8.7) |
| GGUF k-quants (llama.cpp) | Block-wise 2–8-bit formats with mixed precision across tensors, such as Q4_K_M and Q8_0 | CPU, Apple silicon and consumer GPUs via llama.cpp and Ollama |
| FP8 / FP4 (hardware formats) | Native low-precision tensor-core arithmetic, with scales per tensor, channel or block | Datacenter serving on Hopper-class (FP8) and Blackwell-class (FP4) GPUs |

**Weight-only versus weight-and-activation.** Weight-only methods (GPTQ, AWQ, GGUF, NF4) store weights
in low precision and dequantize them inside the kernel. They speed up memory-bound decode, but not
compute-bound prefill, because the arithmetic still runs in 16 bits. Weight-and-activation methods
(W8A8, FP8) also make the arithmetic cheaper, which helps prefill and large-batch throughput, but they
need hardware support and careful handling of activation outliers.

```mermaid
flowchart TB
    H{"Where will the<br/>model run?"} -- "NVIDIA datacenter GPU<br/>(Hopper, Ada, Blackwell)" --> F["FP8 weights + FP8 KV cache;<br/>INT4 AWQ/GPTQ or FP4<br/>when memory is tight"]
    H -- "Older or consumer<br/>NVIDIA GPU" --> G["INT4 AWQ or GPTQ<br/>with vLLM, or GGUF"]
    H -- "CPU, Apple silicon,<br/>laptop" --> L["GGUF Q4_K_M to Q8_0<br/>with llama.cpp or Ollama;<br/>MLX on Apple silicon"]
    H -- "Fine-tuning on<br/>one GPU" --> Q["NF4 base + LoRA<br/>(QLoRA, bitsandbytes)"]
```

*Figure 3.11 — Choosing a quantization path by deployment target. In every branch, evaluate the
quantized model on your own task before shipping it.*

Figure 3.11 reflects a practical rule: the right format is the one your hardware and serving engine
execute efficiently. A format your engine cannot run quickly gives you the memory savings but not the
speed. Many popular open models are published in several pre-quantized variants, so you often choose
rather than quantize yourself. Chapter 8 (§8.14) quantizes a fine-tuned model for serving.

> [!WARNING]
> Perplexity is a convenient proxy, but quantization can damage specific abilities, such as long-context
> retrieval, code, math and non-English text, more than average perplexity suggests. Compare the
> quantized and original models on your own evaluation set (§3.12, Chapter 12) and on the context lengths
> you serve.

> [!IMPORTANT]
> **Interview focus:** "How does quantization work, and what does it cost?" Explain scales and
> granularity, why outliers matter, weight-only versus W8A8, and how GPTQ and AWQ improve on rounding.
> Then do the sizing: a 70B model drops from 140 GB in BF16 to about 35–40 GB in INT4, which moves it from
> two GPUs to one.

---

## 3.11 Inference Optimization and Serving Engines

### The metrics that matter

Users experience a streamed response through three numbers, and operators pay for a fourth:

- **Time to first token (TTFT):** queueing plus prefill. It decides whether the product feels responsive.
- **Time per output token (TPOT)**, also called inter-token latency: the decode step time. It decides
  streaming speed; reading speed is a few tokens per second, so TPOT matters most when output is long or
  feeds another program.
- **End-to-end latency:** approximately $\text{TTFT} + \text{TPOT} \times (n_{\text{out}} - 1)$.
- **Throughput:** total tokens per second across all requests, which determines cost per token. Because
  raw throughput can be raised by letting latency grow, serving papers also report **goodput**: the rate
  of requests that meet their latency targets (Zhong et al., 2024).

Latency and throughput pull against each other. Larger batches raise throughput but lengthen each step,
so every serving configuration is a choice on that trade-off curve, made explicit by targets such as
"p95 TTFT under 1 second and TPOT under 50 ms".

### Why decode is memory-bound: a roofline view

A GPU can do a fixed number of operations per second and move a fixed number of bytes per second. The
ratio, FLOPs per byte, is the **ridge point**. A computation that does fewer FLOPs per byte than this is
limited by memory bandwidth; one that does more is limited by compute:

```python
PEAK_FLOPS, BANDWIDTH = 989e12, 3.35e12          # H100 SXM: dense BF16 FLOP/s and HBM bytes/s
N, BYTES_PER_PARAM = 8e9, 2                      # an 8B model in BF16

ridge = PEAK_FLOPS / BANDWIDTH
print(f"ridge point: {ridge:.0f} FLOPs must be done per byte read to keep the GPU busy")
for batch in (1, 8, 64, 256, 512):
    flops = 2 * N * batch                        # one decode step: ~2 FLOPs per parameter per sequence
    bytes_read = N * BYTES_PER_PARAM             # every weight is read once per step (KV reads ignored)
    t_compute, t_memory = flops / PEAK_FLOPS, bytes_read / BANDWIDTH
    step = max(t_compute, t_memory)
    bound = "memory" if t_memory > t_compute else "compute"
    print(f"decode batch {batch:3d}: {flops / bytes_read:4.0f} FLOPs/byte -> {bound:7}-bound, "
          f"step >= {step * 1e3:5.2f} ms, aggregate <= {batch / step:8,.0f} tokens/s")

prompt_tokens, mfu = 2000, 0.5
t_prefill = 2 * N * prompt_tokens / (PEAK_FLOPS * mfu)
print(f"prefill of {prompt_tokens} tokens: {2 * N * prompt_tokens:.1e} FLOPs -> ~{t_prefill * 1e3:.0f} ms at "
      f"{mfu:.0%} MFU (compute-bound; reading the weights takes only {N * BYTES_PER_PARAM / BANDWIDTH * 1e3:.1f} ms)")
```

Expected output:

```text
ridge point: 295 FLOPs must be done per byte read to keep the GPU busy
decode batch   1:    1 FLOPs/byte -> memory -bound, step >=  4.78 ms, aggregate <=      209 tokens/s
decode batch   8:    8 FLOPs/byte -> memory -bound, step >=  4.78 ms, aggregate <=    1,675 tokens/s
decode batch  64:   64 FLOPs/byte -> memory -bound, step >=  4.78 ms, aggregate <=   13,400 tokens/s
decode batch 256:  256 FLOPs/byte -> memory -bound, step >=  4.78 ms, aggregate <=   53,600 tokens/s
decode batch 512:  512 FLOPs/byte -> compute-bound, step >=  8.28 ms, aggregate <=   61,812 tokens/s
prefill of 2000 tokens: 3.2e+13 FLOPs -> ~65 ms at 50% MFU (compute-bound; reading the weights takes only 4.8 ms)
```

At batch size 1, decoding does one floating-point operation per byte it reads, about 300 times below the
ridge point: the GPU's arithmetic units are idle almost all the time, waiting for weights. The upper
bound of 209 tokens per second is simply memory bandwidth divided by model size. Batching is nearly free
until the ridge point: each weight read is reused by every sequence in the batch, so 64 sequences take
the same 4.78 ms per step as one, and aggregate throughput rises 64-fold. Prefill sits on the other side
of the ridge. A 2,000-token prompt needs about 65 ms of arithmetic but only 4.8 ms to read the weights.

The model is simplified. It ignores KV-cache reads, which grow with batch size and context length and
eventually dominate memory traffic in long-context serving, and real kernels reach only part of peak
bandwidth and compute. The conclusions still hold, and they explain nearly every optimization below:

| Phase | Bound by | Levers |
|-------|----------|--------|
| Prefill (TTFT) | Compute | Prefix caching, shorter prompts, FlashAttention, chunked prefill, more GPUs (tensor parallelism) |
| Decode (TPOT and throughput) | Memory bandwidth | Batching, weight quantization, KV-cache compression, speculative decoding, faster memory |

### Measuring it on a laptop

The same reasoning applies on a CPU, with a twist:

```python
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
for repo in ("HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"):
    tok = AutoTokenizer.from_pretrained(repo)
    for dtype in (torch.float32, torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).eval()
        n_params = sum(p.numel() for p in model.parameters())
        weight_bytes = n_params * (4 if dtype == torch.float32 else 2)
        inputs = tok("Once upon a time", return_tensors="pt")
        model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)  # warm-up
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=128, min_new_tokens=128, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        dt = time.perf_counter() - t0
        tps = 128 / dt
        print(f"{repo.split('/')[-1]:24} {str(dtype).split('.')[-1]:9} weights={weight_bytes / 1e6:6.0f} MB  "
              f"{tps:5.1f} tokens/s  -> weights streamed ~{tps * weight_bytes / 1e9:5.1f} GB/s")
```

Output from our run on a laptop CPU (yours will differ):

```text
SmolLM2-135M-Instruct    float32   weights=   538 MB   10.8 tokens/s  -> weights streamed ~  5.8 GB/s
SmolLM2-135M-Instruct    bfloat16  weights=   269 MB   21.2 tokens/s  -> weights streamed ~  5.7 GB/s
SmolLM2-360M-Instruct    float32   weights=  1447 MB    6.5 tokens/s  -> weights streamed ~  9.4 GB/s
SmolLM2-360M-Instruct    bfloat16  weights=   724 MB   12.2 tokens/s  -> weights streamed ~  8.8 GB/s
```

Halving the bytes per weight nearly doubles the 135M model's speed (10.8 to 21.2 tokens per second), as
the memory-bound picture predicts. But the 360M model, with 2.7 times the weights, is only 1.7 times
slower, and it streams weights 1.6 times as fast. Neither model is close to the memory's real bandwidth.
For such small models, a fixed cost per step dominates: Python and framework overhead and the launch of
hundreds of small operations across 30 or 32 layers, independent of matrix size. Serving engines attack
this overhead with fused kernels and, on GPUs, CUDA graphs that replay a whole decode step as one
launch. The lesson for your own benchmarks: measure before assuming that a smaller or more quantized
model will be proportionally faster.

### Batching: static, continuous and chunked

The memory-bound picture has a second consequence. A decode step reads every weight once, whether it
computes the next token for one sequence or for sixteen, so running several sequences together in
one step should multiply throughput almost for free:

```python
"""batching.py — batching several sequences into one decode step multiplies throughput."""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo, padding_side="left")      # left-pad so all prompts end together
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
prompts = [f"Write a short note about topic number {i}." for i in range(16)]
NEW = 64

model.generate(**tok(prompts[:2], return_tensors="pt", padding=True), max_new_tokens=4,
               pad_token_id=tok.eos_token_id)                        # warm-up
base = None
for batch in (1, 2, 4, 8, 16):
    inputs = tok(prompts[:batch], return_tensors="pt", padding=True)
    t0 = time.perf_counter()
    model.generate(**inputs, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False,
                   pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    tps = batch * NEW / dt
    base = base or tps
    print(f"batch {batch:2d}: {dt / NEW * 1e3:6.1f} ms per decode step   {tps:6.1f} tokens/s in total "
          f"({tps / base:4.1f}x batch 1)")
```

Output from our run on a laptop CPU (yours will differ):

```text
batch  1:   71.5 ms per decode step     14.0 tokens/s in total ( 1.0x batch 1)
batch  2:   56.2 ms per decode step     35.6 tokens/s in total ( 2.5x batch 1)
batch  4:   95.0 ms per decode step     42.1 tokens/s in total ( 3.0x batch 1)
batch  8:  141.4 ms per decode step     56.6 tokens/s in total ( 4.0x batch 1)
batch 16:  161.4 ms per decode step     99.1 tokens/s in total ( 7.1x batch 1)
```

Sixteen sequences share a decode step that takes 2.3 times as long as a single sequence's step, so total
throughput rises 7.1 times. Three details deserve attention:

- **Batching trades per-user speed for total throughput.** Every user in the batch of 16 waits 161 ms per
  token instead of 72 ms. Serving engines expose this trade-off as a cap on concurrent sequences (vLLM's
  `--max-num-seqs`), which you tune against your latency target.
- **On a CPU the gain flattens early.** A CPU has far less arithmetic throughput per byte of memory
  bandwidth than a GPU, so its ridge point arrives at a much smaller batch, and the step time already
  grows noticeably at batch 4. A GPU stays memory-bound up to batch sizes in the hundreds (the ridge point
  computed above), which is why GPU serving engines batch aggressively.
- **Small-batch timings are noisy.** Batch 2 was faster per step than batch 1 in repeated runs on our
  laptop, most likely a quirk of how the CPU math library handles single-row matrix products. The batch-1
  figure also differs from the throughput table above, because the prompt and the output length differ and
  laptop CPU speed varies between runs. Trust trends over single numbers, and repeat measurements before
  drawing conclusions from small differences.

Batching has a catch: requests arrive at different times and finish at different lengths. **Static
batching** forms a batch and runs it until its longest sequence finishes, while finished slots sit idle
and new requests wait. **Continuous batching**, also called iteration-level scheduling (Yu et al., 2022,
"Orca"), re-forms the batch at *every* decode step: finished sequences leave immediately and queued
requests join. Consider four requests needing 8, 3, 3 and 2 output tokens on a server with two batch
slots:

| Decode step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|-------------|---|---|---|---|---|---|---|---|---|----|----|
| Static, slot 1 | A | A | A | A | A | A | A | A | C | C | C |
| Static, slot 2 | B | B | B | · | · | · | · | · | D | D | · |
| Continuous, slot 1 | A | A | A | A | A | A | A | A | | | |
| Continuous, slot 2 | B | B | B | C | C | C | D | D | | | |

Static batching needs 11 steps with 6 of its 22 slot-steps idle, and requests C and D wait 8 steps
before starting. Continuous batching finishes everything in 8 steps with no idle slots. Admitting
sequences whose final length is unknown is exactly what paged KV memory (§3.9) makes possible, which is
why continuous batching and PagedAttention arrived together in modern engines.

One problem remains. When a long prompt joins, its prefill is a large compute-bound operation, and every
decoding sequence in the batch stalls until it finishes, causing a visible hiccup in their streams.
**Chunked prefill** (Agrawal et al., 2024, "Sarathi-Serve") splits long prefills into chunks and mixes
them into decode steps, keeping TPOT stable for everyone else.

### FlashAttention

Standard attention materializes the $T \times T$ score matrix in GPU memory: written after $QK^\top$,
read for the softmax, written again, read for the multiplication by $V$. For long sequences this memory
traffic, not the arithmetic, dominates. **FlashAttention** (Dao et al., 2022) computes exactly the same
result in tiles that fit in the GPU's small, fast on-chip SRAM. It streams blocks of $K$ and $V$ past
each block of $Q$ and keeps a running softmax (the *online softmax* trick of rescaling partial sums), so
the full score matrix never exists in main memory. Attention memory becomes linear in sequence length
instead of quadratic, and wall-clock time drops severalfold because memory traffic drops. FlashAttention-2
(Dao, 2023) improved parallelism and work partitioning; FlashAttention-3 (Shah et al., 2024) uses
asynchronous execution and FP8 on Hopper GPUs. You rarely call it directly: PyTorch's
`scaled_dot_product_attention`, which every listing in Chapters 2 and 3 uses, dispatches to a
FlashAttention kernel on supported GPUs, and serving engines ship their own variants for paged caches.
This is why the memory table in §2.7, which assumed materialized scores, is pessimistic for modern
inference.

### Speculative decoding

Decode is memory-bound, so a forward pass over a few tokens costs about the same as over one: the
weights are read once either way. **Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023)
exploits this. A small, fast **draft model** proposes $k$ tokens; the large **target model** scores all
of them in one forward pass and accepts the longest prefix that matches what it would have generated,
plus one token of its own. With greedy decoding the output is identical to the target's alone. With
sampling, an acceptance rule based on the two models' probabilities provably preserves the target's
output distribution. Leviathan et al. reported 2–3× faster generation on T5-XXL, and Chen et al. 2–2.5×
on the 70B Chinchilla model.

Hugging Face exposes speculative decoding as *assisted generation*: pass the draft model as
`assistant_model`. The two models must share a tokenizer, as SmolLM2-135M and SmolLM2-360M do:

```python
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
target_repo, draft_repo = "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(target_repo)              # both models share this tokenizer
target = AutoModelForCausalLM.from_pretrained(target_repo, dtype=torch.float32).eval()
draft = AutoModelForCausalLM.from_pretrained(draft_repo, dtype=torch.float32).eval()

messages = [{"role": "user", "content": "List five tips for writing clean Python code."}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
common = dict(max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)

target.generate(**inputs, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id)   # warm-up
timings, outputs = {}, {}
for label, extra in [("target alone", {}), ("target + 135M draft", {"assistant_model": draft})]:
    t0 = time.perf_counter()
    out = target.generate(**inputs, **common, **extra)
    timings[label] = time.perf_counter() - t0
    outputs[label] = out
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    print(f"{label:22} {n_new} tokens in {timings[label]:5.1f}s = {n_new / timings[label]:5.1f} tokens/s")
print("identical outputs:", torch.equal(outputs["target alone"], outputs["target + 135M draft"]))
print(f"speed-up: {timings['target alone'] / timings['target + 135M draft']:.2f}x")
```

Output from our run on a laptop CPU (yours will differ):

```text
target alone           146 tokens in  19.2s =   7.6 tokens/s
target + 135M draft    146 tokens in  28.2s =   5.2 tokens/s
identical outputs: True
speed-up: 0.68x
```

The output is identical, as promised, but generation got *slower*. To see why, here is the algorithm
written out, counting the expensive target passes:

```python
"""spec_scratch.py — greedy speculative decoding from scratch: count target passes and acceptance."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")      # shared by both models
target = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct", dtype=torch.float32).eval()
draft = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32).eval()


def greedy(model, ids: torch.Tensor, max_new: int) -> torch.Tensor:
    for _ in range(max_new):                          # one target forward pass per generated token
        nxt = model(ids).logits[0, -1].argmax()
        ids = torch.cat([ids, nxt.view(1, 1)], dim=1)
        if nxt.item() == tok.eos_token_id:
            break
    return ids


def speculative(target, draft, ids: torch.Tensor, max_new: int, k: int = 4):
    n_prompt, target_passes, accepted, rejected = ids.shape[1], 0, 0, 0
    while ids.shape[1] - n_prompt < max_new:
        cand = ids
        for _ in range(k):                            # 1. the cheap draft proposes k tokens greedily
            cand = torch.cat([cand, draft(cand).logits[0, -1].argmax().view(1, 1)], dim=1)
        proposal = cand[0, ids.shape[1]:]
        # 2. ONE target pass scores every proposed position (+1 bonus position at the end)
        choice = target(cand).logits[0, ids.shape[1] - 1:].argmax(-1)          # (k + 1,)
        target_passes += 1
        n_ok = 0                                      # 3. keep the longest prefix the target agrees with
        while n_ok < k and proposal[n_ok] == choice[n_ok]:
            n_ok += 1
        accepted, rejected = accepted + n_ok, rejected + (n_ok < k)    # at most one rejection per pass
        new = torch.cat([proposal[:n_ok], choice[n_ok:n_ok + 1]])               # + the target's own next token
        ids = torch.cat([ids, new.view(1, -1)], dim=1)
        if tok.eos_token_id in new.tolist():
            break
    return ids, target_passes, accepted / (accepted + rejected)      # per-token acceptance probability


messages = [{"role": "user", "content": "List five tips for writing clean Python code."}]
prompt = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")["input_ids"]
N = 120
ref = greedy(target, prompt, N)
spec, passes, alpha = speculative(target, draft, prompt, N, k=4)
n_ref, n_spec = ref.shape[1] - prompt.shape[1], spec.shape[1] - prompt.shape[1]
m = min(n_ref, n_spec)
print(f"plain greedy:        {n_ref} tokens, {n_ref} target passes")
print(f"speculative (k=4):   {n_spec} tokens, {passes} target passes ({n_spec / passes:.2f} tokens per pass)")
print(f"per-token acceptance rate of draft tokens: {alpha:.2f}")
print("same first", m, "tokens as plain greedy:", torch.equal(ref[0, :prompt.shape[1] + m], spec[0, :prompt.shape[1] + m]))
expected = (1 - alpha ** 5) / (1 - alpha)
print(f"expected tokens per pass if acceptances were independent, (1 - a^(k+1)) / (1 - a) = {expected:.2f}")
```

For clarity the listing recomputes every forward pass from scratch instead of keeping KV caches for the
two models. That changes the cost, not the counts. Output from our run:

```text
plain greedy:        120 tokens, 120 target passes
speculative (k=4):   120 tokens, 37 target passes (3.24 tokens per pass)
per-token acceptance rate of draft tokens: 0.80
same first 120 tokens as plain greedy: True
expected tokens per pass if acceptances were independent, (1 - a^(k+1)) / (1 - a) = 3.35
```

Speculation worked as designed: the target ran 37 times instead of 120, and the output is token for
token the same. The draft agreed with the target on 80% of the tokens it proposed. If each proposed
token were accepted independently with probability $\alpha$, a round of $k$ proposals would yield
$(1-\alpha^{k+1})/(1-\alpha)$ tokens on average: 3.35 here, close to the 3.24 we measured.

So why was assisted generation *slower*? Because a round costs more than one target pass. Let $c$ be
the time of one draft step divided by the time of one target step. One round costs $k$ draft steps plus
one verification pass, so Leviathan et al. derive an expected speed-up of

$$
\text{speed-up} = \frac{1-\alpha^{k+1}}{(1-\alpha)\,(kc+1)}
$$

assuming verification costs the same as one ordinary target step. On our CPU the 135M draft is not
cheap relative to the 360M target. The throughput table above measured 10.8 versus 6.5 tokens per
second, so $c \approx 6.5/10.8 = 0.60$. With $\alpha \approx 0.80$ and $k = 4$ the formula predicts
$3.35 / (4 \times 0.60 + 1) \approx 0.99$: break-even at best, before any other cost. The measured
0.68× is lower, for two reasons:

- **Verification is not free on a CPU.** Scoring 5 tokens costs noticeably more than scoring 1.
- **Assisted generation has bookkeeping overhead.** Both models keep caches, and some draft tokens are
  rolled back.

Now take a 70B target with a 1B draft on a GPU, where decode is memory-bound and verifying five tokens
costs about the same as generating one. There $c$ is around 0.05, and the same $\alpha$ and $k$ give
$3.35 / 1.2 \approx 2.8$×. That is the regime of the published 2–3× results. The rule of thumb is that
speculative decoding pays when the draft is at least an order of magnitude cheaper than the target,
the hardware is memory-bound, and the drafts are predictable (code, structured output, text that
quotes its context). Measure on your own traffic before turning it on.

Variants remove the separate draft model. **Medusa** (Cai et al., 2024) adds extra prediction heads to
the target model itself; **EAGLE** (Li et al., 2024) drafts from the target's own hidden features; and
**prompt lookup** (n-gram) decoding copies candidate continuations from the prompt, which works well for
summarization, editing and RAG answers that quote their sources. Engines such as vLLM, SGLang and
TensorRT-LLM support several of these.

### Scaling beyond one GPU

When a model does not fit on one GPU, or one GPU is too slow:

- **Tensor parallelism** splits each weight matrix across GPUs in a node. Every layer then needs an
  all-reduce, so it requires fast interconnects such as NVLink.
- **Pipeline parallelism** assigns consecutive layers to different GPUs or nodes. It tolerates slower
  links but adds pipeline bubbles.
- **Expert parallelism** places different MoE experts on different GPUs (§3.2).
- **Data parallelism** runs independent replicas behind a load balancer: the way to scale throughput
  once one replica's latency is acceptable (§11.9, §11.11).
- **Disaggregated serving** runs prefill and decode on separate GPU pools and transfers the KV cache
  between them, so each phase can be batched and scaled for its own bottleneck (DistServe, Zhong et al.,
  2024; Splitwise, Patel et al., 2024). vLLM, SGLang and NVIDIA's Dynamo support it.

### Serving engines

```mermaid
flowchart TB
    subgraph R1["Request path"]
        direction LR
        C["Clients<br/>OpenAI-compatible HTTP"] --> API["API server<br/>auth, tokenization,<br/>SSE streaming"]
        API --> SCH["Scheduler<br/>continuous batching,<br/>chunked prefill"]
    end
    subgraph R2["Execution and response"]
        direction LR
        KVM["KV cache manager<br/>paged blocks,<br/>prefix cache"] --> W["GPU workers<br/>fused kernels,<br/>tensor-parallel shards"]
        W --> DET["Detokenizer<br/>incremental text, streamed<br/>back through the API server"]
    end
    R1 --> R2
```

*Figure 3.12 — Inside a modern serving engine. The scheduler decides at every step which sequences run;
the KV cache manager decides where their keys and values live.*

Figure 3.12 shows why engines matter more than raw model code. The scheduler and cache manager implement
continuous batching, chunked prefill and prefix caching. The workers run fused attention kernels and,
for large models, tensor-parallel shards. The API server speaks the OpenAI-compatible protocol, so your
application code does not change when you swap engines or move to a hosted API.

| Engine | Strengths | Typical use |
|--------|-----------|-------------|
| vLLM | PagedAttention, continuous batching, broad model and quantization support, prefix caching, speculative decoding | General-purpose GPU serving; the default choice for many teams |
| SGLang | RadixAttention prefix sharing, fast structured outputs, strong performance on multi-turn and agent workloads | High-throughput GPU serving, especially with shared prefixes |
| TensorRT-LLM | NVIDIA-optimized kernels, FP8/FP4, in-flight batching | Maximum performance on NVIDIA hardware, at the cost of a compilation step |
| llama.cpp | C/C++ inference with GGUF quantization on CPU, Apple silicon and consumer GPUs | Local, edge and CPU deployment |
| Ollama | Developer-friendly wrapper around llama.cpp with a model library | Local development and prototyping |
| Hugging Face Transformers | Reference implementations of nearly every model; easy to modify | Research, debugging and experiments, as in this chapter; not a high-throughput server |

All of these expose an OpenAI-compatible HTTP API. vLLM serves one with `vllm serve <model>`, and Ollama
listens on `http://localhost:11434/v1`. Lab 3.5 builds a minimal server of your own to show what these
engines add, and measures TTFT and TPOT.

> [!TIP]
> When you deploy an engine, the settings that matter most are the maximum context length per sequence,
> the maximum number of concurrent sequences, the fraction of GPU memory reserved for weights plus
> cache, the KV-cache precision, prefix caching and chunked prefill. In vLLM these are
> `--max-model-len`, `--max-num-seqs`, `--gpu-memory-utilization`, `--kv-cache-dtype`,
> `--enable-prefix-caching` and `--enable-chunked-prefill`. The memory arithmetic of §3.3 tells you
> what is feasible before you try it.

> [!IMPORTANT]
> **Interview focus:** "How would you make LLM inference faster or cheaper?" Separate prefill (compute)
> from decode (memory bandwidth), then match levers to bottlenecks: continuous batching and paged KV
> memory for throughput; quantization for memory and decode speed; prefix caching and chunked prefill
> for TTFT; speculative decoding for latency at low batch sizes; FlashAttention for long sequences;
> parallelism or disaggregation at scale. Quote the roofline numbers.

---

## 3.12 Model Benchmarking

Benchmarks are how the field compares models, and how you will build a shortlist before testing
candidates on your own data. Using them well requires knowing what each one measures, how it is
scored, and how it can mislead.

### The benchmarks you will see on model cards

| Benchmark | What it measures | Format | Caveats |
|-----------|------------------|--------|---------|
| MMLU (Hendrycks et al., 2021) | Knowledge across 57 subjects | 4-option multiple choice, about 14,000 test questions | Saturated at the frontier; contains labelling errors (Gema et al., 2024) |
| MMLU-Pro (Wang et al., 2024) | Harder knowledge and reasoning | 10-option multiple choice | Less sensitive to guessing and prompt wording than MMLU |
| GPQA Diamond (Rein et al., 2023) | Graduate-level science that is hard to look up | 198 multiple-choice questions | Small, so confidence intervals are wide |
| Humanity's Last Exam (Phan et al., 2025) | Expert-level questions across many fields | Multiple choice and short answer | Built to resist saturation |
| GSM8K (Cobbe et al., 2021), MATH (Hendrycks et al., 2021) | Grade-school and competition mathematics | Free-form final answers | GSM8K is saturated; contamination concerns for both |
| AIME (annual competition) | Hard competition mathematics with integer answers | 15 problems per exam | New problems every year limit contamination, but the sample is tiny |
| HumanEval (Chen et al., 2021) | Writing Python functions | 164 problems checked by unit tests (pass@k) | Saturated and widely contaminated |
| LiveCodeBench (Jain et al., 2024) | Coding on problems published after a model's training cutoff | Continuously updated | Designed to avoid contamination |
| SWE-bench Verified (Jimenez et al., 2024; OpenAI, 2024) | Resolving real GitHub issues in Python repositories | 500 human-validated tasks, judged by tests | Measures agentic coding: the scaffold matters as much as the model |
| IFEval (Zhou et al., 2023) | Following verifiable instructions, such as "use exactly three bullet points" | About 500 prompts, checked by code | Narrow but objective |
| RULER (Hsieh et al., 2024) | Effective long-context capability | Synthetic tasks at configurable lengths | See §3.4 |
| BFCL (Patil et al., 2025) | Function and tool calling | Checks of the generated calls' structure and execution | Relevant to agents (Chapter 9) |
| τ-bench (Yao et al., 2024) | Tool-using agents in simulated customer-service domains | Multi-turn conversations with a simulated user | Reports reliability across repeated trials (pass^k) |
| LMArena (Chiang et al., 2024) | Human preference in open-ended chat | Pairwise votes, converted to Bradley–Terry ratings (§3.7) | Votes reward style and length as well as substance; see Singh et al. (2025) on leaderboard practices |

When you read a reported score, check four things:

1. **The setup.** Number of examples in the prompt (shots), prompt format, whether chain-of-thought or
   a reasoning mode was used, pass@1 or pass@k, tool access, and for agent benchmarks the scaffold.
   The same model can differ by several points between evaluation harnesses because of these choices
   alone.
2. **The uncertainty.** With $n$ questions, a 95% confidence interval on accuracy is roughly
   $\pm 1/\sqrt{n}$ at worst: about ±7 points for GPQA Diamond's 198 questions. Differences of a point or
   two on small benchmarks are noise (§1.3, Lab 1.4).
3. **Contamination and saturation.** Has the test set leaked into training data? Is the benchmark
   already near its ceiling, where differences reflect labelling errors more than ability?
4. **Relevance.** Does it resemble your task? A model that leads on competition math may not lead on
   summarizing your support tickets.

### How multiple-choice evaluation works, and how it fails

The listing below evaluates both SmolLM2 models on MMLU's high-school geography subject, the way
evaluation harnesses typically do. It builds a 5-shot prompt from the subject's development examples,
appends the test question ending in "Answer:", and compares the log-probabilities of the four
answer letters (§3.5). Because small models have strong preferences for particular letters, it also
records which letters they predict and tests two label-free corrections:

- **Contextual calibration** (Zhao et al., 2021) measures the model's letter preferences on a
  content-free question ("N/A") and subtracts them.
- **Permutation averaging** asks every question four times with the options cyclically rotated and
  averages each option's score across positions, so a preference for a letter or position cancels out.

```python
import time
from collections import Counter

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_stats import wilson_interval          # Lab 1.4; keep eval_stats.py next to this script

torch.set_grad_enabled(False)
SUBJECT = "high_school_geography"
LETTERS = ["A", "B", "C", "D"]
dev = load_dataset("cais/mmlu", SUBJECT, split="dev")       # 5 solved examples used as few-shot prompts
test = load_dataset("cais/mmlu", SUBJECT, split="test")     # 198 questions


def format_question(question, choices, answer=None) -> str:
    lines = [question.strip()] + [f"{l}. {c}" for l, c in zip(LETTERS, choices)]
    lines.append("Answer:" + (f" {LETTERS[answer]}\n" if answer is not None else ""))
    return "\n".join(lines)


header = f"The following are multiple choice questions about {SUBJECT.replace('_', ' ')}.\n\n"
shots = "\n".join(format_question(r["question"], r["choices"], r["answer"]) for r in dev)
gold = [r["answer"] for r in test]
print("gold letter distribution:", {LETTERS[k]: v for k, v in sorted(Counter(gold).items())})

for repo in ("HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"):
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    letter_ids = [tok(" " + l, add_special_tokens=False)["input_ids"][-1] for l in LETTERS]

    def letter_logprobs(question, choices) -> torch.Tensor:
        prompt = header + shots + "\n" + format_question(question, choices)
        logits = model(**tok(prompt, return_tensors="pt")).logits[0, -1]
        return logits[letter_ids].log_softmax(-1)                    # renormalized over A-D

    t0 = time.time()
    cf = letter_logprobs("N/A", ["N/A"] * 4)                         # content-free input (Zhao et al., 2021)
    raw, perm_avg = [], []
    for row in test:
        shifted = []
        for s in range(4):                                           # cyclic shifts of the options
            order = [(j + s) % 4 for j in range(4)]                  # position j shows original option order[j]
            lp = letter_logprobs(row["question"], [row["choices"][o] for o in order])
            back = torch.empty(4)
            back[order] = lp                                         # score of each ORIGINAL option
            shifted.append(back)
            if s == 0:
                raw.append(lp)
        perm_avg.append(torch.stack(shifted).mean(0))
    raw, perm_avg = torch.stack(raw), torch.stack(perm_avg)
    n = len(gold)
    g = torch.tensor(gold)
    preds = {"raw (letter with highest probability)": raw.argmax(-1),
             "contextual calibration (subtract content-free prior)": (raw - cf).argmax(-1),
             "average over 4 cyclic option orders": perm_avg.argmax(-1)}
    name = repo.split("/")[-1]
    print(f"\n{name}   [{time.time() - t0:.0f}s]")
    print("  content-free prior P(A..D):", [round(p, 3) for p in cf.exp().tolist()])
    print("  predicted letters (raw):   ", {LETTERS[k]: v for k, v in sorted(Counter(raw.argmax(-1).tolist()).items())})
    for label, p in preds.items():
        k = int((p == g).sum())
        lo, hi = wilson_interval(k, n)
        print(f"  {label:54} {k:3d}/{n} = {k / n:.3f}  (95% CI {lo:.3f}-{hi:.3f})")
```

Output from our run (the scores are deterministic; the timings depend on your hardware):

```text
gold letter distribution: {'A': 35, 'B': 43, 'C': 50, 'D': 70}

SmolLM2-135M-Instruct   [601s]
  content-free prior P(A..D): [0.27, 0.178, 0.352, 0.2]
  predicted letters (raw):    {'C': 198}
  raw (letter with highest probability)                   50/198 = 0.253  (95% CI 0.197-0.317)
  contextual calibration (subtract content-free prior)    41/198 = 0.207  (95% CI 0.156-0.269)
  average over 4 cyclic option orders                     60/198 = 0.303  (95% CI 0.243-0.370)

SmolLM2-360M-Instruct   [1651s]
  content-free prior P(A..D): [0.22, 0.225, 0.264, 0.292]
  predicted letters (raw):    {'A': 10, 'B': 89, 'C': 37, 'D': 62}
  raw (letter with highest probability)                   28/198 = 0.141  (95% CI 0.100-0.197)
  contextual calibration (subtract content-free prior)    36/198 = 0.182  (95% CI 0.134-0.241)
  average over 4 cyclic option orders                     61/198 = 0.308  (95% CI 0.248-0.376)
```

Start with the simplest possible baseline. The answer key is skewed:
D is correct for 70 of the 198 questions, so a "model" that always answers D scores 70/198 = 0.354,
better than every row above. Always compute this majority-class baseline for your own evaluation sets.

- **The 135M model's 25.3% is not knowledge.** It answered C for all 198 questions, so its raw score is
  just the share of C in the answer key (50/198). A score at chance level says nothing until you look at
  the distribution of predictions.
- **The 360M model scores *below* chance in the raw format.** It gets 14.1%, and even the upper end of the
  confidence interval is below 25%. Its letter preferences are skewed (it picks B 89 times, though B is
  correct only 43 times), but skew alone does not explain the score. A content-blind guesser with the
  same letter frequencies would expect $(10 \cdot 35 + 89 \cdot 43 + 37 \cdot 50 + 62 \cdot 70)/198^2
  \approx 26\%$. The raw score is distorted by an interaction between the model's position preferences
  and where the correct answers happen to sit, and it does not measure geography.
- **Contextual calibration is a blunt tool.** It helps the 360M model (14.1% to 18.2%) and hurts the 135M
  model (25.3% to 20.7%). One content-free prior is a crude estimate of a bias that varies from question
  to question.
- **Permutation averaging removes position effects by construction.** It gives 30.3% and 30.8%, scores
  that are indistinguishable from each other and only marginally above chance. A model with 2.7 times the
  parameters shows no measurable advantage on this subject in this format. Detecting a difference of a
  few points with 198 questions would need a paired test (Lab 3.6), and the confidence intervals here
  are about ±6 points wide.

Three lessons carry over to every evaluation you run:

1. Report the prediction distribution and a trivial baseline alongside accuracy.
2. For small models, letter-based multiple choice measures format-following as much as knowledge. This
   is why evaluation standards such as OLMES (Gu et al., 2024) score weaker models with a **cloze**
   formulation, which compares the log-probability of each answer's *text*, and reserve letter formats
   for models that have learned them.
3. Robust evaluation costs compute. Four option orders quadrupled the cost: 1,651 seconds for the 360M
   model on our CPU. Budget for it, because the alternative is a number you cannot interpret.

### Contamination

A benchmark is **contaminated** when its test items, or close paraphrases, appeared in a model's training
data. The score then measures memory rather than ability. Since pretraining corpora are scraped from the
web, where benchmarks are published, contamination is the default unless someone works to prevent it.
Ways to detect and manage it:

- **N-gram overlap.** Model developers with access to their training data search it for benchmark items.
  The GPT-3 paper (Brown et al., 2020) reported 13-gram overlap analyses. This is the decontamination step
  of §3.1, done from the other direction.
- **Canary strings.** Some benchmarks, such as BIG-bench, embed a unique identifier in their files so that
  training pipelines can filter them out and anyone can test whether a model has seen them.
- **Membership inference.** Without training data, you can test whether a model assigns suspiciously high
  probability to exact test items. Min-K% Prob (Shi et al., 2024) scores the least likely tokens of a
  passage for this purpose.
- **Fresh equivalents.** Write new items of the same difficulty and compare scores, as GSM1k (Zhang et al.,
  2024) did for GSM8K. A large drop on the fresh items suggests memorization.
- **Time-based benchmarks.** LiveCodeBench, and each new year's AIME, use problems published after the
  model's training cutoff.

For your own evaluation sets the rule is simple: never publish them, and never put them in prompts,
fine-tuning data or few-shot examples. Chapter 12 automates contamination checks for golden datasets.

### From benchmarks to your own evidence

```mermaid
flowchart LR
    L1["Public benchmarks<br/>shortlist candidate<br/>models"] --> L2["Domain benchmarks<br/>your field, your<br/>languages"]
    L2 --> L3["Your golden dataset<br/>real tasks, expected<br/>outputs, rubric"]
    L3 --> L4["Online evaluation<br/>A/B tests, user<br/>feedback, monitoring"]
```

*Figure 3.13 — From public benchmarks to production evidence. Each step is closer to your users,
and only the last two can justify a production decision.*

Public benchmarks, the first step in Figure 3.13, help you choose which three or four models to test.
The decision should rest on the last two. A **golden dataset** is 100 to a few hundred real or realistic
inputs with expected outputs or grading rubrics, drawn from your actual use case and scored with the
statistics from Lab 1.4. **Online evaluation** then measures what users actually experience (Chapter 12).
Open tools make it easy to run standard benchmarks locally before you build your own: EleutherAI's
lm-evaluation-harness, Stanford's HELM, Hugging Face's lighteval and the UK AI Security Institute's
Inspect.

> [!IMPORTANT]
> **Interview focus:** "How would you choose a model for a new product?" and "Can you trust benchmark
> numbers?" Explain the evaluation setup and its sensitivity, confidence intervals, contamination and
> saturation, and why a task-specific golden dataset decides. The letter-bias experiment in this section
> makes a strong concrete example.

---

## 3.13 Open-Weight vs Proprietary Models

### What "open" means

**Proprietary** models (OpenAI's GPT models, Anthropic's Claude, Google's Gemini) are available only
through an API or a cloud provider's hosted service: you never see the weights. **Open-weight** models
(Llama, Qwen, Mistral, Gemma, DeepSeek, gpt-oss, SmolLM2 and many others) publish their weights for
download under a license. "Open weights" is not the same as **open source**. The Open Source
Initiative's Open Source AI Definition (version 1.0, October 2024) also requires the training code and
enough information about the training data for a skilled person to build a substantially equivalent
system. Most open-weight models do not meet it. A few projects, such as AI2's OLMo family, release
data, code and weights together.

**Licenses differ more than people expect.** Some models use standard permissive licenses: Qwen3 and
gpt-oss are released under Apache 2.0, DeepSeek-R1 under MIT. Others use custom licenses. Meta's Llama
licenses require companies whose products exceed 700 million monthly active users to request a separate
license, and they include an acceptable-use policy and attribution requirements. Gemma models come with
Google's own terms of use and a prohibited-use policy. Before shipping, read the license on the model
card. Check commercial use, attribution, use restrictions, and whether you may use outputs to train
other models.

### The trade-offs

| Factor | Proprietary API | Self-hosted open weights |
|--------|-----------------|--------------------------|
| Quality ceiling | Highest available on the hardest tasks, varying by vendor and task | Strong and improving quickly; often sufficient for focused tasks, especially after fine-tuning |
| Data control | Data leaves your infrastructure; governed by contract, retention settings and region | Data never leaves your environment; suits strict residency or air-gapped requirements |
| Cost structure | Per token; zero fixed cost; scales to zero | Mostly fixed (GPUs, engineers); cheap per token only at high utilization |
| Latency | Network round trip plus provider queueing; little control | Full control over hardware, batching and placement; can run at the edge |
| Customization | Prompting, provider fine-tuning where offered | Full fine-tuning, LoRA, quantization, custom decoding, logit access |
| Operations | Provider runs everything | You run GPUs, serving engines, scaling, upgrades and on-call |
| Change risk | Model versions are deprecated on the provider's schedule; behaviour can change | You choose when to upgrade; you also own security patches and evaluations |
| Features | Tool use, structured outputs, long context, prompt caching, multimodal, all managed | Available through engines (vLLM, SGLang, llama.cpp), with more integration work |

There are middle options. Cloud platforms such as Amazon Bedrock, Azure AI Foundry and Google Vertex AI
serve both proprietary and open-weight models per token inside your cloud account, and specialised
providers host open-weight models on shared or dedicated hardware. You get open-weight models without
operating GPUs, or proprietary models with your cloud's data-residency guarantees.

### The cost crossover

Self-hosting converts a variable cost into a fixed one, so the answer depends on volume and
utilization. The calculation below uses **hypothetical placeholder prices and throughput**. Replace
them with real quotes and with throughput you have measured on your own model, prompts and serving
engine (Lab 3.5):

```python
GPU_HOURLY = 2.50          # hypothetical rental price of one GPU, in dollars per hour
REPLICAS = 2               # at least two for availability, even when one would carry the load
PEAK_TOKENS_PER_S = 1500   # hypothetical aggregate output throughput of one replica at full batch
API_PRICE_PER_MTOK = 2.00  # hypothetical blended API price, in dollars per million tokens
HOURS_PER_MONTH = 730

monthly_fixed = GPU_HOURLY * REPLICAS * HOURS_PER_MONTH
capacity = PEAK_TOKENS_PER_S * REPLICAS * 3600 * HOURS_PER_MONTH            # tokens per month at 100% load
print(f"self-hosted fixed cost: ${monthly_fixed:,.0f}/month for up to {capacity / 1e9:.1f}B tokens/month")
for share in (1.0, 0.5, 0.2, 0.05):
    tokens = capacity * share
    print(f"  at {share:4.0%} utilization: {tokens / 1e9:5.2f}B tokens -> self-hosted "
          f"${monthly_fixed / tokens * 1e6:5.2f}/Mtok vs API ${API_PRICE_PER_MTOK:.2f}/Mtok")
print(f"break-even volume: {monthly_fixed / API_PRICE_PER_MTOK:,.0f} million tokens/month "
      f"({monthly_fixed / API_PRICE_PER_MTOK * 1e6 / capacity:.0%} utilization)")
```

Expected output:

```text
self-hosted fixed cost: $3,650/month for up to 7.9B tokens/month
  at 100% utilization:  7.88B tokens -> self-hosted $ 0.46/Mtok vs API $2.00/Mtok
  at  50% utilization:  3.94B tokens -> self-hosted $ 0.93/Mtok vs API $2.00/Mtok
  at  20% utilization:  1.58B tokens -> self-hosted $ 2.31/Mtok vs API $2.00/Mtok
  at   5% utilization:  0.39B tokens -> self-hosted $ 9.26/Mtok vs API $2.00/Mtok
break-even volume: 1,825 million tokens/month (23% utilization)
```

With these assumptions, self-hosting is four times cheaper per token at full load, but it costs more
below about 23% average utilization. Real traffic is bursty (busy days, quiet nights), so average
utilization is often far below peak. The table also leaves out costs that frequently decide the
question: engineering and on-call time, evaluation whenever you upgrade models, and spare capacity for
peaks. In the other direction, prompt caching and batch discounts can lower API bills considerably
(§11.17). Run this calculation with real numbers, but treat it as one input among several.

### Choosing

```mermaid
flowchart TB
    A("Must data stay on<br/>your infrastructure?") -- "yes" --> S["Self-host open weights,<br/>or a provider's private<br/>deployment in your cloud"]
    A -- "no" --> B("Does the task need<br/>frontier-level quality?")
    B -- "yes" --> P["Proprietary API<br/>(frontier model)"]
    B -- "no" --> C("Steady high volume<br/>and an ops team?")
    C -- "yes" --> D["Self-host or dedicated<br/>open-weight deployment"]
    C -- "no" --> M["Per-token endpoint:<br/>a small proprietary model or<br/>a hosted open-weight model"]
```

*Figure 3.14 — A first-pass decision between proprietary and open-weight models. Real systems often
end up with several models, routed by task.*

Figure 3.14 is a starting point, not a verdict. Two patterns are common in mature systems. The first is
**routing**: send easy, high-volume requests (classification, extraction, short answers) to a small,
cheap model and hard ones to a frontier model. The second is **staged adoption**: prototype on a
proprietary API to learn what quality is achievable, build an evaluation set, then test whether a
smaller open-weight model, possibly fine-tuned, matches it at lower cost. Both depend on a provider-agnostic
abstraction layer (§7.4) and an evaluation set you trust (Chapter 12). Project P7 builds a gateway that
routes between providers.

> [!IMPORTANT]
> **Interview focus:** "Would you use an API or self-host an open model for this product?" Structure the
> answer around data constraints, quality requirements, volume and utilization, latency, customization
> and team capacity, and show the cost crossover as a formula. Also state the difference between open
> weights and open source, and say that licenses must be checked.

---

## 3.14 Hands-On Labs

All labs run on a laptop CPU with the SmolLM2 models, which download automatically (about 270 MB and
720 MB). Use the course environment from Chapter 1 with `torch`, `transformers`, `datasets`, `fastapi`,
`uvicorn` and `openai` installed.

### Lab 3.1 — Inspect and reproduce a real LLM (60–90 minutes)

**Goal:** prove to yourself that a production LLM is a small amount of code plus trained weights.

1. Run the inspection listing of §3.2. Recompute the four parameter groups by hand from `config.json`
   (for example, attention per layer is $576 \times 576 \times 2 + 576 \times 192 \times 2$) and check
   that they match.
2. Run `llama_from_scratch.py` (§3.2) and confirm `max |ours - HF| = 0.00e+00`.
3. **Break it on purpose.** Replace `rotate_half` with the interleaved pairing of §2.10 (dimension $2i$
   with $2i+1$). Record the maximum logit difference and the predicted next token. This is the bug you
   would hit when porting weights between frameworks that use different RoPE layouts.
4. Point the script at `HuggingFaceTB/SmolLM2-360M-Instruct`. It should match without code changes,
   because everything is read from the config.
5. **Stretch:** try `Qwen/Qwen2.5-0.5B-Instruct`. Loading reports unexpected keys such as
   `q_proj.bias`: Qwen2.5 keeps biases on its query, key and value projections. Add a `bias` option to
   `Attention` and match the reference again.

**Deliverable:** a short note with your parameter arithmetic, the logit difference from step 3, and the
change needed for step 5.

### Lab 3.2 — A decoding playground (60 minutes)

**Goal:** see how decoding settings change output diversity and quality.

1. Write `generate_custom(model, tok, prompt, max_new_tokens, **settings)`. It runs the prompt once,
   then loops: take the last logits, apply `filter_logits` (§3.6), sample with `torch.multinomial`, and
   feed the new token back with the previous step's cache (`model(new_ids, cache=out.cache)`) so each step
   processes one token. Older Transformers releases call the argument and the attribute `past_key_values`.
2. For the prompt "Write one sentence about a lighthouse.", generate 10 samples for each setting: greedy;
   T = 0.7 with top-p 0.9; T = 1.0 untruncated; T = 1.5 with top-p 0.9; T = 1.5 with min-p 0.1.
3. For each setting, compute **distinct-2**, the fraction of unique word bigrams across the 10 samples,
   and count samples you judge incoherent.
4. Plot diversity against your incoherence count. Where on the curve would you put a customer-support
   assistant, and where a brainstorming tool?

You should observe the pattern from §3.6: diversity rises with temperature, untruncated high temperature
collapses into word salad, and min-p keeps high-temperature output coherent.

### Lab 3.3 — Add a KV cache to the mini-GPT (60–90 minutes)

**Goal:** fix the cache-less `generate()` of Lab 2.2 and measure the speed-up. The code below adds a cache
without changing the model's classes or weights: `forward_with_cache` reuses the trained modules and runs
only the new tokens.

```python
"""kv_minigpt.py — add a KV cache to the Chapter 2 mini-GPT without changing its weights or classes."""
import time

import torch
import torch.nn.functional as F

from mini_gpt import GPT, GPTConfig            # the Lab 2.2 script, in the same directory


@torch.no_grad()
def forward_with_cache(model: GPT, idx_new: torch.Tensor, cache: list, start_pos: int) -> torch.Tensor:
    """Run only the NEW tokens through the model, reading and extending each layer's (K, V) cache."""
    B, T = idx_new.shape
    pos = torch.arange(start_pos, start_pos + T, device=idx_new.device)
    x = model.tok_emb(idx_new) + model.pos_emb(pos)
    for layer, block in enumerate(model.blocks):
        attn, h = block.attn, block.ln1(x)
        C = h.shape[-1]
        q, k, v = attn.qkv(h).split(C, dim=2)
        q, k, v = (t.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2) for t in (q, k, v))
        if cache[layer] is not None:                       # prepend everything computed in earlier steps
            k = torch.cat([cache[layer][0], k], dim=2)
            v = torch.cat([cache[layer][1], v], dim=2)
        cache[layer] = (k, v)
        total = k.shape[2]
        # New query i sits at absolute position total - T + i and may see keys 0 .. total - T + i.
        # (is_causal=True would align the mask to the top-left and hide the cached keys from the queries.)
        mask = torch.ones(T, total, dtype=torch.bool, device=x.device).tril(diagonal=total - T)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + attn.proj(y.transpose(1, 2).reshape(B, T, C))
        x = x + block.mlp(block.ln2(x))
    return model.lm_head(model.ln_f(x))                    # (B, T, vocab)


@torch.no_grad()
def generate_cached(model: GPT, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                    top_k: int | None = None) -> torch.Tensor:
    model.eval()
    cache: list = [None] * len(model.blocks)
    logits = forward_with_cache(model, idx, cache, 0)[:, -1]          # prefill: the whole prompt at once
    for _ in range(max_new_tokens):
        logits = logits / temperature
        if top_k is not None:
            kth = torch.topk(logits, top_k).values[:, [-1]]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        if idx.shape[1] <= model.cfg.block_size:
            logits = forward_with_cache(model, next_id, cache, idx.shape[1] - 1)[:, -1]   # decode: 1 token
        else:
            # Learned absolute positions: sliding the window shifts every token's position, so the
            # cached keys and values are stale. Rebuild the cache from the cropped window.
            cache = [None] * len(model.blocks)
            logits = forward_with_cache(model, idx[:, -model.cfg.block_size:], cache, 0)[:, -1]
    return idx


if __name__ == "__main__":
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=65, block_size=256)).eval()     # random weights are enough to test exactness
    prompt = torch.randint(0, 65, (1, 8))

    full = model(prompt)[0][:, -1]                                     # logits from the original forward
    cached = forward_with_cache(model, prompt, [None] * len(model.blocks), 0)[:, -1]
    print(f"prefill logits, max |cached - original| = {(full - cached).abs().max():.1e}")

    for n_new in (200, 300):                                           # 300 crosses the 256-token window
        times, outs = {}, {}
        for name, fn in [("original generate()", model.generate), ("generate_cached()", lambda *a, **k: generate_cached(model, *a, **k))]:
            torch.manual_seed(1)
            t0 = time.perf_counter()
            outs[name] = fn(prompt, n_new, top_k=1)                    # top_k=1 makes decoding greedy
            times[name] = time.perf_counter() - t0
        same = torch.equal(*outs.values())
        print(f"{n_new} new tokens: original {times['original generate()']:.2f}s, cached "
              f"{times['generate_cached()']:.2f}s ({times['original generate()'] / times['generate_cached()']:.1f}x), "
              f"identical tokens: {same}")
```

Output from our run (timings depend on your hardware):

```text
prefill logits, max |cached - original| = 0.0e+00
200 new tokens: original 0.80s, cached 0.46s (1.8x), identical tokens: True
300 new tokens: original 1.30s, cached 0.93s (1.4x), identical tokens: True
```

The cached forward pass computes the same function as the original: the prefill logits match exactly,
and greedy decoding produces identical tokens for both lengths. The speed-up of 1.8× for 200 tokens is
modest because the test model is tiny. At this size, every forward pass is dominated by fixed costs
(Python, operator launches, small matrix products), not by the attention and projection work that the
cache removes. For a real model, where each step's compute and memory traffic are large, the saving is
far bigger, which is why every inference engine keeps a KV cache (§3.9). The speed-up shrinks to 1.4× for
300 tokens; task 3 asks you to explain why.

**Your tasks.**

1. Save the trained weights at the end of Lab 2.2's `main()` with `torch.save(model.state_dict(), "mini_gpt.pt")`,
   load them here, and generate Shakespeare with `generate_cached`, using `top_k=1` for an exact
   comparison and then sampling.
2. Plot the time per generated token against position for both functions, up to the 64-token window of the
   trained model. Explain the shape of each curve.
3. Explain why the speed-up for 300 new tokens is smaller than for 200.
4. **Stretch:** if you completed Exercise 2.4 (RoPE in the mini-GPT), implement a *rolling* cache that drops
   the oldest entry instead of rebuilding. Why does RoPE make this valid when learned absolute positions
   do not?

### Lab 3.4 — Quantize a model and measure the damage (45 minutes, plus about 5 minutes of runtime)

**Goal:** connect bits per weight to model quality.

1. Run `quant.py` from §3.10 and reproduce the table.
2. Quantize only the MLP projections to INT4 (groups of 32) and keep attention in full precision, then
   the reverse. Which part of the network is more sensitive?
3. Find the layer whose quantization hurts most: quantize one layer at a time to INT4 per-row and record
   the perplexity. Is it the first layer, the last, or the one with the largest weight outliers?
4. Using §3.3's arithmetic, compute the weight memory of a 7B model under each configuration you tested,
   including scales.
5. **Optional, GPU:** on a free Colab T4, load a 1–3B model with `BitsAndBytesConfig(load_in_4bit=True,
   bnb_4bit_quant_type="nf4")` and compare its perplexity with your RTN results.

### Lab 3.5 — Serve a model and measure TTFT and TPOT (60–90 minutes)

**Goal:** build the smallest possible OpenAI-compatible server, measure it the way you would measure
vLLM or a hosted API, and see what a real engine adds.

The server wraps Hugging Face `generate()` in the OpenAI Chat Completions protocol, including streaming
with server-sent events (SSE) and a final usage chunk. It deliberately runs one generation at a time,
like a naive production deployment:

```python
"""serve_local.py — a minimal OpenAI-compatible chat endpoint with streaming, around a local HF model.

Run:  uvicorn serve_local:app --port 8001
It handles one generation at a time on purpose: compare it with a real engine (vLLM, llama.cpp).
"""
import json
import os
import threading
import time
import uuid

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("LOCAL_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
generation_lock = threading.Lock()           # no batching: concurrent requests wait their turn
app = FastAPI()


class Message(BaseModel):
    role: str
    content: str


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int = 256
    temperature: float = 0.0
    stream: bool = False
    stream_options: StreamOptions | None = None


def sse(payload: dict | str) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    inputs = tok.apply_chat_template([m.model_dump() for m in req.messages],
                                     add_generation_prompt=True, return_tensors="pt")
    n_prompt = inputs["input_ids"].shape[1]
    sampling = {"do_sample": True, "temperature": req.temperature} if req.temperature > 0 else {"do_sample": False}
    rid, created, result = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time()), {}

    def run(streamer=None) -> None:
        with generation_lock:
            out = model.generate(**inputs, max_new_tokens=req.max_tokens, streamer=streamer,
                                 pad_token_id=tok.eos_token_id, **sampling)
        new = out[0, n_prompt:]
        result.update(text=tok.decode(new, skip_special_tokens=True), completion_tokens=len(new),
                      finish="length" if len(new) >= req.max_tokens else "stop")

    usage = lambda: {"prompt_tokens": n_prompt, "completion_tokens": result["completion_tokens"],
                     "total_tokens": n_prompt + result["completion_tokens"]}
    if not req.stream:
        run()
        return {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "finish_reason": result["finish"],
                             "message": {"role": "assistant", "content": result["text"]}}],
                "usage": usage()}

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    worker = threading.Thread(target=run, args=(streamer,), daemon=True)
    worker.start()

    def events():                             # a sync generator: Starlette iterates it in a thread pool
        base = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID}
        for piece in streamer:                # yields text as generation proceeds
            if piece:
                yield sse({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
        worker.join()
        yield sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": result["finish"]}]})
        if req.stream_options and req.stream_options.include_usage:
            yield sse({**base, "choices": [], "usage": usage()})
        yield sse("[DONE]")

    return StreamingResponse(events(), media_type="text/event-stream")
```

Key points in the server:

- **The endpoint is a plain `def`, not `async def`.** FastAPI runs it in a thread pool, so the blocking
  tokenizer and `generate()` calls do not freeze the event loop.
- **`TextIteratorStreamer`** receives tokens from `generate()` running in a worker thread and yields decoded
  text. It holds back incomplete words, so one chunk can contain several tokens.
- **The final usage chunk** is how OpenAI-compatible servers report exact token counts when streaming, if the
  client asks for it with `stream_options={"include_usage": True}`.
- **`generation_lock`** serializes generation. This is the missing piece a real engine provides: continuous
  batching across requests.

The benchmark client works against *any* OpenAI-compatible endpoint, whether this server, vLLM, Ollama,
llama.cpp or a hosted API. It measures TTFT and TPOT per request and aggregate throughput:

```python
"""bench.py — measure TTFT, TPOT and throughput of any OpenAI-compatible chat endpoint."""
import asyncio
import os
import statistics
import time

from openai import AsyncOpenAI

client = AsyncOpenAI(base_url=os.environ.get("BASE_URL", "http://127.0.0.1:8001/v1"),
                     api_key=os.environ.get("API_KEY", "not-needed-locally"))
MODEL = os.environ.get("BENCH_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")


async def one_request(prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    first = last = None
    usage = None
    stream = await client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens,
        temperature=0, stream=True, stream_options={"include_usage": True})
    async for event in stream:
        now = time.perf_counter()
        if event.choices and event.choices[0].delta.content:
            first = first or now                      # time to first token
            last = now
        if event.usage:
            usage = event.usage                       # final chunk: exact token counts
    n = usage.completion_tokens
    return {"ttft": first - t0, "tpot": (last - first) / max(n - 1, 1), "tokens": n, "latency": last - t0}


async def run(concurrency: int, max_tokens: int = 64) -> None:
    prompts = [f"Give me tip number {i + 1} for writing maintainable Python." for i in range(concurrency)]
    t0 = time.perf_counter()
    results = await asyncio.gather(*(one_request(p, max_tokens) for p in prompts))
    wall = time.perf_counter() - t0
    ttfts = [r["ttft"] for r in results]
    print(f"concurrency {concurrency}: TTFT median {statistics.median(ttfts) * 1e3:6.0f} ms "
          f"(max {max(ttfts) * 1e3:6.0f} ms) | TPOT median "
          f"{statistics.median(r['tpot'] for r in results) * 1e3:5.1f} ms | "
          f"throughput {sum(r['tokens'] for r in results) / wall:5.1f} tokens/s")


async def main() -> None:
    await one_request("Warm up.", 8)
    for c in (1, 4):
        await run(c)


asyncio.run(main())
```

Start the server in one terminal and run the benchmark in another:

```bash
uvicorn serve_local:app --port 8001
python bench.py
```

Output from our run on a laptop CPU (yours will differ):

```text
concurrency 1: TTFT median    154 ms (max    154 ms) | TPOT median  64.9 ms | throughput  15.1 tokens/s
concurrency 4: TTFT median   6532 ms (max  12739 ms) | TPOT median  63.7 ms | throughput  15.3 tokens/s
```

With one request, TTFT is 154 ms (prefill plus the first token) and TPOT is 65 ms, in line with the
batch-1 decode step measured in §3.11. With four concurrent requests, the server's throughput stays flat at
about 15 tokens per second, because the lock serializes generation and each request waits for the ones
ahead of it. The median TTFT jumps to 6.5 seconds and the maximum to 12.7 seconds: the last request waited
for three complete generations of 64 tokens at about 65 ms each, roughly 4.2 seconds apiece. Once a
request starts, its TPOT is unchanged.

A continuous-batching engine would admit all four requests into the running batch instead. The batching
experiment in §3.11 showed that a step for four sequences costs about 1.3 times a step for one, so
throughput would rise about threefold and every TTFT would stay close to the single-request value. That
difference, more than any other, separates a demo server from a serving engine.

**Your tasks.**

1. Reproduce the measurement, then raise concurrency to 8. Predict the median TTFT before you run it.
2. Send a request with a 1,500-token prompt and measure TTFT. Which phase did you just make slower, and why
   does TPOT barely change?
3. If you can install Ollama or llama.cpp's `llama-server`, serve a small model and point `bench.py` at it
   with `BASE_URL` (for Ollama, `http://localhost:11434/v1` and a model name such as `smollm2:135m`). Compare
   how TTFT and throughput change from concurrency 1 to 4.
4. Add a `/health` endpoint and a per-request timeout to the server. Then write down what else you would
   need before exposing it to real users: authentication, rate limits, input limits, logging and metrics.
   Chapter 11 builds these.

### Lab 3.6 — Evaluate with confidence intervals and bias checks (45 minutes, plus about 30 minutes of runtime)

**Goal:** build an evaluation you can trust.

1. Run the listing of §3.12 on a different MMLU subject that interests you (the subject list is on the
   `cais/mmlu` dataset page).
2. Compare 0-shot with 5-shot prompting. How much do the few-shot examples change the predicted-letter
   distribution?
3. Compare the two models *on the same questions* with McNemar's test (`mcnemar` from `eval_stats.py`,
   Lab 1.4), using the permutation-averaged predictions. Is the difference significant?
4. Implement the cloze formulation: score each option by the log-probability of its *text* after the
   question, normalized by the number of tokens, instead of scoring letters. Compare it with the letter
   format for both models, and include the always-majority-letter baseline in your table.
5. Write a one-paragraph evaluation report in the style of a model card: setup, accuracy with
   confidence interval, known biases, and what you would need before trusting the result.

---

## 3.15 Knowledge Checkpoint

Answer each question before expanding the solution.

<details>
<summary><strong>1.</strong> Estimate the training compute for a 70B model trained on 15 trillion tokens. Why did Meta report more GPU-hours than the estimate implies?</summary>

$C \approx 6ND = 6 \times 70 \times 10^9 \times 15 \times 10^{12} = 6.3 \times 10^{24}$ FLOPs, about 4.4 million
H100-hours at 40% utilization. Meta's model card reports about 6.4 million. The formula counts only the
useful arithmetic of forward and backward passes. Real runs also lose time to lower utilization,
hardware failures, restarts from checkpoints and evaluation, so treat $6ND$ as a lower bound (§3.1).
</details>

<details>
<summary><strong>2.</strong> Chinchilla suggests about 20 training tokens per parameter. Why are 8B models trained on 15T tokens, nearly 1,900 per parameter?</summary>

Chinchilla minimizes *training* compute for a target loss. Production models are trained once but
served billions of times, and serving cost scales with model size. Training a smaller model far longer
costs more up front than the compute-optimal recipe but gives a model that is cheaper and faster to
serve for its whole life (§3.1).
</details>

<details>
<summary><strong>3.</strong> A checkpoint has <code>q_proj</code> of shape (576, 576) and <code>k_proj</code> of shape (192, 576), with head dimension 64. What does that tell you?</summary>

There are $576 / 64 = 9$ query heads and $192 / 64 = 3$ key/value heads, so the model uses grouped-query
attention with 3 query heads per KV head. Its KV cache is 3 times smaller than with full multi-head
attention (§3.2).
</details>

<details>
<summary><strong>4.</strong> A model has 32 layers, 8 KV heads and head dimension 128, with a BF16 cache. How much KV-cache memory do 16 concurrent users with 32k-token contexts need?</summary>

Per token: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes, which is 128 KiB. Total:
$128\text{ KiB} \times 32{,}768 \times 16 = 2^{36}$ bytes $= 64$ GiB, which is four times the 16 GB of
BF16 weights for an 8B model (§3.3).
</details>

<details>
<summary><strong>5.</strong> Why does using the wrong chat template degrade an open-weight model, even though the text content is identical?</summary>

The model was fine-tuned on conversations serialized with specific special tokens and role markers.
A different serialization produces token sequences it never saw during post-training, so it may
ignore the system prompt, continue the user's turn or fail to stop. Always use the template shipped in
`tokenizer_config.json` via `apply_chat_template` (§3.4).
</details>

<details>
<summary><strong>6.</strong> In the "capital of France" example, ' Paris' has probability 0.47. Does the model have a 47% chance of answering correctly?</summary>

No. The distribution is over next *tokens*, and other tokens such as ' the' ("…is the city of Paris")
and ' located' also usually lead to the correct answer. Token probability is a weak measure of answer
confidence unless you constrain the output, for example with label scoring over a fixed set of
answers (§3.5).
</details>

<details>
<summary><strong>7.</strong> At temperature 1.5, top-p = 0.9 kept 4,718 candidate tokens but min-p = 0.1 kept only 25. Why?</summary>

High temperature flattens the distribution and moves probability into the long tail. Top-p keeps
adding tokens until their *cumulative* probability reaches 0.9, which now requires thousands of tail
tokens. Min-p keeps only tokens whose probability is at least 10% of the *most likely* token's, a
threshold that ignores how much mass sits in the tail (§3.6).
</details>

<details>
<summary><strong>8.</strong> What is the DPO loss when the policy equals the reference model, and why does DPO need a reference model at all?</summary>

The margin is zero, so the loss is $-\log \sigma(0) = \ln 2 \approx 0.693$. The reference model anchors
the implicit reward $\beta \log(\pi_\theta / \pi_{\text{ref}})$: DPO rewards *changes* relative to the
reference, which is how it implements the KL constraint of the RLHF objective and keeps the policy
from drifting far from its starting point (§3.7).
</details>

<details>
<summary><strong>9.</strong> Why does a GRPO update learn nothing from a prompt where all eight sampled answers are correct?</summary>

Advantages are rewards relative to the group mean. If every reward is 1, every advantage is 0, so no
answer is reinforced or discouraged. The same holds when all answers are wrong. Training prompts are
therefore filtered to those the model solves sometimes but not always (§3.7).
</details>

<details>
<summary><strong>10.</strong> Self-consistency produced 4/8 agreement on "Sydney" as Australia's capital. What should a production system conclude?</summary>

That the model is uncertain, so the answer should not be shown as fact. Self-consistency measures
the model's certainty, not truth: here the majority is wrong. The system should verify the answer
against a source, abstain or escalate. High agreement would not have proved the answer correct
either (§3.8).
</details>

<details>
<summary><strong>11.</strong> Why is decoding at batch size 1 memory-bound, and why does batching help?</summary>

Each decode step reads every weight, and the KV cache, to produce one token per sequence, about
2 FLOPs per parameter per 2 bytes read. A GPU such as an H100 needs about 295 FLOPs per byte to keep its
compute units busy. Batching $B$ sequences reuses each weight read $B$ times, raising arithmetic
intensity and multiplying throughput at nearly the same step time, until compute becomes the limit
(§3.11).
</details>

<details>
<summary><strong>12.</strong> Why did per-tensor INT4 quantization destroy SmolLM2 while groups of 32 kept it usable?</summary>

One outlier weight, 14.9 standard deviations from zero, set the scale for the whole matrix. The step
between INT4 levels became about twice the typical weight's magnitude, so most weights rounded to zero.
Small groups confine each outlier's effect to its own group, at a cost of 0.5 extra bits per weight for
the scales (§3.10).
</details>

<details>
<summary><strong>13.</strong> How can speculative decoding speed up generation without changing the output?</summary>

A cheap draft model proposes several tokens, and the target model scores all of them in one forward
pass. With greedy decoding, only tokens the target would have chosen anyway are accepted, plus the
target's own token at the first disagreement, so the output is identical. With sampling, a rejection
rule (Leviathan et al., 2023; Chen et al., 2023) preserves the target's exact output distribution. The
speed-up comes from producing several tokens per expensive target pass (§3.11).
</details>

<details>
<summary><strong>14.</strong> A 360M model scores 14% on a four-option benchmark, well below chance. What do you check first?</summary>

The distribution of predicted letters. A score far below chance usually means a systematic bias: the
model favours one letter that is rarely the correct answer. Confirm it, then correct it with
contextual calibration or by averaging over option orders. Report confidence intervals before
concluding anything (§3.12).
</details>

---

## 3.16 Interview Questions

These are representative questions of the kind asked in GenAI engineering interviews, with model
answers. The full question bank is in [Interview Preparation](Interview_Preparation/README.md).

**Q1. Walk me through how an LLM goes from raw data to a deployed assistant.** *(Easy)*
Data collection; extraction and language identification; heuristic and model-based quality filtering;
deduplication (exact and MinHash) and decontamination; data mixture and tokenizer training; pretraining
by next-token prediction at large scale, with compute estimated by $6ND$; mid-training for long context
and targeted domains; post-training (SFT, preference optimization, RL with verifiable rewards); safety
evaluation and red teaming; packaging (weights in safetensors, tokenizer, chat template, quantized
variants); then serving and monitoring.
*Follow-ups:* Why deduplicate? (Wasted compute, memorization, benchmark leakage.) Why train beyond
Chinchilla-optimal? (Inference cost.)

**Q2. How much GPU memory does it take to serve an 8B model to 32 users with 8k-token contexts?** *(Medium)*
Weights: 16 GB in BF16. KV cache: with 32 layers, 8 KV heads and head dimension 128, it is 128 KiB per
token, so $128\text{ KiB} \times 8192 \times 32 = 32$ GiB. Add 1–2 GB of overhead: about 50 GB in total, so one
80 GB GPU, or a 48 GB GPU with an FP8 cache or 4-bit weights. State the formula first; the numbers follow.
*Follow-ups:* What changes without GQA? (4 times the cache.) What if contexts grow to 32k? (4 times again.)

**Q3. How does a Llama-style transformer differ from GPT-2, and why?** *(Medium)*
RMSNorm instead of LayerNorm, cheaper with no mean subtraction or bias. RoPE applied to queries and keys
instead of learned absolute positions, giving relative positions and context extension. GQA, for a smaller
KV cache. SwiGLU instead of GELU, for better quality per FLOP. No biases in linear layers. The block
structure, pre-norm residual attention followed by an MLP, is unchanged.
*Follow-up:* What bug appears when porting RoPE between implementations? (Interleaved versus rotate-half
pairing.)

**Q4. Explain mixture of experts and what it changes in deployment.** *(Medium)*
Each MoE layer has many expert MLPs and a router that sends each token to the top $k$. Compute per token
scales with active parameters; memory scales with total parameters, because all experts must be loaded.
Training needs load balancing to prevent router collapse. Serving often uses expert parallelism across
GPUs, and batching efficiency depends on how evenly tokens spread across experts.
*Follow-up:* Why might an MoE model with 5B active parameters still need a large GPU? (All 100B+ parameters
must be in memory.)

**Q5. What is the KV cache, and how would you reduce its memory footprint?** *(Medium)*
It stores each layer's keys and values for every previous token so that each decode step computes only the
new token. Size per token is $2 \times L \times n_{kv} \times d_{\text{head}} \times$ bytes. Reduce it with GQA,
MQA or MLA (architecture), FP8 cache (precision), PagedAttention (less fragmentation), prefix sharing,
sliding windows or attention sinks (bounded attention), and offloading inactive caches.
*Follow-up:* Why does PagedAttention increase throughput? (Less waste means larger batches.)

**Q6. Explain prefill versus decode and the metrics each one controls.** *(Medium)*
Prefill processes the prompt in parallel; it is compute-bound and sets time to first token. Decode generates
one token per sequence per step; it is memory-bandwidth-bound and sets time per output token. Optimize
prefill with prefix caching, shorter prompts and chunked prefill; optimize decode with batching,
quantization, speculative decoding and faster memory. Disaggregated serving runs the two phases on separate
GPU pools.
*Follow-up:* Why does a long system prompt hurt TTFT but barely affect TPOT? (It adds prefill work; per-step
decode cost grows only slightly with context length.)

**Q7. Compare greedy decoding, temperature, top-k, top-p and min-p. When would you use each?** *(Easy)*
Greedy for tasks with one correct answer, such as extraction, classification and code. Temperature scales
logits to trade determinism for variety. Top-k keeps a fixed number of candidates; top-p keeps the smallest
set reaching a probability mass; min-p keeps tokens above a fraction of the top probability, which stays
robust at high temperature. Moderate settings suit chat; min-p with higher temperature suits creative work.
*Follow-up:* Why do many hosted reasoning models not accept these parameters? (The provider controls
decoding; you use effort settings instead.)

**Q8. Why can two identical requests at temperature 0 return different outputs?** *(Medium)*
Floating-point addition is not associative, and GPU kernels reduce in orders that depend on batch size and
composition. The logits for your request can therefore change slightly with server load, and one flipped
token changes the rest of the output. Batch-invariant kernels fix this at some cost in speed. Engineering
response: test properties rather than exact strings, and record outputs when you need replayability.

**Q9. Explain RLHF, including the reward model and the KL penalty.** *(Medium)*
Collect human rankings of sampled answers; train a reward model with the Bradley–Terry loss
$-\log \sigma(r_w - r_l)$; optimize the policy with PPO to maximize reward minus $\beta$ times the KL divergence
from the SFT model. The KL term prevents reward hacking, the policy exploiting the reward model's flaws, such
as length or sycophancy, and keeps the model fluent.
*Follow-up:* What are the practical problems? (Four models in memory, unstable training, expensive labels.)

**Q10. How does DPO differ from RLHF, and what is GRPO?** *(Hard)*
DPO derives a closed-form relationship between the optimal KL-constrained policy and the reward, and turns
preference learning into a classification loss on (chosen, rejected) pairs using a frozen reference model.
There is no reward model, no sampling during training and no PPO. GRPO is an RL algorithm for verifiable
rewards: sample a group of answers per prompt, score them with a verifier, and use rewards normalized within
the group as advantages, which removes the value network.
*Follow-up:* When would you choose each in your own fine-tuning? (DPO for style and preference data; GRPO
when you can verify answers automatically.)

**Q11. Why do LLMs hallucinate, and how would you reduce hallucinations in a support assistant?** *(Medium)*
Causes: an objective that rewards plausibility; weak memory for long-tail facts; evaluations that reward
guessing; snowballing from early errors; sycophancy; and retrieval failures. Mitigation in layers: retrieval
with citations, tools for facts, explicit permission to abstain, grounding checks of claims against sources,
self-consistency for high-risk answers, fallbacks and escalation, and monitoring on a golden dataset.
*Follow-up:* What does low self-consistency tell you, and what does high self-consistency not tell you?

**Q12. How does quantization affect speed and quality? Compare GPTQ, AWQ and GGUF.** *(Medium)*
Fewer bits per weight reduce memory and speed up memory-bound decode. Quality loss depends on bits,
granularity, outliers, method and model size. INT8 is nearly lossless; naive INT4 is not. GPTQ uses
second-order information from calibration data to compensate rounding errors; AWQ scales salient channels
based on activation statistics before quantizing; GGUF is llama.cpp's file format with block-wise k-quants
for CPU and edge inference.
*Follow-up:* Why doesn't weight-only quantization speed up prefill? (The arithmetic still runs in 16 bits.)

**Q13. What is continuous batching, and why does it improve throughput?** *(Medium)*
Static batching waits for the slowest sequence in the batch, leaving slots idle as shorter sequences finish.
Continuous (iteration-level) batching re-forms the batch at every decode step, admitting queued requests as
soon as a slot frees. GPUs stay full, throughput rises and queueing delay falls. It needs paged KV memory to
admit sequences of unpredictable length.

**Q14. What is speculative decoding, and when does it help?** *(Hard)*
A small draft model proposes $k$ tokens; the target verifies them in one forward pass and accepts the longest
agreeing prefix plus one token of its own, with a rejection-sampling rule that preserves its output
distribution. It helps when the target's verification pass costs about as much as a single decode step
(memory-bound GPU serving), the draft is much cheaper, and acceptance is high. It can *slow* generation when
the draft is too expensive, as this chapter's CPU measurement shows.
*Follow-up:* Name draft-free variants. (Medusa heads, EAGLE, n-gram/prompt lookup.)

**Q15. How would you decide whether a new model is better for your product?** *(Medium)*
Shortlist with public benchmarks, reading their setup, uncertainty and contamination. Then run your golden
dataset with paired comparisons and confidence intervals, check cost and latency at your context lengths,
review failures qualitatively, and confirm with an online A/B test or a staged rollout.

**Q16. Would you use a proprietary API or self-host an open-weight model?** *(Medium)*
Decide on data constraints, required quality, volume and utilization, latency, customization and team
capacity. Show the cost crossover: fixed GPU cost divided by tokens actually served, against the API's per-token
price. Mention middle options, such as managed open-weight endpoints and private deployments, and routing
between models. Check licenses.

**Q17. Users report that responses get slower as conversations get longer. Why, and what do you do?** *(Medium)*
Every turn resends the whole history, so prefill work and time to first token grow with conversation length.
Attention over the KV cache also makes each decode step slightly slower. Fixes: prompt or prefix caching,
trimming or summarizing old turns (§3.4), retrieving relevant history instead of resending all of it, and
capping context.

**Q18. An 8B model on a 24 GB GPU runs out of memory at 20 concurrent users. Diagnose it.** *(Hard)*
After 16 GB of BF16 weights and overhead, about 6 GiB remains for the KV cache: roughly 49,000 tokens at
128 KiB per token, or about 2,400 tokens per user at 20 users. Long prompts exhaust it. Options: cap context
or concurrent sequences in the engine's settings, use an FP8 KV cache, use 4-bit weights to free about 11 GB,
use prefix caching for shared prompts, or move to a larger GPU. Show the arithmetic.

---

## 3.17 Exercises

1. **Compute budget.** Estimate training FLOPs and H100-hours for a 1B model trained on 2T tokens and for a
   Chinchilla-optimal 1B model. How many times longer is the over-trained run, and why might it be worth it?
2. **Memory planner.** Write `plan(config_path, gpu_gb, weight_bits, kv_bits, context)` that reads a Hugging
   Face `config.json` and reports weight memory, KV bytes per token and the maximum number of concurrent
   sequences. Test it on SmolLM2-135M and on a Llama-3-8B-class config.
3. **Cached generation for the from-scratch model.** Add a KV cache and a `generate()` method to
   `llama_from_scratch.py` (§3.2). Verify that greedy output matches Hugging Face's `generate()` token for
   token, and measure the speed-up for 200 new tokens.
4. **Penalties.** Add repetition, frequency and presence penalties to `filter_logits` (§3.6). Reproduce the
   greedy loop on "The history of the city began" and find the smallest penalty that breaks it.
5. **Label-scoring classifier.** Build a five-intent classifier for customer messages with label scoring
   (§3.5). Label 50 messages yourself and report accuracy with a Wilson interval. Compare it with
   generating free text and parsing it, including the rate of unparseable outputs.
6. **Is agreement calibrated?** For 30 factual questions with known answers, sample 8 answers each and
   plot accuracy against agreement level (§3.8). Is the majority answer reliable when agreement is 8/8?
   When it is 4/8?
7. **Asymmetric quantization.** Add zero-point (asymmetric) quantization to `quant.py` (§3.10) and compare
   it with symmetric quantization at 4 and 3 bits with groups of 32 and 128.
8. **Exact speculative sampling.** Implement the sampling version of speculative decoding with the rejection
   rule from Leviathan et al. (2023). On a toy vocabulary of 10 tokens, show empirically that the output
   distribution matches the target's.
9. **Harness comparison.** Run EleutherAI's lm-evaluation-harness on SmolLM2-360M-Instruct for
   `mmlu_high_school_geography` and compare its accuracy with this chapter's harness (§3.12). Explain any
   difference.
10. **A realistic cost model.** Extend `crossover.py` (§3.13) with an hourly traffic curve and autoscaling
    with a minimum of two replicas. Compute the real average utilization and the monthly cost per million
    tokens.

---

## 3.18 References and Further Reading

**Courses, books and guides**
- Stanford CS336, *Language Modeling from Scratch*: https://stanford-cs336.github.io/spring2025/
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, code repository: https://github.com/rasbt/LLMs-from-scratch
- Hugging Face, *The Ultra-Scale Playbook: Training LLMs on GPU Clusters* (2025): https://huggingface.co/spaces/nanotron/ultrascale-playbook
- Google DeepMind, *How to Scale Your Model* (rooflines, sharding and inference): https://jax-ml.github.io/scaling-book/
- Leskovec, Rajaraman and Ullman, *Mining of Massive Datasets*, Chapter 3 (MinHash and LSH): http://www.mmds.org/
- Hugging Face Transformers, *Generation strategies*: https://huggingface.co/docs/transformers/generation_strategies
- Hugging Face, *safetensors* documentation: https://huggingface.co/docs/safetensors
- Lilian Weng, *Extrinsic Hallucinations in LLMs* (2024): https://lilianweng.github.io/posts/2024-07-07-hallucination/

**Data, pretraining and scaling**
- Kaplan et al., *Scaling Laws for Neural Language Models* (2020): https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla, 2022): https://arxiv.org/abs/2203.15556
- Penedo et al., *The FineWeb Datasets* (2024): https://arxiv.org/abs/2406.17557
- Lee et al., *Deduplicating Training Data Makes Language Models Better* (2022): https://arxiv.org/abs/2107.06499
- Wenzek et al., *CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data* (2019): https://arxiv.org/abs/1911.00359
- Hu et al., *MiniCPM* (warmup–stable–decay schedule, 2024): https://arxiv.org/abs/2404.06395
- Meta, *Llama 3 model card* (training compute): https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md
- Allal et al., *SmolLM2: When Smol Goes Big* (2025): https://arxiv.org/abs/2502.02737

**Architecture**
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models* (2023): https://arxiv.org/abs/2302.13971
- Grattafiori et al., *The Llama 3 Herd of Models* (2024): https://arxiv.org/abs/2407.21783
- Zhang and Sennrich, *Root Mean Square Layer Normalization* (2019): https://arxiv.org/abs/1910.07467
- Shazeer, *GLU Variants Improve Transformer* (2020): https://arxiv.org/abs/2002.05202
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021): https://arxiv.org/abs/2104.09864
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models* (2023): https://arxiv.org/abs/2305.13245
- Jiang et al., *Mistral 7B* (2023): https://arxiv.org/abs/2310.06825
- Jiang et al., *Mixtral of Experts* (2024): https://arxiv.org/abs/2401.04088
- DeepSeek-AI, *DeepSeek-V2* (multi-head latent attention, 2024): https://arxiv.org/abs/2405.04434
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024): https://arxiv.org/abs/2412.19437
- Qwen Team, *Qwen3 Technical Report* (2025): https://arxiv.org/abs/2505.09388
- OpenAI, *gpt-oss-120b and gpt-oss-20b Model Card* (2025): https://arxiv.org/abs/2508.10925

**Context and long context**
- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023): https://arxiv.org/abs/2307.03172
- Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?* (2024): https://arxiv.org/abs/2404.06654
- Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation* (2023): https://arxiv.org/abs/2306.15595
- Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (2023): https://arxiv.org/abs/2309.00071

**Probabilities and decoding**
- Fan, Lewis and Dauphin, *Hierarchical Neural Story Generation* (top-k, 2018): https://arxiv.org/abs/1805.04833
- Holtzman et al., *The Curious Case of Neural Text Degeneration* (nucleus sampling, 2020): https://arxiv.org/abs/1904.09751
- Nguyen et al., *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs* (2024): https://arxiv.org/abs/2407.01082
- Keskar et al., *CTRL: A Conditional Transformer Language Model* (repetition penalty, 2019): https://arxiv.org/abs/1909.05858
- He and Thinking Machines Lab, *Defeating Nondeterminism in LLM Inference* (2025): https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- OpenAI, *GPT-4 Technical Report* (calibration after post-training, 2023): https://arxiv.org/abs/2303.08774
- OpenAI, *Responses API reference*: https://platform.openai.com/docs/api-reference/responses

**Post-training and alignment**
- Askell et al., *A General Language Assistant as a Laboratory for Alignment* (2021): https://arxiv.org/abs/2112.00861
- Christiano et al., *Deep Reinforcement Learning from Human Preferences* (2017): https://arxiv.org/abs/1706.03741
- Stiennon et al., *Learning to Summarize from Human Feedback* (2020): https://arxiv.org/abs/2009.01325
- Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT, 2022): https://arxiv.org/abs/2203.02155
- Schulman et al., *Proximal Policy Optimization Algorithms* (2017): https://arxiv.org/abs/1707.06347
- Zhou et al., *LIMA: Less Is More for Alignment* (2023): https://arxiv.org/abs/2305.11206
- Rafailov et al., *Direct Preference Optimization* (2023): https://arxiv.org/abs/2305.18290
- Azar et al., *A General Theoretical Paradigm to Understand Learning from Human Preferences* (IPO, 2023): https://arxiv.org/abs/2310.12036
- Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization* (2024): https://arxiv.org/abs/2402.01306
- Hong et al., *ORPO: Monolithic Preference Optimization without Reference Model* (2024): https://arxiv.org/abs/2403.07691
- Meng et al., *SimPO: Simple Preference Optimization with a Reference-Free Reward* (2024): https://arxiv.org/abs/2405.14734
- Bai et al., *Constitutional AI: Harmlessness from AI Feedback* (2022): https://arxiv.org/abs/2212.08073
- Shao et al., *DeepSeekMath* (introduces GRPO, 2024): https://arxiv.org/abs/2402.03300
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025): https://arxiv.org/abs/2501.12948
- Sharma et al., *Towards Understanding Sycophancy in Language Models* (2023): https://arxiv.org/abs/2310.13548
- Qi et al., *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* (2023): https://arxiv.org/abs/2310.03693
- Hugging Face TRL documentation: https://huggingface.co/docs/trl

**Hallucination**
- Ji et al., *Survey of Hallucination in Natural Language Generation* (2023): https://arxiv.org/abs/2202.03629
- Huang et al., *A Survey on Hallucination in Large Language Models* (2023): https://arxiv.org/abs/2311.05232
- Kandpal et al., *Large Language Models Struggle to Learn Long-Tail Knowledge* (2023): https://arxiv.org/abs/2211.08411
- Kalai et al., *Why Language Models Hallucinate* (2025): https://arxiv.org/abs/2509.04664
- Zhang et al., *How Language Model Hallucinations Can Snowball* (2023): https://arxiv.org/abs/2305.13534
- Manakul, Liusie and Gales, *SelfCheckGPT* (2023): https://arxiv.org/abs/2303.08896
- Farquhar et al., *Detecting Hallucinations in Large Language Models Using Semantic Entropy* (Nature, 2024): https://www.nature.com/articles/s41586-024-07421-0
- Dhuliawala et al., *Chain-of-Verification Reduces Hallucination in Large Language Models* (2023): https://arxiv.org/abs/2309.11495

**Inference, caching and serving**
- Pope et al., *Efficiently Scaling Transformer Inference* (2022): https://arxiv.org/abs/2211.05102
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, 2023): https://arxiv.org/abs/2309.06180
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022): https://www.usenix.org/conference/osdi22/presentation/yu
- Dao et al., *FlashAttention* (2022): https://arxiv.org/abs/2205.14135
- Dao, *FlashAttention-2* (2023): https://arxiv.org/abs/2307.08691
- Shah et al., *FlashAttention-3* (2024): https://arxiv.org/abs/2407.08608
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention, 2023): https://arxiv.org/abs/2312.07104
- Leviathan, Kalman and Matias, *Fast Inference from Transformers via Speculative Decoding* (2023): https://arxiv.org/abs/2211.17192
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* (2023): https://arxiv.org/abs/2302.01318
- Cai et al., *Medusa* (2024): https://arxiv.org/abs/2401.10774
- Li et al., *EAGLE* (2024): https://arxiv.org/abs/2401.15077
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (chunked prefill, 2024): https://arxiv.org/abs/2403.02310
- Zhong et al., *DistServe* (disaggregated prefill and decode, 2024): https://arxiv.org/abs/2401.09670
- Patel et al., *Splitwise* (2024): https://arxiv.org/abs/2311.18677
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM, 2023): https://arxiv.org/abs/2309.17453
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference* (2023): https://arxiv.org/abs/2306.14048
- vLLM documentation: https://docs.vllm.ai/
- SGLang: https://github.com/sgl-project/sglang
- NVIDIA TensorRT-LLM: https://github.com/NVIDIA/TensorRT-LLM
- llama.cpp: https://github.com/ggml-org/llama.cpp
- Ollama: https://github.com/ollama/ollama

**Quantization**
- Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022): https://arxiv.org/abs/2208.07339
- Xiao et al., *SmoothQuant* (2023): https://arxiv.org/abs/2211.10438
- Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2023): https://arxiv.org/abs/2210.17323
- Lin et al., *AWQ: Activation-aware Weight Quantization* (2024): https://arxiv.org/abs/2306.00978
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4, 2023): https://arxiv.org/abs/2305.14314
- Micikevicius et al., *FP8 Formats for Deep Learning* (2022): https://arxiv.org/abs/2209.05433
- Rouhani et al., *Microscaling Data Formats for Deep Learning* (MX formats, 2023): https://arxiv.org/abs/2310.10537

**Benchmarks and evaluation**
- Hendrycks et al., *Measuring Massive Multitask Language Understanding* (MMLU, 2021): https://arxiv.org/abs/2009.03300
- Wang et al., *MMLU-Pro* (2024): https://arxiv.org/abs/2406.01574
- Gema et al., *Are We Done with MMLU?* (2024): https://arxiv.org/abs/2406.04127
- Rein et al., *GPQA: A Graduate-Level Google-Proof Q&A Benchmark* (2023): https://arxiv.org/abs/2311.12022
- Phan et al., *Humanity's Last Exam* (2025): https://arxiv.org/abs/2501.14249
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K, 2021): https://arxiv.org/abs/2110.14168
- Hendrycks et al., *Measuring Mathematical Problem Solving with the MATH Dataset* (2021): https://arxiv.org/abs/2103.03874
- Chen et al., *Evaluating Large Language Models Trained on Code* (HumanEval, 2021): https://arxiv.org/abs/2107.03374
- Jain et al., *LiveCodeBench* (2024): https://arxiv.org/abs/2403.07974
- Jimenez et al., *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* (2024): https://arxiv.org/abs/2310.06770
- OpenAI, *Introducing SWE-bench Verified* (2024): https://openai.com/index/introducing-swe-bench-verified/
- Zhou et al., *Instruction-Following Evaluation for Large Language Models* (IFEval, 2023): https://arxiv.org/abs/2311.07911
- Berkeley Function Calling Leaderboard (BFCL): https://gorilla.cs.berkeley.edu/leaderboard.html
- Yao et al., *τ-bench* (2024): https://arxiv.org/abs/2406.12045
- Chiang et al., *Chatbot Arena* (2024): https://arxiv.org/abs/2403.04132
- Singh et al., *The Leaderboard Illusion* (2025): https://arxiv.org/abs/2504.20879
- Zheng et al., *Large Language Models Are Not Robust Multiple Choice Selectors* (2024): https://arxiv.org/abs/2309.03882
- Zhao et al., *Calibrate Before Use: Improving Few-Shot Performance of Language Models* (2021): https://arxiv.org/abs/2102.09690
- Gu et al., *OLMES: A Standard for Language Model Evaluations* (cloze vs multiple-choice formulations, 2024): https://arxiv.org/abs/2406.08446
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3, contamination analysis, 2020): https://arxiv.org/abs/2005.14165
- Srivastava et al., *Beyond the Imitation Game* (BIG-bench, 2022): https://arxiv.org/abs/2206.04615
- Shi et al., *Detecting Pretraining Data from Large Language Models* (Min-K% Prob, 2024): https://arxiv.org/abs/2310.16789
- Zhang et al., *A Careful Examination of Large Language Model Performance on Grade School Arithmetic* (GSM1k, 2024): https://arxiv.org/abs/2405.00332
- EleutherAI, *lm-evaluation-harness*: https://github.com/EleutherAI/lm-evaluation-harness
- Liang et al., *Holistic Evaluation of Language Models* (HELM, 2022): https://arxiv.org/abs/2211.09110
- Hugging Face, *lighteval*: https://github.com/huggingface/lighteval
- UK AI Security Institute, *Inspect*: https://inspect.aisi.org.uk/

**Open models and licensing**
- Open Source Initiative, *The Open Source AI Definition 1.0* (2024): https://opensource.org/ai/open-source-ai-definition
- Groeneveld et al., *OLMo: Accelerating the Science of Language Models* (2024): https://arxiv.org/abs/2402.00838
- Meta, *Llama 3 Community License*: https://github.com/meta-llama/llama3/blob/main/LICENSE
- Google, *Gemma Terms of Use*: https://ai.google.dev/gemma/terms

---

**Next:** [Chapter 4 — Prompt Engineering](04_Prompt_Engineering.md), which turns everything this chapter
explained about how models read context and choose tokens into a discipline: system prompts, few-shot
examples, reasoning models, structured outputs, tool calling, and defences against prompt injection.
