# Chapter 2 — Deep Learning and NLP: From Tokens to Transformers

> **Level 2 of 12** · Estimated time: 2 weeks (20–24 hours) · Prerequisites: Chapter 1 (shapes, softmax,
> cross-entropy, autograd, the PyTorch training loop)
> **What you will build:** a byte-level BPE tokenizer from scratch, scaled dot-product and multi-head
> attention verified against PyTorch's fused kernel, rotary position embeddings, a 0.8M-parameter GPT
> trained on a laptop CPU, and a fine-tuned BERT classifier measured against a frozen-feature baseline.

---

## Chapter at a Glance

The large language models in this course are built on the transformer. Open-weight models such as
Llama, Qwen and Mistral are documented *decoder-only* transformers: a stack of identical blocks that
turns a sequence of token IDs into a probability distribution over the next token. Proprietary
providers publish fewer details, but OpenAI's GPT-4 technical report, for example, describes "a
Transformer-style model pre-trained to predict the next token". The embedding models behind your
vector database (Chapter 5) and the rerankers in your RAG pipeline (Chapter 6) are transformers too,
usually *encoder-only* ones.

This chapter builds that architecture from raw text upward. Here the abstractions of Chapter 1 become
the machinery of an LLM. It is also the chapter that interviewers probe most with "explain it from
scratch" questions.

Engineers sometimes ask whether this depth is necessary just to call an API. It is, because the
internals keep surfacing as production behaviour:

- **Tokenization** sets your bill, your effective context window and your multilingual fairness. It
  also explains many "strange" model failures: miscounted letters, fragile arithmetic, and sensitivity
  to whitespace.
- **Attention** sets memory and latency. Its quadratic cost is why long contexts are expensive and why
  inference servers manage a KV cache (Chapter 3).
- **The encoder/decoder distinction** decides which model you use for embeddings, classification,
  reranking and generation. A wrong choice costs accuracy or money.
- **Pretraining versus fine-tuning** frames every adaptation decision you will make in Chapters 4, 6 and 8.

**Learning objectives.** By the end of this chapter you will be able to:

1. Explain inductive bias and why transformers displaced recurrent and convolutional models for language.
2. Handle text correctly at the byte, code-point and normalization level, and recognize the Unicode
   tricks used in attacks.
3. Implement byte-level BPE from scratch, compare BPE, WordPiece and Unigram tokenizers, and estimate
   token costs across languages.
4. Explain Word2Vec, GloVe and FastText, and their limitations relative to contextual embeddings.
5. Write the RNN, LSTM and GRU update equations, and explain vanishing gradients with measurements.
6. Derive scaled dot-product attention, implement it with masks, and justify the $\sqrt{d_k}$ factor numerically.
7. Trace every tensor shape through multi-head attention, and explain multi-query and grouped-query attention.
8. Assemble a full transformer block, count its parameters, and explain pre-norm, the residual stream,
   SwiGLU and mixture-of-experts layers.
9. Compare sinusoidal, learned, rotary (RoPE) and ALiBi position schemes.
10. Choose between encoder-only, decoder-only and encoder–decoder models for a given task.
11. Train a GPT from scratch, and fine-tune an encoder classifier with Hugging Face.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| Inductive bias; why transformers won | **CORE** | Medium |
| Unicode, normalization, text hygiene | **CORE** | Low (high at work) |
| Subword tokenization: BPE, WordPiece, Unigram | **CORE** | High |
| Token economics across languages | **CORE** | High |
| Word2Vec, GloVe, FastText | **ADVANCED** | Medium |
| RNN, LSTM, GRU and vanishing gradients | **ADVANCED** | Medium |
| Seq2seq and additive (Bahdanau) attention | **ADVANCED** | Medium |
| Scaled dot-product self-attention and masking | **CORE** | High |
| Multi-head attention, MQA, GQA | **CORE** | High |
| Transformer block, pre-norm, residual stream, FFN/SwiGLU | **CORE** | High |
| Parameter counting | **CORE** | High |
| Mixture of experts | **ADVANCED** | Medium |
| Positional encodings: sinusoidal, learned, RoPE, ALiBi | **CORE** | High |
| Encoder-only vs decoder-only vs encoder–decoder | **CORE** | High |
| Contextual embeddings and pooling | **CORE** | High |
| Pretraining objectives; fine-tuning vs feature extraction | **CORE** | High |
| State-space models (Mamba), linear attention | **RESEARCH** | Low |
| Mechanistic interpretability (induction heads, circuits) | **RESEARCH** | Low |

```mermaid
flowchart LR
    A["Raw text<br/>'The cat sat'"] --> B["Normalize<br/>Unicode NFC<br/>§2.2"]
    B --> C["Tokenizer<br/>byte-level BPE<br/>§2.3"]
    C --> D["Token IDs<br/>[976, 9059, 10139]"]
    D --> E["Embedding lookup<br/>+ position information<br/>§2.10"]
    E --> F["N × transformer block<br/>attention §2.7–2.8<br/>MLP §2.9"]
    F --> G["Final norm<br/>+ LM head"]
    G --> H["Logits over<br/>the vocabulary"]
    H --> I["Softmax and<br/>sampling → next token"]
```

*Figure 2.1 — The path from text to the next token, and the section that covers each stage. The
token IDs are the real `o200k_base` encoding of "The cat sat".*

Read Figure 2.1 left to right. Text is normalized and split into **tokens**, integers drawn from a
fixed vocabulary. Each ID is looked up in an embedding table, and position information is added so
that the model can tell "dog bites man" from "man bites dog". A stack of transformer blocks then
repeatedly mixes information *between* tokens (attention) and transforms each token's vector
*individually* (the MLP). The final vector at each position is projected onto the vocabulary to give
**logits**, one score per possible next token, which softmax turns into probabilities (§1.3). At
inference time the whole pipeline runs once per generated token, and the sampled token is appended to
the input. Chapter 3 makes that loop efficient.

---

## 2.1 Architectures and Inductive Biases

A neural architecture is a hypothesis about the structure of the data. Its **inductive bias** is the
set of assumptions it makes *before* seeing any data, which determines which functions are easy to
represent and learn and which are hard. A strong bias helps when it matches the data and data is
scarce. It hurts when it is wrong, or when data is abundant enough for the model to learn the
structure itself.

| Architecture | Built-in assumption | What is shared | Weakness for language |
|--------------|---------------------|----------------|-----------------------|
| MLP (fully connected) | Little beyond smoothness; fixed input size | Nothing across positions | No notion of order; cannot take variable-length input; parameters grow with input size |
| CNN | Locality and translation equivariance: nearby elements matter most, and a pattern means the same thing anywhere | Kernel weights across positions | Long-range dependencies need many stacked layers |
| RNN, LSTM, GRU | Sequential processing; the past is summarized in a fixed-size state | The same cell at every time step | Cannot parallelize across time; long paths between distant tokens |
| Transformer | Very little: tokens form a set, any token may interact with any other, and order must be injected | Projection weights across positions | Quadratic cost in sequence length; needs a lot of data |

The original transformer paper (Vaswani et al., 2017, Table 1) summarizes the trade-off for a
sequence of length $n$ and representation width $d$:

| Layer type | Compute per layer | Sequential operations | Maximum path length |
|------------|-------------------|-----------------------|---------------------|
| Self-attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional (kernel width $k$) | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |

Each column has a practical meaning:

- **Sequential operations** decide training speed on parallel hardware. An RNN must finish step $t$
  before starting step $t+1$. Attention processes all positions at once as a few large matrix
  multiplications, which is exactly what GPUs are built for.
- **Maximum path length** decides how easily a model learns dependencies between distant tokens.
  A gradient connecting token 1 and token 500 passes through 499 recurrent steps but a single
  attention step. Section 2.5 measures what happens to gradients over long recurrent paths.
- **Compute per layer** is where attention pays. Its cost is quadratic in $n$. When $n < d$, which
  was typical for sentences in 2017, attention is cheaper than recurrence. For today's long contexts
  it dominates, and that drives FlashAttention, KV-cache engineering and long-context techniques
  (Chapter 3).

```mermaid
flowchart TB
    subgraph RNN["Recurrent: one hop per step"]
        direction LR
        r1["x₁"] --> r2["h₂"] --> r3["h₃"] --> r4["h₄"] --> r5["h₅"]
    end
    subgraph ATT["Self-attention: one hop from any token"]
        direction LR
        a1["x₁"] --> a5["x₅"]
        a2["x₂"] --> a5
        a3["x₃"] --> a5
        a4["x₄"] --> a5
    end
    RNN ~~~ ATT
```

*Figure 2.2 — Path length. In a recurrent network $x_1$ reaches position 5 only through four state
updates. In self-attention it is one learned, weighted connection away.*

In the recurrent half of Figure 2.2, each arrow is a nonlinear state update, and the signal from
$x_1$ must survive all of them. In the attention half, position 5 computes a weight for every earlier
token and reads it in one step. That weight is computed from the content of the tokens, so the model
learns *which* distant tokens matter rather than hoping they survive a chain of updates.

**The bitter lesson.** Rich Sutton's 2019 essay *The Bitter Lesson* argues that general methods which
scale with computation eventually beat methods that encode human knowledge. Transformers are the
clearest NLP example. They build in less structure than RNNs or linguistic pipelines, but they
parallelize well enough to be trained on vastly more data. The resulting empirical regularity, loss
falling as a smooth power law in parameters, data and compute, is the scaling-law story in §3.1.

**After the transformer?** *(RESEARCH)* Linear-time sequence models revive the recurrent idea for
cheaper inference. State-space models such as Mamba (Gu and Dao, 2023), and RWKV, process each new
token with constant memory rather than a growing cache. Several recent open-weight models are
*hybrids* that interleave attention layers with linear-time layers. You should be able to explain the
trade-off: constant-memory inference versus attention's exact, content-addressed access to every
earlier token. You do not need to implement these models.

> [!IMPORTANT]
> **Interview focus:** "Why did transformers replace RNNs?" A strong answer has three parts:
> parallelism across positions during training, constant path length between any two tokens, and
> predictable improvement with scale. Then name the cost, $O(n^2)$ attention, and how production
> systems mitigate it (FlashAttention, KV caching, GQA).

**Common mistake.** Saying transformers have "no inductive bias". They share weights across
positions, use residual connections, and (in decoders) mask the future. The accurate claim is that
their biases are *weaker* and more general than those of RNNs and CNNs.

---

## 2.2 Text as Data

### Bytes, code points and graphemes

Text reaches a model as a sequence of bytes. A Python `str` is a sequence of Unicode **code points**,
and UTF-8 encodes each code point in one to four bytes. What a person perceives as one character, a
**grapheme cluster**, can be several code points. An accented letter can be a single precomposed code
point or a base letter followed by a combining accent, and many emoji are sequences of code points
joined by invisible joiners.

```python
import unicodedata

composed, decomposed = "café", "café"     # é as one code point vs e + combining accent
print(composed, decomposed, composed == decomposed, len(composed), len(decomposed))

def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)

print("equal after NFC:", nfc(composed) == nfc(decomposed))
print("UTF-8 bytes per character:", [len(ch.encode("utf-8")) for ch in ("a", "é", "ह", "🙂")])
print("NFKC:", unicodedata.normalize("NFKC", "ﬁle ① ＡＢＣ"))
```

Expected output:

```text
café café False 4 5
equal after NFC: True
UTF-8 bytes per character: [1, 2, 3, 4]
NFKC: file 1 ABC
```

The two strings print identically but compare unequal and have different lengths. A cache keyed on
the raw string would miss, a deduplication hash would treat them as different documents, and an exact
keyword search would fail. **Normalization** maps equivalent sequences to one canonical form:

| Form | What it does | Use it for |
|------|--------------|------------|
| NFC | Canonical composition (é as one code point) | The default for storage, comparison, hashing and model input |
| NFD | Canonical decomposition (e + accent) | Stripping accents: decompose, then drop combining marks |
| NFKC | Compatibility composition: folds ligatures, full-width letters, circled digits | Derived search keys and blocklists; it is lossy |
| NFKD | Compatibility decomposition | Rarely needed directly |

Three rules cover most production needs:

1. **Normalize to NFC at ingestion**, for documents and queries alike, so that identical-looking
   strings hash, deduplicate and match identically.
2. **Use NFKC plus case folding only for derived keys**, such as search terms and blocklists. Never
   overwrite the original text shown to users or sent to the model.
3. **Budget in tokens, not characters or bytes.** The next section shows why.

### Unicode as an attack surface

Characters that look identical, or that are invisible, are a standard tool for evading filters:

```python
import unicodedata

latin, mixed = "paypal", "pаypal"            # the first 'a' is CYRILLIC SMALL LETTER A
print(latin == mixed, [unicodedata.name(c) for c in mixed[:2]])

hidden = "ignore​previous"                   # zero-width space between the words
print(len(hidden), "ignore previous" in hidden, unicodedata.category("​"))
```

Expected output:

```text
False ['LATIN SMALL LETTER P', 'CYRILLIC SMALL LETTER A']
15 False Cf
```

A keyword filter looking for "ignore previous" misses the second string, yet a model may still read
it as that phrase. Security researchers have also shown that characters from the Unicode *Tags* block
(U+E0000–U+E007F), which render as nothing at all, can smuggle hidden instructions to models that
read them. Chapter 11 (§11.16) builds layered prompt-injection defenses. The minimum hygiene at
ingestion is to log and strip format-category (`Cf`) characters you do not need, while keeping the
joiners that some scripts (for example Persian and many Indic scripts) and emoji sequences require.

### Classical preprocessing in the LLM era

Classical NLP pipelines lowercased text, removed stop words, and stemmed or lemmatized words. These
steps are **harmful as LLM input**. Models were trained on raw text, and stop-word lists often
contain "not", so removing it can invert the meaning. They remain useful in one place: **lexical
search**. A BM25 index (Chapter 5, §5.4) uses analyzers that lowercase, stem and drop stop words so
that "running" matches "runs".

| Technique | Text sent to an LLM | Lexical (BM25) index | Text sent to an embedding model |
|-----------|---------------------|----------------------|---------------------------------|
| Unicode NFC normalization | Yes | Yes | Yes |
| Lowercasing | No | Yes (analyzer) | No (unless the model is uncased) |
| Stop-word removal | No | Often | No |
| Stemming or lemmatization | No | Often | No |
| Boilerplate removal (headers, footers, navigation) | Yes | Yes | Yes |

The hard preprocessing problem in GenAI systems is upstream of all of this: extracting clean text,
tables and structure from PDFs, HTML and scans. Chapter 6 (§6.3–6.5) and Chapter 10 (§10.4) treat it
in depth.

---

## 2.3 Tokenization in Depth

A **tokenizer** maps text to a sequence of integer IDs from a fixed vocabulary, and back. It is
trained *before* the model, on a sample of the training corpus, and is then frozen: the model's
embedding table has exactly one row per vocabulary entry. The tokenizer and the model are therefore
inseparable. Using the wrong tokenizer with a model produces garbage.

### Why subwords

| Granularity | Typical vocabulary | Sequence length | Unknown words | Used by |
|-------------|-------------------|-----------------|---------------|---------|
| Word | 100k – 1M+ | Short | Common; mapped to `[UNK]` | Classical NLP, Word2Vec |
| Character or byte | ~100 – 256 | Several times longer than subwords | None | Byte-level research models, our mini-GPT (§2.14) |
| Subword | ~30k (BERT) to over 250k (Gemma) | Moderate | None with byte fallback | Essentially all modern LLMs |

Subwords are the compromise. Frequent words become single tokens, rare words split into reusable
pieces, and nothing is ever "unknown". Sequence length matters twice over: attention cost grows with
the square of the token count (§2.7), and providers bill per token. A tokenizer that encodes your
language 20% more compactly makes every call about 20% cheaper and every context window effectively
20% longer.

### Byte-pair encoding from scratch

Byte-pair encoding (BPE) was a compression algorithm before Sennrich et al. (2016) applied it to
neural machine translation. GPT-2 (Radford et al., 2019) made it **byte-level**: the base vocabulary
is the 256 possible byte values, so any string in any language, and even binary data, can be encoded.

```mermaid
flowchart TB
    A["Training text → UTF-8 bytes<br/>vocabulary = 256 byte values"] --> B["Count every adjacent pair<br/>of tokens in the corpus"]
    B --> C["Pick the most frequent pair<br/>for example ('t', 'h')"]
    C --> D["Create a new token 'th',<br/>record the merge rule,<br/>replace every occurrence"]
    D --> E{"Vocabulary at<br/>target size?"}
    E -- "no" --> B
    E -- "yes" --> F["Save the ordered merge list.<br/>Encoding replays merges<br/>in the order they were learned"]
```

*Figure 2.3 — The BPE training loop. The output is an ordered list of merge rules; the vocabulary is
the 256 bytes plus one new token per merge.*

The loop in Figure 2.3 is greedy and purely frequency-driven. Training produces an ordered list of
merges. Encoding new text starts from bytes and repeatedly applies the earliest-learned merge that
appears in the sequence, which is exactly how GPT-2 and `tiktoken` encode.

```python
"""bpe.py — byte-pair encoding from scratch (byte-level, without GPT-2's regex pre-split)."""
from collections import Counter


def get_pair_counts(ids: list[int]) -> Counter:
    return Counter(zip(ids, ids[1:]))


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPE:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}            # (a, b) -> new token id
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        assert vocab_size >= 256
        ids = list(text.encode("utf-8"))                         # start from raw bytes
        for new_id in range(256, vocab_size):
            counts = get_pair_counts(ids)
            if not counts:
                break
            pair = max(counts, key=counts.get)                   # most frequent adjacent pair
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(f"merge {new_id - 255:2d}: {self.vocab[pair[0]]!r:>8} + {self.vocab[pair[1]]!r:<8}"
                      f" -> {self.vocab[new_id]!r:<12} (count {counts[pair]})")

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = get_pair_counts(ids)
            # apply the merge that was learned EARLIEST (lowest new id) among the pairs present
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


if __name__ == "__main__":
    corpus = ("the lower the latency the better the user experience. "
              "lower latency means faster tokens; faster tokens mean happier users. ") * 20
    bpe = ByteBPE()
    bpe.train(corpus, vocab_size=256 + 12, verbose=True)
    for s in ["the latency", "lowest latency", "Latenz (de)", "naïve 🙂"]:
        ids = bpe.encode(s)
        print(f"{s!r:18} bytes={len(s.encode('utf-8')):2d} tokens={len(ids):2d} "
              f"pieces={[bpe.vocab[i].decode('utf-8', 'replace') for i in ids]}")
        assert bpe.decode(ids) == s                              # lossless round trip
```

Expected output:

```text
merge  1:     b'e' + b'r'     -> b'er'        (count 180)
merge  2:    b'er' + b' '     -> b'er '       (count 140)
merge  3:     b'e' + b'n'     -> b'en'        (count 100)
merge  4:     b't' + b'h'     -> b'th'        (count 80)
merge  5:    b'th' + b'e'     -> b'the'       (count 80)
merge  6:   b'the' + b' '     -> b'the '      (count 80)
merge  7:    b'en' + b'c'     -> b'enc'       (count 60)
merge  8:     b't' + b'er '   -> b'ter '      (count 60)
merge  9:  b'the ' + b'l'     -> b'the l'     (count 40)
merge 10:     b'o' + b'w'     -> b'ow'        (count 40)
merge 11:    b'ow' + b'er '   -> b'ower '     (count 40)
merge 12:     b'a' + b't'     -> b'at'        (count 40)
'the latency'      bytes=11 tokens= 4 pieces=['the l', 'at', 'enc', 'y']
'lowest latency'   bytes=14 tokens=10 pieces=['l', 'ow', 'e', 's', 't', ' ', 'l', 'at', 'enc', 'y']
'Latenz (de)'      bytes=11 tokens= 9 pieces=['L', 'at', 'en', 'z', ' ', '(', 'd', 'e', ')']
'naïve 🙂'          bytes=11 tokens=11 pieces=['n', 'a', '�', '�', 'v', 'e', ' ', '�', '�', '�', '�']
```

**Line by line.**

- `list(text.encode("utf-8"))` works on bytes rather than characters. This one decision makes the
  tokenizer universal: every string has a representation, so no `[UNK]` token is needed.
- `get_pair_counts` and `max(counts, key=counts.get)` implement the greedy, frequency-based choice.
  Ties go to the pair seen first, because `Counter` preserves insertion order, so training is
  deterministic.
- `merge` replaces non-overlapping occurrences from left to right and returns a shorter sequence.
- `self.vocab[new_id] = ... + ...` stores each new token's byte string, which is all `decode` needs.
- `encode` repeatedly applies the lowest-ranked (earliest-learned) merge present. Applying merges in
  training order reproduces the segmentation the model saw during training.
- `decode(..., errors="replace")` exists because a single token can be a *partial* UTF-8 sequence.
  Joined in order the bytes decode cleanly, but printed one token at a time they show `�`, as the
  last line of the output does.

**What the output teaches.**

1. Merges track frequency: `er`, `er `, `th`, `the`, `the ` are the most common fragments of this corpus.
2. Merge 9, `the l`, crosses a word boundary because "the lower" and "the latency" are frequent here.
   Production tokenizers prevent this with **pre-tokenization**. A regular expression first splits
   text into chunks (words with their leading space, numbers, punctuation), and BPE runs within each
   chunk. This is why `' hello'` and `'hello'` are different tokens in GPT-style vocabularies.
3. Unseen text such as "Latenz" and "lowest" still encodes, just in smaller pieces.
4. Characters not covered by any merge fall back to raw bytes. `ï` costs 2 tokens and the emoji
   costs 4, so rare scripts and emoji are expensive under a tokenizer trained mostly on English.

### WordPiece, Unigram and SentencePiece

**WordPiece** (Schuster and Nakajima, 2012; used by BERT) also merges bottom-up. Instead of raw
frequency it picks the pair that most increases the likelihood of the training data, which favours
pairs whose parts rarely occur apart. It marks word-internal pieces with `##`, and encoding uses
greedy longest-match-first.

**Unigram language-model tokenization** (Kudo, 2018) works top-down. It starts with a large candidate
vocabulary and repeatedly removes the pieces whose loss least reduces the likelihood of the corpus
under a unigram model. Encoding picks the most probable segmentation with the Viterbi algorithm. It
can also *sample* alternative segmentations during training (subword regularization), which makes
models more robust to spelling variation.

**SentencePiece** (Kudo and Richardson, 2018) is a library, not an algorithm. It implements BPE and
Unigram directly on raw text and treats the space as an ordinary symbol (`▁`), so it needs no
language-specific pre-tokenizer. That matters for languages written without spaces, such as Japanese,
Chinese and Thai. T5 and many multilingual models use SentencePiece Unigram. Llama 2 used a
SentencePiece BPE tokenizer with a 32k vocabulary; Llama 3 moved to a `tiktoken`-based BPE tokenizer
with a 128k vocabulary.

Here is the same phrase through one tokenizer of each kind:

```python
from transformers import AutoTokenizer

word = "Tokenization isn't trivial"
for repo in ("openai-community/gpt2", "google-bert/bert-base-uncased", "google-t5/t5-small"):
    tok = AutoTokenizer.from_pretrained(repo)
    enc = tok(word)
    print(f"{repo:32} {tok.convert_ids_to_tokens(enc['input_ids'])}")
```

Expected output:

```text
openai-community/gpt2            ['Token', 'ization', 'Ġisn', "'t", 'Ġtrivial']
google-bert/bert-base-uncased    ['[CLS]', 'token', '##ization', 'isn', "'", 't', 'trivial', '[SEP]']
google-t5/t5-small               ['▁To', 'ken', 'ization', '▁is', 'n', "'", 't', '▁trivia', 'l', '</s>']
```

- GPT-2 (byte-level BPE) shows a leading space as `Ġ`, an artifact of how its byte-to-character
  mapping displays the space byte. The contraction `'t` is one token because GPT-2's pre-tokenizer
  regex splits contractions out explicitly.
- BERT (WordPiece, uncased) lowercases, marks the continuation `##ization`, and wraps the input in
  its special tokens `[CLS]` and `[SEP]`, which its fine-tuning heads rely on (§2.11).
- T5 (SentencePiece Unigram) marks word starts with `▁` and appends the end-of-sequence token `</s>`.

The same five words become 5, 8 or 10 tokens. Token counts, context limits and prices are
therefore not portable between model families.

### Token economics: the same text, different bills

OpenAI publishes its tokenizers in the `tiktoken` library. Three generations of encodings show how
vocabulary design changes cost: `r50k_base` (GPT-2 and the original GPT-3), `cl100k_base` (GPT-3.5
and GPT-4) and `o200k_base` (GPT-4o, the o-series reasoning models, GPT-4.1 and GPT-5, according to
the model table in `tiktoken` itself).

```python
import tiktoken

SAMPLES = {
    "english": "Retrieval-augmented generation grounds answers in your documents.",
    "code": "def add(a: int, b: int) -> int:\n    return a + b",
    "numbers": "Order #1234567 shipped on 2026-12-04 for 1,299.99 EUR",
    "hindi": "मशीन लर्निंग मॉडल डेटा से सीखते हैं।",
    "japanese": "機械学習モデルはデータから学習します。",
}

print(f"{'sample':10} {'chars':>5} {'bytes':>5} | {'r50k':>5} {'cl100k':>6} {'o200k':>5}")
encs = {name: tiktoken.get_encoding(name) for name in ("r50k_base", "cl100k_base", "o200k_base")}
for label, text in SAMPLES.items():
    counts = [len(enc.encode(text)) for enc in encs.values()]
    print(f"{label:10} {len(text):5d} {len(text.encode('utf-8')):5d} | {counts[0]:5d} {counts[1]:6d} {counts[2]:5d}")

o200k = encs["o200k_base"]
for text in ["Order #1234567 shipped", " hello", "hello", "Hello", " HELLO"]:
    ids = o200k.encode(text)
    print(f"{text!r:26} -> {ids} {[o200k.decode([i]) for i in ids]}")
```

Expected output:

```text
sample     chars bytes |  r50k cl100k o200k
english       65    65 |    14     13    12
code          48    48 |    22     18    18
numbers       53    53 |    20     22    22
hindi         36    96 |    59     39    13
japanese      19    57 |    27     25    13
'Order #1234567 shipped'   -> [4861, 1069, 7633, 19354, 22, 29853] ['Order', ' #', '123', '456', '7', ' shipped']
' hello'                   -> [40617] [' hello']
'hello'                    -> [24912] ['hello']
'Hello'                    -> [13225] ['Hello']
' HELLO'                   -> [58527, 2699] [' HEL', 'LO']
```

Four lessons follow, each with a production consequence:

1. **English and code compress well.** The 65-character English sentence is 12 tokens, about 5
   characters per token.
2. **Non-Latin scripts depend heavily on the vocabulary.** The Hindi sentence takes 59 tokens under
   `r50k_base`, more tokens than it has characters, but only 13 under `o200k_base`, a 4.5× reduction.
   Petrov et al. (2023) measured such disparities systematically: for the same content, some
   languages need several times more tokens than English. That means higher cost, higher latency and
   less usable context for those users. When you estimate costs for a multilingual product, measure
   each language with the target model's tokenizer.
3. **Numbers split into chunks.** Recent OpenAI encodings split digit runs into groups of at most
   three (`'123'`, `'456'`, `'7'`), so the model never sees a long number as a unit. This is one
   reason LLM arithmetic is unreliable. Route arithmetic that matters to a tool such as a calculator
   or code execution (Chapter 9).
4. **Whitespace and case are part of the token.** `' hello'`, `'hello'` and `'Hello'` are three
   different IDs, and `' HELLO'` needs two. Stray trailing spaces and inconsistent formatting in a
   prompt change what the model sees.

The same mechanism explains a famous failure. Asked how many r's are in "strawberry", a model
receives `' strawberry'` as **one token** (ID 101830 in `o200k_base`). It never sees the letters and
must recall the spelling from training. Letter-level tasks (counting, reversing, spelling) are hard
for token-level models for this reason, not because the model "cannot count".

> [!IMPORTANT]
> **Interview focus:** Expect "Why is our Hindi (or Japanese, or Arabic) traffic so expensive?",
> "Why does the model get letter-counting wrong?" and "How would you estimate the monthly cost of this
> feature?" All three are tokenizer questions. Answer with measured tokens-per-request for each
> language and route, multiplied by traffic and the provider's per-token prices for input and output
> separately.

### Counting tokens in production

**OpenAI models.** Use `tiktoken` with the encoding the model uses. `tiktoken.encoding_for_model`
knows the models that existed when your installed version was released and raises a `KeyError` for
newer names. Check OpenAI's documentation for the encoding of a new model rather than guessing.

```python
from functools import lru_cache

import tiktoken


@lru_cache(maxsize=16)
def encoding_for(model: str, fallback: str = "o200k_base") -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:                       # a model newer than this tiktoken release
        return tiktoken.get_encoding(fallback)


def count_openai_tokens(text: str, model: str) -> int:
    # disallowed_special=() encodes strings like "<|endoftext|>" as ordinary text instead of raising
    return len(encoding_for(model).encode(text, disallowed_special=()))


def fits_budget(prompt: str, model: str, context_window: int, max_output_tokens: int) -> bool:
    return count_openai_tokens(prompt, model) + max_output_tokens <= context_window
```

The `disallowed_special=()` argument deserves attention. By default `tiktoken` raises a `ValueError`
if the text contains the *string* of a special token such as `<|endoftext|>`. Passing an empty tuple
encodes such strings as ordinary characters. The underlying principle is a security one: **user
content must never be able to inject control tokens**. If you serve open-weight models yourself
(Chapter 11), make sure your serving stack tokenizes user text without interpreting special-token
strings.

**Anthropic models.** Claude's tokenizer is not published. Use the token-counting endpoint, which
accepts the same `messages`, `system` and `tools` arguments as a real request:

```python
import os

import anthropic

client = anthropic.Anthropic()                    # reads ANTHROPIC_API_KEY or your `ant auth login` session
count = client.messages.count_tokens(
    model=os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5"),
    system="You are a concise assistant.",
    messages=[{"role": "user", "content": "Summarize our refund policy in two sentences."}],
)
print(count.input_tokens)
```

**Open-weight models.** Use the model's own Hugging Face tokenizer, *including its chat template*.
Role markers and special tokens add overhead to every message, and
`tokenizer.apply_chat_template(messages, tokenize=True)` counts exactly what the model will see.
Chapter 3 (§3.4) and Chapter 4 (§4.2) cover chat templates in detail.

**The source of truth is the API response.** Every provider returns a `usage` object with the
input and output tokens it actually billed. Log it on every call (Chapter 11, §11.17–11.18). Your own
counts are for *planning*, such as budget checks and truncation decisions. Billing reconciliation
should use `usage`.

### Glitch tokens and tokenizer–model mismatch *(ADVANCED)*

A tokenizer is trained on one corpus and the model on another. A string frequent in the first but
nearly absent from the second becomes a token whose embedding is barely trained. In 2023 researchers
found that prompting GPT-2- and GPT-3-era models with such tokens, the best-known being
`" SolidGoldMagikarp"`, produced bizarre outputs. Land and Bartolo (2024) later built methods to
detect under-trained tokens automatically across many open models. The practical lesson: always use
the exact tokenizer shipped with a model, and treat custom tokens added during fine-tuning (Chapter 8)
as untrained until enough data has updated their embeddings.

### Common mistakes

- Estimating tokens as "characters divided by 4" for every language. That rule predicts about 5 tokens
  for the Japanese sentence above; the real count is 13 under `o200k_base` and 27 under `r50k_base`.
- Budgeting a Claude prompt with an OpenAI tokenizer, or the reverse.
- Forgetting the overhead of chat templates, system prompts and tool definitions. Tool schemas can
  add hundreds of tokens to every request.
- Truncating text by characters, which can split a multi-byte character, a word or a JSON structure.
  Truncate by tokens, then decode.
- Letting user text be interpreted as special tokens when serving open-weight models.

### Production considerations

- Log `usage` from every response. It drives cost dashboards, per-tenant quotas and anomaly alerts.
- Cache token counts for static prompt parts (system prompts, tool schemas, few-shot examples).
- Hugging Face *fast* tokenizers can return character offsets for every token
  (`return_offsets_mapping=True`). Use them to map tokens back to source spans, for example to
  highlight cited passages or to chunk documents by token count without splitting characters
  (Chapter 6, §6.6).
- Re-measure token counts when you switch model versions. Tokenizers change between generations, as
  the table above shows.

---

## 2.4 Static Word Embeddings: Word2Vec, GloVe and FastText

Chapter 1 (§1.9) introduced embeddings and the distributional hypothesis, the idea that words in
similar contexts have similar meanings. This section covers the three algorithms that made dense
word vectors practical. You will not deploy them in a RAG system, but they are the conceptual
ancestors of every embedding model in Chapter 5, their failure modes still apply, and they come up
in interviews.

### Word2Vec: prediction as a training signal

Mikolov et al. (2013) proposed two shallow models. **CBOW** predicts a centre word from the average
of its context words. **Skip-gram** predicts each context word from the centre word. Each word has
two vectors: an *input* vector $\mathbf{v}$, used when it is the centre word, and an *output* vector
$\mathbf{u}$, used when it is a context word.

A full softmax over a 100,000-word vocabulary for every training pair is expensive. **Skip-gram with
negative sampling (SGNS)** replaces it with a binary task: distinguish the real context word $o$ from
$K$ "negative" words $n_1, \dots, n_K$ drawn at random:

$$
\mathcal{L} = -\log \sigma\left(\mathbf{u}_o^\top \mathbf{v}_c\right) - \sum_{k=1}^{K} \log \sigma\left(-\mathbf{u}_{n_k}^\top \mathbf{v}_c\right)
$$

The first term pulls the centre vector $\mathbf{v}_c$ towards its true context word. The second
pushes it away from the negatives. Negatives are sampled from the unigram distribution raised to the
power $3/4$, which samples rare words a little more often than their raw frequency. Very frequent
words such as "the" are also *subsampled*, or randomly dropped, because they carry little
information.

```mermaid
flowchart LR
    C["Centre word<br/>'king'"] --> V["Input table lookup<br/>v_c"]
    O["True context word<br/>'crown'"] --> U["Output table lookup<br/>u_o"]
    N["K sampled negatives<br/>'carrot', 'ocean', ..."] --> UN["Output table lookup<br/>u_n1 ... u_nK"]
    V --> D1["σ(u_o · v_c)<br/>push towards 1"]
    U --> D1
    V --> D2["σ(−u_nk · v_c)<br/>push towards 1"]
    UN --> D2
    D1 --> L["Loss = −log of both terms<br/>backpropagate into both tables"]
    D2 --> L
```

*Figure 2.4 — Skip-gram with negative sampling. One true pair and $K$ random pairs per update; this
contrastive structure reappears in InfoNCE (§1.9), embedding-model training (§5.1) and CLIP (§10.1).*

Figure 2.4 shows why SGNS is cheap: each update touches $K+2$ vectors rather than the whole
vocabulary. The structure, *pull the positive closer and push the negatives away*, is the same one
you met in InfoNCE (§1.9) and will meet again in sentence-embedding training (§5.1) and CLIP (§10.1).
Levy and Goldberg (2014) showed that SGNS implicitly factorizes a shifted pointwise-mutual-information
(PMI) matrix of word–context co-occurrences, which links it to the count-based method below.

### GloVe: factorizing global co-occurrence

GloVe (Pennington, Socher and Manning, 2014) makes that connection explicit. It first counts how
often each word $j$ appears in the context of each word $i$ across the whole corpus, giving $X_{ij}$.
It then fits vectors whose dot products predict the logarithm of those counts:

$$
J = \sum_{i,j} f(X_{ij}) \left( \mathbf{w}_i^\top \tilde{\mathbf{w}}_j + b_i + \tilde{b}_j - \log X_{ij} \right)^2
$$

The weighting function $f$ caps the influence of very frequent pairs and ignores pairs that never
co-occur. Pretrained GloVe vectors trained on Wikipedia and web text were the default NLP features of
the late 2010s.

### FastText: vectors from character n-grams

FastText (Bojanowski et al., 2017) represents a word as the **sum of its character n-gram vectors**,
with boundary markers. With 3-grams, "where" becomes `<wh`, `whe`, `her`, `ere`, `re>`, plus the whole
word `<where>`. Two consequences follow. FastText can build a vector for a word it never saw
(misspellings, rare inflections), and morphologically related words share parameters. Both help in
morphologically rich languages and with noisy text.

### Experiment: embeddings learned from Shakespeare

The script below trains Word2Vec and FastText with `gensim` on the 1 MB *Tiny Shakespeare* corpus,
the same file the mini-GPT in §2.14 uses. It takes well under a minute on a laptop.

```python
"""w2v_demo.py — usage: python w2v_demo.py tinyshakespeare.txt"""
import re
import sys

from gensim.models import FastText, Word2Vec

text = open(sys.argv[1], encoding="utf-8").read().lower()
sentences = [re.findall(r"[a-z']+", line) for line in text.splitlines()]
sentences = [s for s in sentences if len(s) > 2]
print("sentences", len(sentences), "tokens", sum(map(len, sentences)))

w2v = Word2Vec(sentences, vector_size=100, window=5, min_count=5, sg=1, negative=10,
               epochs=20, workers=1, seed=42)
print("vocab", len(w2v.wv), "vector", w2v.wv["king"].shape)
for w in ("king", "night", "love", "sword"):
    print(f"{w:6}", [(n, round(s, 2)) for n, s in w2v.wv.most_similar(w, topn=5)])
print("sim(king, queen) =", round(float(w2v.wv.similarity("king", "queen")), 3),
      " sim(king, sword) =", round(float(w2v.wv.similarity("king", "sword")), 3))
try:
    w2v.wv["kingdomes"]
except KeyError as e:
    print("Word2Vec OOV:", e)

ft = FastText(sentences, vector_size=100, window=5, min_count=5, sg=1, epochs=10, workers=1, seed=42,
              min_n=3, max_n=5)
print("FastText OOV 'kingdomes' ->", [(n, round(s, 2)) for n, s in ft.wv.most_similar("kingdomes", topn=3)])
```

Expected output (run with `PYTHONHASHSEED=0`; exact neighbours vary with the seed and library
version, but the patterns below are stable):

```text
sentences 25614 tokens 195198
vocab 3250 vector (100,)
king   [('xi', 0.67), ('ii', 0.65), ('lewis', 0.64), ('iv', 0.62), ('vi', 0.61)]
night  [('repose', 0.58), ('storms', 0.58), ('captain', 0.56), ('garden', 0.55), ('day', 0.53)]
love   [('hate', 0.58), ('modesty', 0.54), ('obedience', 0.52), ('prosperity', 0.51), ("heart's", 0.5)]
sword  [('asking', 0.62), ('iron', 0.61), ('ring', 0.61), ('dagger', 0.61), ('gown', 0.6)]
sim(king, queen) = 0.49  sim(king, sword) = 0.313
Word2Vec OOV: "Key 'kingdomes' not present"
FastText OOV 'kingdomes' -> [('cracking', 0.92), ('according', 0.91), ('kingdom', 0.91)]
```

These results are more instructive than a cherry-picked demo:

- **Embeddings learn the data's co-occurrence structure, including its artifacts.** The nearest
  neighbours of "king" are regnal numerals and "lewis", because the corpus is full of speaker labels
  such as `KING LEWIS XI:` and `KING HENRY VI:`. A RAG index has the same problem when every chunk
  carries the same header, footer or navigation text: the boilerplate pulls unrelated chunks together.
  Chapter 6 (§6.5) strips it before embedding.
- **Similar context is not similar meaning.** "love" and "hate" are close because they occur in the
  same frames ("I ___ thee"). Retrieval inherits this: an embedding search for "laptops without
  touchscreens" can rank touchscreen laptops highly. Negation and antonymy are known weaknesses of
  embedding similarity, which is one reason hybrid search and cross-encoder reranking exist (§5.5–5.6).
- **Some semantic structure still emerges** from only 195k tokens: sim(king, queen) = 0.49 against
  sim(king, sword) = 0.31.
- **Out-of-vocabulary handling differs.** Word2Vec has no vector for the misspelling "kingdomes".
  FastText builds one from character n-grams and finds "kingdom", but also "cracking" and
  "according", which merely share fragments such as `kin` and `ing`. Subword vectors capture surface
  form, not meaning.

### Limitations that motivated contextual models

1. **One vector per word type.** "bank" has the same vector next to "river" and next to "loan".
   Section 2.12 shows how transformers fix this.
2. **No composition or word order.** Averaging word vectors gives "dog bites man" and "man bites
   dog" the same sentence vector.
3. **Bias.** Embeddings absorb social stereotypes from their corpora (Bolukbasi et al., 2016;
   Caliskan et al., 2017). LLMs inherit the same problem at greater scale, which is part of why
   evaluation (Chapter 12) includes fairness checks.
4. **Analogies are weaker than their reputation.** "king − man + woman ≈ queen" works on large
   corpora, but the standard evaluation excludes the input words from the candidate answers, which
   flatters the method. Nissim, van Noord and van der Goot (2020) discuss how this inflated
   conclusions, including about bias.

Static embeddings still have niche uses: very small models for edge devices, features for classical
ML, and baselines. For semantic search in this course you will use transformer sentence encoders
(Chapter 5).

> [!IMPORTANT]
> **Interview focus:** "What is the difference between Word2Vec embeddings and the embeddings from a
> modern embedding model?" Static versus contextual (one vector per word type versus one per token in
> context), word-level versus sentence-level, and a shallow log-bilinear model versus a deep
> transformer trained contrastively on sentence pairs. Mention negative sampling as the shared
> contrastive idea.

---

## 2.5 Recurrent Networks: RNN, LSTM and GRU

Recurrent networks dominated NLP from about 2014 to 2018. They matter today for three reasons. They
explain *why* attention was invented. Their vanishing-gradient problem is a classic interview topic.
And their central idea, a fixed-size state updated once per token, is returning in linear-time
architectures (§2.1).

### The vanilla RNN

An RNN reads one token vector $\mathbf{x}_t$ at a time and updates a hidden state $\mathbf{h}_t$
that summarizes everything seen so far:

$$
\mathbf{h}_t = \tanh\left(W_{xh}\,\mathbf{x}_t + W_{hh}\,\mathbf{h}_{t-1} + \mathbf{b}\right)
$$

The same weights are used at every time step, which is the recurrent network's form of weight
sharing. To train it, the network is *unrolled* across time and backpropagation runs through the
unrolled graph. This is **backpropagation through time (BPTT)**.

```mermaid
flowchart LR
    h0["h₀"] --> C1["RNN cell"]
    x1["x₁"] --> C1
    C1 -- "h₁" --> C2["RNN cell"]
    x2["x₂"] --> C2
    C2 -- "h₂" --> C3["RNN cell"]
    x3["x₃"] --> C3
    C3 -- "h₃" --> C4["RNN cell"]
    x4["x₄"] --> C4
    C4 -- "h₄" --> Y["output / loss"]
```

*Figure 2.5 — An RNN unrolled over four steps. Every cell is the same module with the same weights;
the hidden state is the only channel through which $x_1$ can influence the output.*

Figure 2.5 makes the bottleneck visible: everything the network knows about $x_1$ by step 4 must fit
in $\mathbf{h}_4$, and the gradient from the loss back to $x_1$ must pass through every cell in turn.

### Why gradients vanish

By the chain rule (§1.4), the gradient reaching step 1 from a loss at step $T$ contains a product of
Jacobians:

$$
\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_1} = \prod_{t=2}^{T} \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}
= \prod_{t=2}^{T} \operatorname{diag}\left(1 - \mathbf{h}_t^2\right) W_{hh}
$$

If the factors are typically smaller than one in norm, the product shrinks exponentially with $T$:
the gradient **vanishes**, and the network cannot learn long-range dependencies. If they are larger
than one, it **explodes**. Gradient clipping (§1.8) fixes explosion. Vanishing needs an
architectural fix. You can measure the effect directly:

```python
import torch
import torch.nn as nn


def grad_to_first_input(cls, T: int, hidden: int = 32, trials: int = 20) -> float:
    norms = []
    for seed in range(trials):
        torch.manual_seed(seed)
        m = cls(input_size=hidden, hidden_size=hidden, batch_first=True)
        x = torch.randn(1, T, hidden, requires_grad=True)
        out, _ = m(x)
        out[0, -1].sum().backward()                   # the loss depends only on the LAST step
        norms.append(x.grad[0, 0].norm().item())      # gradient that reaches the FIRST step
    return sum(norms) / len(norms)


for T in (5, 20, 50, 100):
    print(f"T={T:3d}  ||dL/dx_1||  RNN={grad_to_first_input(nn.RNN, T):.2e}  LSTM={grad_to_first_input(nn.LSTM, T):.2e}"
          f"  GRU={grad_to_first_input(nn.GRU, T):.2e}")
```

Expected output:

```text
T=  5  ||dL/dx_1||  RNN=1.16e-01  LSTM=7.06e-02  GRU=1.34e-01
T= 20  ||dL/dx_1||  RNN=1.40e-06  LSTM=4.55e-05  GRU=9.46e-05
T= 50  ||dL/dx_1||  RNN=1.75e-15  LSTM=2.45e-11  GRU=4.72e-11
T=100  ||dL/dx_1||  RNN=0.00e+00  LSTM=1.82e-21  GRU=3.65e-20
```

For the vanilla RNN, the first token's influence on the gradient falls by about five orders of
magnitude between 5 and 20 steps and underflows to exactly zero by 100. The gated cells decay more
slowly, but at their default initialization they still decay. The next subsection shows the fix.

### LSTM: an additive memory path

The **long short-term memory** cell (Hochreiter and Schmidhuber, 1997) adds a separate **cell state**
$\mathbf{c}_t$ controlled by three gates, each a sigmoid that outputs values between 0 and 1:

$$
\begin{aligned}
\mathbf{f}_t &= \sigma(W_f[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f) && \text{forget gate: how much old memory to keep}\\
\mathbf{i}_t &= \sigma(W_i[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i) && \text{input gate: how much new content to write}\\
\mathbf{g}_t &= \tanh(W_g[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_g) && \text{candidate content}\\
\mathbf{o}_t &= \sigma(W_o[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o) && \text{output gate: how much memory to expose}\\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t\\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}
$$

The key line is the cell update. It is **additive**, and its derivative with respect to
$\mathbf{c}_{t-1}$ is just $\mathbf{f}_t$. When the forget gate stays near 1, gradients flow
backwards through the cell state almost unchanged. This is the same idea as the residual connection
in transformers (§1.10): an identity-like path that the gradient can travel without being
repeatedly squashed.

At initialization the forget gate sits near $\sigma(0) = 0.5$, which halves the memory at every step.
A standard trick (Gers et al., 2000; Jozefowicz et al., 2015) initializes the forget-gate bias to a
positive value so the cell *starts* by remembering:

```python
import torch
import torch.nn as nn


def grad_first(T: int, forget_bias: float, hidden: int = 32, trials: int = 20) -> float:
    norms = []
    for seed in range(trials):
        torch.manual_seed(seed)
        m = nn.LSTM(hidden, hidden, batch_first=True)
        with torch.no_grad():                         # PyTorch gate order: input, forget, cell, output
            m.bias_ih_l0[hidden:2 * hidden].fill_(forget_bias / 2)
            m.bias_hh_l0[hidden:2 * hidden].fill_(forget_bias / 2)
        x = torch.randn(1, T, hidden, requires_grad=True)
        out, _ = m(x)
        out[0, -1].sum().backward()
        norms.append(x.grad[0, 0].norm().item())
    return sum(norms) / len(norms)


for T in (20, 50, 100):
    print(f"T={T:3d} " + "  ".join(f"forget_bias={fb}: {grad_first(T, fb):.2e}" for fb in (0.0, 1.0, 3.0)))
```

Expected output:

```text
T= 20 forget_bias=0.0: 3.33e-05  forget_bias=1.0: 7.68e-03  forget_bias=3.0: 3.84e-01
T= 50 forget_bias=0.0: 1.89e-11  forget_bias=1.0: 2.45e-05  forget_bias=3.0: 2.54e-01
T=100 forget_bias=0.0: 4.67e-22  forget_bias=1.0: 1.05e-09  forget_bias=3.0: 1.96e-01
```

With a forget bias of 3 ($\sigma(3) \approx 0.95$), the gradient from 100 steps away is still about
0.2, essentially undiminished. This is the LSTM's "constant error carousel" at work. PyTorch stores
two bias vectors per layer (`bias_ih` and `bias_hh`), which is why the code splits the value between
them.

### GRU: a lighter gated cell

The **gated recurrent unit** (Cho et al., 2014) merges the cell and hidden state and uses two gates:
an update gate $\mathbf{z}_t$ that interpolates between the old state and a candidate, and a reset
gate $\mathbf{r}_t$ that controls how much of the old state feeds the candidate:

$$
\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t,
\qquad
\tilde{\mathbf{h}}_t = \tanh\left(W[\mathbf{r}_t \odot \mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}\right)
$$

GRUs have fewer parameters than LSTMs and often perform similarly. Neither consistently dominates.

### Shapes and parameters in PyTorch

```python
import torch
import torch.nn as nn


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


x = torch.randn(4, 10, 8)                             # (batch, time, features)
for cls in (nn.RNN, nn.LSTM, nn.GRU):
    m = cls(input_size=8, hidden_size=16, num_layers=2, batch_first=True)
    out, state = m(x)
    if isinstance(state, tuple):                      # the LSTM returns (h_n, c_n)
        print(f"{cls.__name__:4} out {tuple(out.shape)} h_n {tuple(state[0].shape)} c_n {tuple(state[1].shape)} params {n_params(m)}")
    else:
        print(f"{cls.__name__:4} out {tuple(out.shape)} h_n {tuple(state.shape)} params {n_params(m)}")
```

Expected output:

```text
RNN  out (4, 10, 16) h_n (2, 4, 16) params 960
LSTM out (4, 10, 16) h_n (2, 4, 16) c_n (2, 4, 16) params 3840
GRU  out (4, 10, 16) h_n (2, 4, 16) params 2880
```

- `out` holds the top layer's hidden state at every time step, `(batch, time, hidden)`. Use it for
  per-token tasks such as tagging, or as the "memory" for attention (§2.6).
- `h_n` holds the *final* hidden state of every layer, `(num_layers, batch, hidden)`. Note that the
  layer dimension comes first, even with `batch_first=True`, a frequent source of shape bugs.
- Parameters: one RNN layer has $H(D + H) + 2H$ parameters (input weights, recurrent weights, and
  PyTorch's two bias vectors). Layer 1 has $16 \times (8 + 16) + 32 = 416$ and layer 2 has
  $16 \times (16 + 16) + 32 = 544$, for 960 in total. The LSTM has four sets of gate weights (exactly
  4×) and the GRU three (exactly 3×).

### Why recurrence lost, and what survived

Recurrent networks process tokens strictly in sequence, so training cannot be parallelized across
the time dimension, and information between distant tokens travels a long path. Transformers removed
both limits. What survived is the idea of a compact, constant-size state. It is attractive for
*inference*, where a transformer's KV cache grows with every token (§3.9). State-space models and
other linear-time layers are, in effect, recurrent networks designed to train in parallel.

---

## 2.6 Sequence-to-Sequence Models and the Birth of Attention

### The encoder–decoder bottleneck

Machine translation maps a variable-length input sequence to a variable-length output sequence.
The **sequence-to-sequence** (seq2seq) design (Sutskever, Vinyals and Le, 2014; Cho et al., 2014)
uses two RNNs. An *encoder* reads the source sentence into a final hidden state, and a *decoder*
generates the target sentence one token at a time, starting from that state.

The flaw is that the entire source sentence must be compressed into one fixed-size vector.
Translation quality dropped sharply on long sentences, exactly as the vanishing-gradient analysis
predicts.

### Additive (Bahdanau) attention

Bahdanau, Cho and Bengio (2014) let the decoder look back at *all* encoder states at every step. At
decoder step $t$, it scores each encoder state $\mathbf{h}_s$ against its own state $\mathbf{s}_{t}$,
normalizes the scores with softmax, and takes a weighted average, the **context vector**:

$$
e_{t,s} = \mathbf{v}^\top \tanh\left(W_{\text{enc}}\,\mathbf{h}_s + W_{\text{dec}}\,\mathbf{s}_{t}\right),
\qquad
\alpha_{t,s} = \operatorname{softmax}_s(e_{t,s}),
\qquad
\mathbf{c}_t = \sum_s \alpha_{t,s}\,\mathbf{h}_s
$$

```mermaid
flowchart TB
    subgraph ENC["Encoder states"]
        direction LR
        h1["h₁<br/>'Le'"] ~~~ h2["h₂<br/>'chat'"] ~~~ h3["h₃<br/>'dort'"]
    end
    S["Decoder state s_t<br/>(about to emit 'sleeps')"] --> SC["Score every h_s against s_t<br/>e_t,s = vᵀ tanh(W_enc h_s + W_dec s_t)"]
    ENC --> SC
    SC --> SM["Softmax over source positions<br/>α = [0.1, 0.2, 0.7]"]
    SM --> CV["Context c_t = Σ α_s h_s"]
    ENC --> CV
    CV --> OUT["Decoder predicts next token<br/>from s_t and c_t"]
    S --> OUT
```

*Figure 2.6 — Additive attention in a seq2seq translator. The weights shown are illustrative: when
emitting "sleeps", the decoder attends mostly to "dort".*

Figure 2.6 shows the step that changed NLP. The decoder no longer depends on a single summary
vector; it retrieves what it needs from the source at each step. The attention weights also turned
out to be interpretable as soft word alignments between the languages. Luong, Pham and Manning
(2015) simplified the scoring function to a dot product, $e_{t,s} = \mathbf{s}_t^\top W \mathbf{h}_s$,
which is cheaper and is the direct ancestor of transformer attention.

```python
import torch
import torch.nn as nn


class AdditiveAttention(nn.Module):
    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_state, enc_states, src_mask):
        # dec_state (B, dec_dim); enc_states (B, S, enc_dim); src_mask (B, S), True = real token
        scores = self.v(torch.tanh(self.W_enc(enc_states) + self.W_dec(dec_state).unsqueeze(1))).squeeze(-1)  # (B, S)
        scores = scores.masked_fill(~src_mask, float("-inf"))          # padding can never be attended to
        weights = scores.softmax(dim=-1)                                # (B, S), each row sums to 1
        context = torch.bmm(weights.unsqueeze(1), enc_states).squeeze(1)  # (B, enc_dim)
        return context, weights


torch.manual_seed(0)
att = AdditiveAttention(enc_dim=16, dec_dim=12, attn_dim=10)
enc = torch.randn(2, 6, 16)                                             # 2 source sentences, 6 positions
dec = torch.randn(2, 12)
mask = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])             # sentence 2 has 2 padding positions
ctx, w = att(dec, enc, mask)
torch.set_printoptions(precision=3, sci_mode=False)
print("context", tuple(ctx.shape), "weights", tuple(w.shape))
print(w.detach())
```

Expected output:

```text
context (2, 16) weights (2, 6)
tensor([[0.132, 0.164, 0.209, 0.161, 0.176, 0.158],
        [0.259, 0.267, 0.206, 0.268, 0.000, 0.000]])
```

The second row shows **padding masking**. Batches contain sequences of different lengths padded to a
common length, and the mask sets the scores of padding positions to $-\infty$ *before* the softmax, so
they receive exactly zero weight. Every attention implementation in this course follows this pattern.

### Training and decoding seq2seq models

- **Teacher forcing.** During training, the decoder receives the *true* previous target token rather
  than its own prediction, which makes training stable and parallelizable for transformers (§2.9).
  The cost is **exposure bias**: at inference the model consumes its own outputs, including its own
  mistakes, which it never saw during training.
- **Decoding.** Greedy decoding picks the most probable token at each step. **Beam search** keeps the
  $k$ best partial sequences and was standard for translation. Chapter 3 (§3.6) covers decoding for
  LLMs, where sampling usually replaces beam search for open-ended generation.

> [!NOTE]
> Every modern LLM still uses teacher forcing. Pretraining on next-token prediction feeds the model
> the true prefix at every position, which is what lets a transformer compute the loss for all
> positions of a sequence in one parallel forward pass.

---

## 2.7 Self-Attention: The Core Operation

Bahdanau attention lets a decoder attend to an encoder. **Self-attention** lets every token in a
sequence attend to every other token *in the same sequence*. Vaswani et al. (2017) showed that a
network built almost entirely from self-attention, with no recurrence at all, outperformed recurrent
models while training far faster. The paper's title was *Attention Is All You Need*.

### Queries, keys and values

For backend engineers, the best analogy is a **soft key–value lookup**. Each token produces three
vectors from its embedding through learned linear projections:

- a **query** $\mathbf{q}$: what this token is looking for;
- a **key** $\mathbf{k}$: what this token offers to others, used for matching;
- a **value** $\mathbf{v}$: the content this token hands over if it is selected.

A hash-map lookup returns the one value whose key equals the query. Attention compares the query with
*every* key, turns the similarity scores into weights with softmax, and returns the **weighted
average** of all the values. Because every step is differentiable, the model can learn what to look
for, what to advertise and what to hand over.

Stacking the vectors for all $T$ tokens as rows of $Q$, $K$ and $V$ gives the whole computation:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
$$

with $Q, K \in \mathbb{R}^{T \times d_k}$, $V \in \mathbb{R}^{T \times d_v}$, and a mask $M$ whose
entries are 0 for allowed positions and $-\infty$ for forbidden ones.

```mermaid
flowchart TB
    X["Token vectors X<br/>(T × d_model)"] --> PQ["Q = X W_Q<br/>(T × d_k)"]
    X --> PK["K = X W_K<br/>(T × d_k)"]
    X --> PV["V = X W_V<br/>(T × d_v)"]
    PQ --> MM1["Scores = Q Kᵀ<br/>(T × T)"]
    PK --> MM1
    MM1 --> SC["Scale by 1/√d_k"]
    SC --> MK["Add mask M<br/>(−∞ on future positions)"]
    MK --> SM["Softmax along each row<br/>(T × T weights, rows sum to 1)"]
    SM --> MM2["Output = weights × V<br/>(T × d_v)"]
    PV --> MM2
```

*Figure 2.7 — Scaled dot-product attention. The $T \times T$ score matrix is where the quadratic cost
lives.*

Each row of the $T \times T$ score matrix in Figure 2.7 answers one question: *how relevant is every
token to this token?* After masking and softmax, row $i$ is a probability distribution over the
tokens that token $i$ may see, and output row $i$ is the corresponding mixture of value vectors.

### Simple implementation, verified

```python
import numpy as np
import torch
import torch.nn.functional as F

np.set_printoptions(precision=3, suppress=True)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)                  # numerical stability (§1.3)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, causal=False):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)            # (T, T)
    if causal:
        T = scores.shape[-1]
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)        # True above the diagonal = the future
        scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores, axis=-1)                         # each row sums to 1
    return weights @ V, weights


rng = np.random.default_rng(0)
T, d_model, d_k = 4, 8, 4
X = rng.normal(size=(T, d_model))                              # 4 tokens, width 8
W_q, W_k, W_v = (rng.normal(size=(d_model, d_k)) / np.sqrt(d_model) for _ in range(3))
Q, K, V = X @ W_q, X @ W_k, X @ W_v
out, w = attention(Q, K, V, causal=True)
print("causal weights:\n", w)
print("out shape", out.shape)

ref = F.scaled_dot_product_attention(torch.tensor(Q)[None], torch.tensor(K)[None], torch.tensor(V)[None],
                                     is_causal=True)[0]
print("max |numpy - torch SDPA| =", float(np.abs(out - ref.numpy()).max()))
```

Expected output:

```text
causal weights:
 [[1.    0.    0.    0.   ]
 [0.607 0.393 0.    0.   ]
 [0.482 0.161 0.358 0.   ]
 [0.19  0.27  0.236 0.305]]
out shape (4, 4)
max |numpy - torch SDPA| = 5.551115123125783e-17
```

**Line by line.**

- `Q @ K.swapaxes(-1, -2)` computes all $T^2$ query–key dot products in one matrix multiplication.
  Using `swapaxes(-1, -2)` rather than `.T` keeps the function correct when batch and head
  dimensions are added in front.
- `np.triu(..., k=1)` builds the **causal mask**: entry $(i, j)$ is masked when $j > i$, so token $i$
  can only see itself and earlier tokens. This is what lets a decoder be trained on next-token
  prediction without seeing the answer.
- The mask is applied **before** the softmax. Setting a score to $-\infty$ makes its weight exactly 0
  while the remaining weights still sum to 1.
- The printed weight matrix is lower-triangular, and its first row is `[1, 0, 0, 0]`: the first token
  can only attend to itself.
- The comparison with `torch.nn.functional.scaled_dot_product_attention` (SDPA) agrees to $10^{-16}$,
  floating-point round-off. In production you always call SDPA or an equivalent fused kernel; on a
  GPU it dispatches to FlashAttention-style implementations that never materialize the $T \times T$
  matrix (§3.11).

### Why divide by $\sqrt{d_k}$?

If the components of $\mathbf{q}$ and $\mathbf{k}$ are independent with zero mean and unit variance,
their dot product is a sum of $d_k$ such products and has variance $d_k$. Large score variance pushes
the softmax into saturation (§1.3): almost all the weight lands on one key, and the gradient
through the other weights all but disappears. Dividing by $\sqrt{d_k}$ restores unit variance. It
is, in effect, a fixed softmax temperature.

```python
g = np.random.default_rng(1)
for d in (16, 64, 256, 1024):
    q = g.normal(size=(20000, d)); k = g.normal(size=(20000, d))
    dots = (q * k).sum(-1)
    # softmax over 32 random keys: how peaked is the distribution?
    qq = g.normal(size=(2000, d)); kk = g.normal(size=(2000, 32, d))
    s = np.einsum("nd,nkd->nk", qq, kk)
    raw_max = softmax(s).max(-1).mean(); scaled_max = softmax(s / np.sqrt(d)).max(-1).mean()
    print(f"d={d:5d} var(q.k)={dots.var():8.1f} var(q.k/sqrt d)={(dots/np.sqrt(d)).var():5.2f} "
          f"mean max-weight raw={raw_max:.3f} scaled={scaled_max:.3f}")
```

Expected output (this continues the previous script and reuses its `softmax`):

```text
d=   16 var(q.k)=    15.9 var(q.k/sqrt d)= 1.00 mean max-weight raw=0.636 scaled=0.163
d=   64 var(q.k)=    63.2 var(q.k/sqrt d)= 0.99 mean max-weight raw=0.823 scaled=0.166
d=  256 var(q.k)=   255.6 var(q.k/sqrt d)= 1.00 mean max-weight raw=0.912 scaled=0.166
d= 1024 var(q.k)=  1033.3 var(q.k/sqrt d)= 1.01 mean max-weight raw=0.953 scaled=0.161
```

Without scaling, the variance tracks $d$ exactly, and with 1,024 dimensions the largest of 32 weights
averages 0.95: attention is nearly one-hot from the very first step of training. With scaling, the
variance stays at 1 and the distribution stays soft (a uniform distribution over 32 keys would give
0.031) whatever the head dimension.

### Self-attention ignores order

Self-attention treats its input as a **set**. Permute the input tokens and the outputs are permuted
in exactly the same way, with no other change:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(1, 5, 8)
attn = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
perm = torch.tensor([3, 0, 4, 1, 2])
y, _ = attn(x, x, x)
y_perm, _ = attn(x[:, perm], x[:, perm], x[:, perm])
print("attention(PX) == P attention(X):", torch.allclose(y_perm, y[:, perm], atol=1e-6))
```

Expected output:

```text
attention(PX) == P attention(X): True
```

This property is called **permutation equivariance**. Without extra information, "dog bites man"
and "man bites dog" would produce the same set of output vectors. Section 2.10 shows how position
information is injected. (The causal mask breaks the symmetry only partially, so decoders also need
explicit positions.)

### The quadratic cost

The score matrix has $T^2$ entries per head. Materialized naively in FP16 for 32 heads, one layer and
one sequence:

```python
for T in (2048, 8192, 32768, 131072):
    gb = T * T * 32 * 2 / 1e9            # T x T scores, 32 heads, 2 bytes (fp16), one layer, one sequence
    print(f"T={T:6d}: naive score matrix per layer = {gb:9.2f} GB")
```

Expected output:

```text
T=  2048: naive score matrix per layer =      0.27 GB
T=  8192: naive score matrix per layer =      4.29 GB
T= 32768: naive score matrix per layer =     68.72 GB
T=131072: naive score matrix per layer =   1099.51 GB
```

A 128k-token context would need more than a terabyte for the scores of a single layer. Long-context
models are only possible because fused kernels such as FlashAttention (Dao et al., 2022) compute
attention in tiles that fit in fast on-chip memory and never store the full matrix. Compute is still
quadratic, but memory becomes linear in $T$. Chapter 3 (§3.11) covers these kernels and the KV cache.

### Common mistakes

- **Masking after the softmax.** Zeroing weights after normalization leaves rows that no longer sum
  to 1. Always add $-\infty$ (or a very large negative number) to the *scores*.
- **Softmax over the wrong axis.** Normalize over keys (the last axis), never over queries.
- **Fully masked rows.** If every position in a row is masked, softmax of all $-\infty$ is `NaN`.
  This happens with left-padded batches when a padding query attends to nothing. Make sure every
  query can see at least one key, or replace `NaN` outputs for padding positions.
- **Forgetting the scale factor**, or applying it twice when also using a library that scales internally.
- **Using `.T` on batched tensors.** On a 3-D or 4-D array it reverses *all* dimensions (and PyTorch
  deprecates it for such tensors). Use `swapaxes(-1, -2)` or `transpose(-2, -1)`.

---

## 2.8 Multi-Head Attention

### Why several heads

A single attention head computes one weighted average per token, so it can follow only one kind of
relationship at a time. **Multi-head attention** runs $h$ attention operations in parallel, each in its
own lower-dimensional subspace, and concatenates the results:

$$
\operatorname{MultiHead}(X) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O,
\qquad
\text{head}_i = \operatorname{Attention}(X W_Q^{(i)}, X W_K^{(i)}, X W_V^{(i)})
$$

Each head has width $d_k = d_{\text{model}} / h$, so the total cost is about the same as one
full-width head. Different heads learn different patterns: some attend to the previous token, some
to syntactically related words, some to earlier occurrences of the current token. One celebrated
circuit, the **induction head** (Olsson et al., 2022), combines two heads to implement "find where
this token appeared before and copy what came next". It is believed to underlie much of in-context
learning *(RESEARCH)*.

### Every shape, traced

```python
import math

import torch
import torch.nn as nn

torch.manual_seed(0)
B, T, C, h = 2, 5, 16, 4                      # batch, tokens, model width, heads
x = torch.randn(B, T, C)
q, k, v = nn.Linear(C, 3 * C)(x).split(C, dim=2)
print("q          ", tuple(q.shape))
q = q.view(B, T, h, C // h);       print("view       ", tuple(q.shape))
q = q.transpose(1, 2);             print("transpose  ", tuple(q.shape))
k = k.view(B, T, h, C // h).transpose(1, 2)
v = v.view(B, T, h, C // h).transpose(1, 2)
scores = q @ k.transpose(-2, -1) / math.sqrt(C // h); print("scores     ", tuple(scores.shape))
y = scores.softmax(dim=-1) @ v;    print("per-head   ", tuple(y.shape))
y = y.transpose(1, 2).contiguous().view(B, T, C); print("merged     ", tuple(y.shape))
```

Expected output:

```text
q           (2, 5, 16)
view        (2, 5, 4, 4)
transpose   (2, 4, 5, 4)
scores      (2, 4, 5, 5)
per-head    (2, 4, 5, 4)
merged      (2, 5, 16)
```

```mermaid
flowchart LR
    A["x<br/>(B, T, C)"] --> B["Fused QKV projection<br/>(B, T, 3C) → split"]
    B --> C["view into heads<br/>(B, T, h, C/h)"]
    C --> D["transpose<br/>(B, h, T, C/h)"]
    D --> E["scores per head<br/>(B, h, T, T)"]
    E --> F["softmax · V<br/>(B, h, T, C/h)"]
    F --> G["transpose + view<br/>(B, T, C)"]
    G --> H["output projection W_O<br/>(B, T, C)"]
```

*Figure 2.8 — Multi-head attention as tensor reshapes. No data is copied until the final
`contiguous()`; the heads are just a different view of the same projection.*

The trace in Figure 2.8 is worth memorizing because interviewers ask for it:

- **One fused projection.** Real implementations compute Q, K and V with one `Linear(C, 3C)` and
  split the result. One large matrix multiplication is faster than three small ones.
- **Heads are a reshape.** `view(B, T, h, C // h)` splits the channel dimension into `h` heads of
  width `C // h`. `transpose(1, 2)` moves heads next to the batch dimension, so the matrix
  multiplications treat `(B, h)` as batch dimensions and run every head in parallel.
- **The score tensor is `(B, h, T, T)`.** This is the memory hotspot from §2.7, now multiplied by
  batch size and head count.
- **`contiguous()` before `view`.** `transpose` returns a strided view, and `view` requires
  contiguous memory. Forgetting it raises a runtime error, and replacing `view` with `reshape`
  silently copies.
- **Parameters do not depend on $h$.** Q, K, V and output projections total $4C^2$ weights (plus
  biases) for any number of heads.

### Multi-query and grouped-query attention

At inference time, a decoder caches the keys and values of all previous tokens so they are not
recomputed for every new token (the **KV cache**, §3.9). With standard multi-head attention (MHA),
the cache stores one key and one value vector per head, per layer, per token. For long contexts and
large batches this cache, not the weights, dominates GPU memory.

- **Multi-query attention (MQA)** (Shazeer, 2019): all query heads share a *single* key head and value
  head. The cache shrinks by a factor of $h$, with some loss of quality.
- **Grouped-query attention (GQA)** (Ainslie et al., 2023): query heads are divided into $g$ groups,
  each sharing one key/value head. It interpolates between MHA ($g = h$) and MQA ($g = 1$), and
  recovers most of MHA's quality. Llama 3 8B, for example, uses 32 query heads and 8 key/value heads.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, T, n_q, n_kv, hd = 2, 6, 8, 2, 16          # 8 query heads share 2 key/value heads
q = torch.randn(B, n_q, T, hd)
k = torch.randn(B, n_kv, T, hd)
v = torch.randn(B, n_kv, T, hd)

group = n_q // n_kv                            # 4 query heads per KV head
manual = F.scaled_dot_product_attention(
    q, k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1), is_causal=True)
fused = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
print("output", tuple(fused.shape), "max difference", (manual - fused).abs().max().item())
print("cached K+V values per token per layer: MHA", 2 * n_q * hd, "| GQA", 2 * n_kv * hd, "| MQA", 2 * 1 * hd)
```

Expected output:

```text
output (2, 8, 6, 16) max difference 0.0
cached K+V values per token per layer: MHA 256 | GQA 64 | MQA 32
```

`repeat_interleave` makes the sharing explicit: key/value head 0 serves query heads 0–3 and head 1
serves query heads 4–7. PyTorch's `enable_gqa=True` does the same thing without materializing the
copies. Grouping four query heads per KV head cuts the cache by 4×, which translates directly into
longer contexts or larger batches on the same GPU. Chapter 3 (§3.3, §3.9) turns this into memory
arithmetic for real models.

> [!IMPORTANT]
> **Interview focus:** "What is GQA and why do modern LLMs use it?" It shares key/value heads across
> groups of query heads. That shrinks the KV cache, which is the binding memory constraint for
> long-context, high-batch inference, while losing far less quality than MQA. Be ready to compute the
> cache size: $2 \times \text{layers} \times n_{kv} \times d_{\text{head}} \times \text{bytes} \times \text{tokens}$.

---

## 2.9 The Transformer Architecture

### The original encoder–decoder transformer

Vaswani et al. (2017) built a translation model from two stacks. The **encoder** applies
bidirectional self-attention to the source sentence. The **decoder** applies *causal* self-attention
to the target prefix, then **cross-attention** in which its queries attend to the encoder's outputs,
the transformer form of Bahdanau attention (§2.6). The base model used $d_{\text{model}} = 512$, 6
encoder and 6 decoder layers, 8 heads, a feed-forward width of 2,048 and about 65 million parameters.

```mermaid
flowchart TB
    subgraph D["Decoder × 6"]
        direction TB
        DI["Target embeddings + positions<br/>(shifted right)"] --> DSA["Masked multi-head self-attention<br/>(causal)"]
        DSA --> DAN1["Add & LayerNorm"]
        DAN1 --> DCA["Cross-attention<br/>Q from decoder, K/V from encoder"]
        DCA --> DAN2["Add & LayerNorm"]
        DAN2 --> DFF["Feed-forward network"]
        DFF --> DAN3["Add & LayerNorm"]
    end
    subgraph E["Encoder × 6"]
        direction TB
        EI["Source embeddings + positions"] --> ESA["Multi-head self-attention<br/>(bidirectional)"]
        ESA --> EAN1["Add & LayerNorm"]
        EAN1 --> EFF["Feed-forward network"]
        EFF --> EAN2["Add & LayerNorm"]
    end
    EAN2 -- "encoder output<br/>(keys and values)" --> DCA
    DAN3 --> LIN["Linear + softmax<br/>→ next-token probabilities"]
```

*Figure 2.9 — The original encoder–decoder transformer (post-norm, as published). Residual
connections around every sublayer are implied by each "Add & LayerNorm".*

Figure 2.9 has three kinds of attention, which is the clearest way to remember the architecture:
encoder self-attention (every source token sees every source token), masked decoder self-attention
(each target token sees only earlier target tokens), and cross-attention (each target token reads the
whole source). Encoder-only models such as BERT keep just the encoder stack. Decoder-only models
such as GPT keep the decoder stack *without* cross-attention (§2.11).

### The decoder-only block used by GPT-style models

Modern LLMs stack many copies of one **decoder block**. In the GPT-2 style (the one you will build):

```mermaid
flowchart TB
    X["x: residual stream<br/>(B, T, C)"] --> LN1["LayerNorm"]
    LN1 --> ATT["Causal multi-head<br/>self-attention"]
    ATT --> ADD1(("+"))
    X --> ADD1
    ADD1 --> LN2["LayerNorm"]
    LN2 --> MLP["MLP: Linear C→4C,<br/>GELU, Linear 4C→C"]
    MLP --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["x′: residual stream<br/>(B, T, C)"]
```

*Figure 2.10 — A pre-norm decoder block. Each sublayer reads a normalized copy of the residual
stream and *adds* its result back; the stream itself is never normalized in place.*

The structure in Figure 2.10 rewards a close reading:

- **The residual stream.** The vector for each token flows straight through the block, and each
  sublayer adds a correction: $\mathbf{x} \leftarrow \mathbf{x} + f(\operatorname{LN}(\mathbf{x}))$.
  Interpretability researchers describe the model as a stream that every layer reads from and writes
  to (Elhage et al., 2021). The identity path also gives gradients a direct route to early layers
  (§1.10).
- **Attention mixes across tokens; the MLP works within a token.** Attention is the only place where
  information moves between positions. The MLP is applied to each position independently, with
  identical weights.
- **Pre-norm versus post-norm.** The original transformer normalized *after* the residual addition
  (post-norm). GPT-2 and nearly all later LLMs normalize the sublayer *input* (pre-norm), which
  trains more stably at depth and with less learning-rate warmup (Xiong et al., 2020). Pre-norm
  models add one final LayerNorm after the last block.
- **The MLP holds most of the parameters.** With a 4× expansion it has $8C^2$ weights against
  attention's $4C^2$. Research suggests MLP layers act partly as key–value memories that store
  factual associations (Geva et al., 2021).

### Implementation

```python
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64      # maximum context length T
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128         # model width d
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)    # fused Q, K, V projection
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)       # output projection W_O
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                           # each (B, T, C)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)               # (B, h, T, hd)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(                             # softmax(QK^T/sqrt(hd)) V
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                # merge heads
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.n_embd), MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))     # tokens exchange information (pre-norm residual)
        x = x + self.mlp(self.ln2(x))      # each token is processed independently
        return x


block = Block(GPTConfig(vocab_size=65))
print(f"one block: {sum(p.numel() for p in block.parameters()):,} parameters; "
      f"12*d^2 = {12 * 128 ** 2:,}")
```

Expected output:

```text
one block: 198,272 parameters; 12*d^2 = 196,608
```

The block is the multi-head trace from §2.8 wrapped in `nn.Module`s, plus three production details:

- `dropout_p=self.dropout if self.training else 0.0`: SDPA applies attention dropout only when told,
  so the module must switch it off in evaluation mode itself.
- `is_causal=True` lets the kernel apply the causal mask internally, which is faster than passing an
  explicit mask tensor.
- The parameter count checks the $12d^2$ rule: 196,608 weights, plus 1,664 biases and LayerNorm
  parameters ($384 + 128 + 512 + 128$ biases and $4 \times 128$ LayerNorm values).

### Counting the parameters of a real model

The $12 L d^2$ rule (§1.6) predicts the size of any GPT-style model from its configuration. Checking
it against GPT-2 small, instantiated from its published configuration with random weights so that
nothing needs downloading:

```python
from transformers import GPT2Config, GPT2LMHeadModel

gpt2 = GPT2LMHeadModel(GPT2Config())                  # defaults = GPT-2 small: 12 layers, 768 wide, 12 heads
n = sum(p.numel() for p in gpt2.parameters())
print("GPT-2 small:", f"{n:,}", "| n_ctx", gpt2.config.n_positions, "| vocab", gpt2.config.vocab_size)
L, d, V, P = 12, 768, 50257, 1024
blocks = 12 * L * d * d
print(f"  12*L*d^2 = {blocks:,}  token emb = {V*d:,}  pos emb = {P*d:,}  sum = {blocks + V*d + P*d:,}")
```

Expected output:

```text
GPT-2 small: 124,439,808 | n_ctx 1024 | vocab 50257
  12*L*d^2 = 84,934,656  token emb = 38,597,376  pos emb = 786,432  sum = 124,318,464
```

The formula accounts for 99.9% of the 124.4 million parameters. The remaining 121,344 are biases and
LayerNorm parameters: 9,984 per block across 12 blocks, plus the final LayerNorm. Two further
observations matter in practice:

- **The embedding table is 31% of GPT-2 small.** For small models with large vocabularies, the
  vocabulary is a major cost. For a 70B-parameter model it is a rounding error.
- **Weight tying.** GPT-2 reuses the token-embedding matrix as the output projection (the LM head),
  so it is counted once (Press and Wolf, 2017). Many larger models untie them.

| Stage in GPT-2 small | Tensor shape |
|----------------------|--------------|
| Input token IDs | `(B, T)`, with $T \le 1024$ |
| Token + position embeddings | `(B, T, 768)` |
| Inside each of 12 blocks: Q, K, V per head | `(B, 12, T, 64)` |
| Attention scores per block | `(B, 12, T, T)` |
| MLP hidden activations | `(B, T, 3072)` |
| Residual stream after every block | `(B, T, 768)` |
| Logits | `(B, T, 50257)` |

### Modern refinements: SwiGLU and mixture of experts

Two changes to the feed-forward network appear in almost every recent model. Chapter 3 (§3.2)
implements them; here is what they are.

**Gated linear units.** Llama, Mistral, Qwen and PaLM replace GELU with **SwiGLU** (Shazeer, 2020):

$$
\operatorname{FFN}_{\text{SwiGLU}}(\mathbf{x}) = W_2\left(\operatorname{SiLU}(W_1\mathbf{x}) \odot W_3\mathbf{x}\right)
$$

One branch acts as a learned, input-dependent gate on the other. The layer has three matrices
instead of two, so the hidden width is usually reduced to about $\tfrac{8}{3}d$ to keep the
parameter count comparable.

**Mixture of experts (MoE)** *(ADVANCED)*. The single MLP is replaced by $E$ expert MLPs and a small
**router** that sends each token to its top-$k$ experts. Total parameters grow with $E$, but compute
per token grows only with $k$. Mixtral 8x7B, for example, has 8 experts per layer with top-2 routing:
about 47 billion parameters in total, of which about 13 billion are active for each token (Jiang et
al., 2024). MoE improves quality per unit of compute but complicates serving, because every expert
must sit in memory even though each token uses only a few (§3.2, §3.11).

> [!IMPORTANT]
> **Interview focus:** "Walk me through a transformer block" and "Estimate the parameters of a model
> with 32 layers and width 4,096." The second has a quick answer: $12 \times 32 \times 4096^2 \approx 6.4$
> billion in the blocks, plus the embeddings. Then explain why actual 7B-class models differ: SwiGLU
> widths, GQA (smaller K/V projections), untied embeddings and vocabulary size.

---

## 2.10 Positional Information

Section 2.7 showed that attention is blind to order. Every transformer therefore injects position
information somewhere. The four main schemes differ in *where* they inject it, and that decides how
well a model handles sequences longer than those it was trained on.

```mermaid
flowchart TB
    subgraph ADD["Added to the input embeddings"]
        S1["Sinusoidal<br/>(original transformer)"]
        S2["Learned absolute<br/>(BERT, GPT-2)"]
    end
    subgraph ROT["Rotates Q and K in each layer"]
        R1["Rotary, RoPE<br/>(Llama, Mistral, Qwen, ...)"]
    end
    subgraph BIAS["Added to the attention scores"]
        B1["ALiBi<br/>(BLOOM, MPT)"]
        B2["Relative position buckets<br/>(T5)"]
    end
    ADD ~~~ ROT ~~~ BIAS
```

*Figure 2.11 — Where each scheme injects position: into the input once, into queries and keys in
every layer, or directly into the attention scores.*

Figure 2.11 sorts the schemes by injection point. Schemes in the first group give each *absolute*
position its own vector. The other two make attention depend on the *relative* offset between two
tokens, which generalizes better: "the previous token" means the same thing at position 10 and at
position 10,000.

### Sinusoidal encodings

The original transformer adds a fixed vector to each position's embedding. Even dimensions use sines
and odd dimensions cosines, at wavelengths that grow geometrically:

$$
PE_{(p,\,2i)} = \sin\left(\frac{p}{10000^{2i/d}}\right),
\qquad
PE_{(p,\,2i+1)} = \cos\left(\frac{p}{10000^{2i/d}}\right)
$$

```python
import numpy as np


def sinusoidal(n_pos: int, d: int) -> np.ndarray:
    pos = np.arange(n_pos)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / (10000 ** (i / d))
    pe = np.zeros((n_pos, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe


pe = sinusoidal(128, 64)
print("PE shape", pe.shape, "row norms", np.round(np.linalg.norm(pe[[0, 1, 50]], axis=1), 3))
for p in (0, 10, 60):
    print(f"PE[{p}].PE[{p}+5] = {pe[p] @ pe[p + 5]:.3f}   PE[{p}].PE[{p}+20] = {pe[p] @ pe[p + 20]:.3f}")
```

Expected output:

```text
PE shape (128, 64) row norms [5.657 5.657 5.657]
PE[0].PE[0+5] = 23.504   PE[0].PE[0+20] = 18.879
PE[10].PE[10+5] = 23.504   PE[10].PE[10+20] = 18.879
PE[60].PE[60+5] = 23.504   PE[60].PE[60+20] = 18.879
```

Every position vector has the same norm, $\sqrt{d/2} = 5.657$, and the dot product between two
positions depends only on their *distance*, never on where they are. Each sine–cosine pair is a
rotation, and that property inspired RoPE. Because the encodings are *added* to the token embeddings,
though, the relative structure is blurred once the projections $W_Q$ and $W_K$ mix positions and
content.

### Learned absolute embeddings

BERT and GPT-2 simply learn one vector per position: a second embedding table with `block_size`
rows, as in the mini-GPT of §2.14. This is simple and works well within the trained range, but it
has a hard limit. GPT-2 has no vector for position 1,024 and cannot process a 1,025th token at all.

### Rotary position embeddings (RoPE)

RoPE (Su et al., 2021) is the scheme used by most current open-weight LLMs. Instead of adding
anything to the embeddings, it **rotates** each query and key vector by an angle proportional to the
token's position, separately in each pair of dimensions $(2i, 2i+1)$, with frequency
$\theta_i = 10000^{-2i/d}$. Because rotating $\mathbf{q}$ by $m\theta$ and $\mathbf{k}$ by $n\theta$
changes their dot product only through the angle *difference* $(m - n)\theta$, the attention score
depends on content and on relative position, never on absolute position:

```python
import numpy as np


def rope(x: np.ndarray, pos: int, base: float = 10000.0) -> np.ndarray:
    d = x.shape[-1]
    inv_freq = base ** (-np.arange(0, d, 2) / d)             # (d/2,) one frequency per dimension pair
    theta = pos * inv_freq
    cos, sin = np.cos(theta), np.sin(theta)
    x1, x2 = x[0::2], x[1::2]                                # pair up dimensions (2i, 2i+1)
    out = np.empty_like(x)
    out[0::2] = x1 * cos - x2 * sin                          # 2-D rotation of each pair
    out[1::2] = x1 * sin + x2 * cos
    return out


r = np.random.default_rng(7)
qv, kv = r.normal(size=64), r.normal(size=64)
for m, n in [(3, 1), (10, 8), (500, 498), (7, 1)]:
    print(f"m={m:3d} n={n:3d} offset={m-n}: rope(q,m).rope(k,n) = {rope(qv, m) @ rope(kv, n):.4f}")
print("norm preserved:", np.allclose(np.linalg.norm(rope(qv, 123)), np.linalg.norm(qv)))
```

Expected output:

```text
m=  3 n=  1 offset=2: rope(q,m).rope(k,n) = 0.9220
m= 10 n=  8 offset=2: rope(q,m).rope(k,n) = 0.9220
m=500 n=498 offset=2: rope(q,m).rope(k,n) = 0.9220
m=  7 n=  1 offset=6: rope(q,m).rope(k,n) = 1.9352
norm preserved: True
```

The same pair of vectors produces the same score whenever the offset is 2, whether the tokens sit at
positions 3 and 1 or 500 and 498. A different offset gives a different score. Rotation also preserves
vector norms, so RoPE never distorts the magnitude of queries and keys. In real models RoPE is applied
inside every attention layer, to Q and K only (never V). Production implementations precompute the
cosine and sine tables and often pair dimension $i$ with $i + d/2$ instead of adjacent dimensions; the
two layouts are mathematically equivalent but not interchangeable when you load weights.

### ALiBi and relative biases

**ALiBi** (Press, Smith and Lewis, 2021) adds no embeddings at all. It subtracts a penalty
proportional to the distance from each attention score, $\text{score}_{ij} - m_h \cdot (i - j)$, with
a different slope $m_h$ per head. Some heads therefore focus locally and others look far back. ALiBi
extrapolates gracefully to sequences longer than those seen in training and was used by BLOOM and
MPT. T5 uses learned scalar biases for buckets of relative distance, a related idea.

### Extending the context window *(ADVANCED)*

A model trained with RoPE on 8k-token sequences has never seen the rotation angles of position
100,000, and quality degrades sharply beyond the trained length. Context-extension methods rescale the
rotation frequencies so that long sequences map into angles the model has seen, then fine-tune
briefly on long data. The main ones are position interpolation (Chen et al., 2023), NTK-aware scaling,
and YaRN (Peng et al., 2023). Chapter 3 (§3.4) covers long-context behaviour, including why models
use information in the middle of long contexts less reliably than information at the start or end.

| Scheme | Injection point | Relative? | Extrapolates beyond training length? | Used by |
|--------|-----------------|-----------|--------------------------------------|---------|
| Sinusoidal | Added to input embeddings | Partly | Poorly in practice | Original transformer |
| Learned absolute | Added to input embeddings | No | No (hard limit) | BERT, GPT-2 |
| RoPE | Rotates Q and K in every layer | Yes | With frequency scaling plus fine-tuning | Llama, Mistral, Qwen, most open LLMs |
| ALiBi | Bias on attention scores | Yes | Reasonably well | BLOOM, MPT |
| T5 relative buckets | Bias on attention scores | Yes | Moderately | T5 |

> [!IMPORTANT]
> **Interview focus:** "Why do most modern LLMs use RoPE?" It encodes relative position through
> rotation, so attention scores depend on token offsets, and it adds no parameters. It also works
> with the KV cache, because each key is rotated once by its own position and never needs updating,
> and its frequencies can be rescaled for context extension. A strong answer also says what it does
> *not* solve: extrapolation beyond the trained length still needs scaling methods and fine-tuning.

---

## 2.11 Encoder-Only, Decoder-Only and Encoder–Decoder Models

The original transformer had two stacks. Within two years the field had split into three families,
defined by which stacks they keep and by how their attention is masked.

```mermaid
flowchart TB
    subgraph ENC["Encoder-only: BERT, RoBERTa, DeBERTa, MiniLM"]
        direction LR
        E1["Bidirectional self-attention:<br/>every token sees every token"] --> E2["Pretraining: predict<br/>masked tokens"] --> E3["Output: a contextual vector per token<br/>→ embeddings, classification,<br/>reranking, entity extraction"]
    end
    subgraph DEC["Decoder-only: GPT, Llama, Qwen, Mistral"]
        direction LR
        D1["Causal self-attention:<br/>each token sees only the past"] --> D2["Pretraining: predict<br/>the next token"] --> D3["Output: a next-token distribution<br/>→ generation, chat, agents,<br/>reasoning"]
    end
    subgraph ED["Encoder–decoder: T5, BART, Whisper"]
        direction LR
        X1["Encoder reads the input<br/>bidirectionally"] --> X2["Decoder generates causally,<br/>cross-attending to the encoder"] --> X3["Output: a new sequence<br/>→ translation, summarization,<br/>speech-to-text"]
    end
    ENC ~~~ DEC ~~~ ED
```

*Figure 2.12 — The three transformer families, their attention patterns, pretraining objectives and
typical jobs in a GenAI system.*

Figure 2.12 is the decision map for model selection. The attention pattern determines what a model
can do natively. A bidirectional encoder sees the whole input at once, so its token vectors are
excellent *representations*, but it has no natural way to generate text. A causal decoder can
generate text one token at a time. An encoder–decoder separates reading from writing.

The attention masks for a four-token input make the difference concrete (✓ = may attend):

```text
 Bidirectional (encoder)     Causal (decoder)          Prefix-LM (first 2 tokens are the prefix)
     k1 k2 k3 k4                 k1 k2 k3 k4               k1 k2 k3 k4
 q1   ✓  ✓  ✓  ✓            q1   ✓  ·  ·  ·           q1   ✓  ✓  ·  ·
 q2   ✓  ✓  ✓  ✓            q2   ✓  ✓  ·  ·           q2   ✓  ✓  ·  ·
 q3   ✓  ✓  ✓  ✓            q3   ✓  ✓  ✓  ·           q3   ✓  ✓  ✓  ·
 q4   ✓  ✓  ✓  ✓            q4   ✓  ✓  ✓  ✓           q4   ✓  ✓  ✓  ✓
```

### Pretraining objectives

| Objective | Family | What the model learns to do | Notes |
|-----------|--------|-----------------------------|-------|
| Masked language modelling (MLM) | Encoder (BERT) | Predict randomly hidden tokens from both sides | BERT selects 15% of tokens: 80% become `[MASK]`, 10% a random token, 10% stay unchanged |
| Next-sentence prediction (NSP) | Encoder (BERT) | Decide whether sentence B follows sentence A | Dropped by RoBERTa (Liu et al., 2019), which found it unnecessary |
| Replaced-token detection | Encoder (ELECTRA) | Spot which tokens a small generator replaced | Learns from every token, not just 15%, so it is more sample-efficient (Clark et al., 2020) |
| Causal language modelling (CLM) | Decoder (GPT) | Predict each next token from the prefix | Every position is a training target |
| Span corruption | Encoder–decoder (T5) | Reconstruct spans replaced by sentinel tokens | About 15% of tokens are corrupted, in spans averaging 3 tokens (Raffel et al., 2019) |
| Denoising | Encoder–decoder (BART) | Reconstruct text after infilling, deletion or shuffling | Strong for summarization (Lewis et al., 2019) |

Here is masked-token prediction in action, using the 11-million-parameter BERT-Mini that §2.13 also
uses:

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="google/bert_uncased_L-4_H-256_A-4")
for text in ["The capital of France is [MASK].",
             "She deposited the cheque at the [MASK] on Monday.",
             "The patient should take this [MASK] twice a day."]:
    preds = fill(text, top_k=3)
    print(text, "->", [(p["token_str"], round(p["score"], 3)) for p in preds])
```

Expected output:

```text
The capital of France is [MASK]. -> [('france', 0.16), ('disputed', 0.046), ('luxembourg', 0.045)]
She deposited the cheque at the [MASK] on Monday. -> [('bar', 0.142), ('table', 0.042), ('hospital', 0.033)]
The patient should take this [MASK] twice a day. -> [('place', 0.13), ('time', 0.029), ('room', 0.026)]
```

The predictions are grammatically plausible but factually wrong: nouns in noun slots and places after
"at the", but no "Paris", "bank" or "medicine". A model this small has learned syntax and topic
association, but storing world knowledge in the weights takes far more parameters and data. That
observation sits at the heart of scaling (§3.1) and of the case for retrieval (Chapter 6).

### Sizes of the classic reference models

```python
from transformers import BertConfig, BertModel, T5Config, T5Model

bert = BertModel(BertConfig())                        # defaults = BERT-base
print("BERT-base:", f"{sum(p.numel() for p in bert.parameters()):,}")
t5 = T5Model(T5Config())                              # defaults = t5-small
print("T5-small:", f"{sum(p.numel() for p in t5.parameters()):,}",
      "| d_model", t5.config.d_model, "| layers", t5.config.num_layers)
```

Expected output:

```text
BERT-base: 109,482,240
T5-small: 60,506,624 | d_model 512 | layers 6
```

| Model | Family | Layers | Width | Heads | Parameters | Context |
|-------|--------|--------|-------|-------|------------|---------|
| Original transformer (base) | Encoder–decoder | 6 + 6 | 512 | 8 | ~65M | — |
| BERT-base | Encoder | 12 | 768 | 12 | 109.5M (computed above) | 512 |
| GPT-2 small | Decoder | 12 | 768 | 12 | 124.4M (§2.9) | 1,024 |
| T5-small | Encoder–decoder | 6 + 6 | 512 | 8 | 60.5M (computed above) | Relative positions |

### Why decoder-only models became the default LLM

1. **Every token is a training signal.** A causal LM learns from all $T$ positions of every sequence;
   MLM learns from only the 15% it masks.
2. **Generation is native.** The pretraining task *is* the inference task, so there is no mismatch to
   bridge.
3. **In-context learning emerged with scale.** GPT-3 (Brown et al., 2020) showed that a large enough
   decoder could perform new tasks from instructions and examples in the prompt, with no fine-tuning.
   That made one model useful for thousands of tasks (Chapter 4).
4. **Inference is cache-friendly.** Causal attention means earlier tokens' keys and values never
   change, so they can be cached and reused (§3.9).
5. **One architecture scales simply.** A single stack with a single objective is easier to scale,
   parallelize and serve than two stacks connected by cross-attention.

Encoder–decoder models remain strong where input and output are clearly separate sequences:
translation, some summarization tasks, and speech recognition (OpenAI's Whisper is an encoder–decoder,
§10.5).

### Which family for which job

| Job in a GenAI system | Typical choice | Why | Where in this course |
|-----------------------|----------------|-----|----------------------|
| Generation, chat, agents, reasoning | Decoder-only LLM (API or open-weight) | Native generation; instruction following | Chapters 3, 4, 9 |
| Embeddings for retrieval | Encoder bi-encoder, or a decoder fine-tuned for embeddings | One vector per text, cheap to compare | §5.1–5.3 |
| Reranking retrieved passages | Cross-encoder (an encoder reading query and passage together) | Full attention between query and passage | §5.6, §6.11 |
| High-volume classification, routing, guardrails | Fine-tuned small encoder, or a small LLM | Milliseconds on a CPU, low cost per call | §2.13, §11.17 |
| Entity extraction | Encoder token classification, or LLM structured output | Trade-off between cost and flexibility | §4.5 |
| Translation, speech-to-text | Encoder–decoder | Separate input and output sequences | §10.5 |

Strong embedding models are no longer only encoders. Decoder LLMs fine-tuned contrastively, such as
E5-Mistral and Qwen3-Embedding, rank highly on embedding benchmarks. Chapter 5 covers how to choose.

> [!IMPORTANT]
> **Interview focus:** "Why not use GPT for embeddings and BERT for chat?" Bidirectional attention
> gives every token a view of the whole input, which suits representation; causal attention suits
> generation. Then show nuance: modern embedding models are often decoders fine-tuned with
> contrastive objectives, and small encoders remain the cost-efficient choice for high-volume
> classification and reranking.

---

## 2.12 Contextual Embeddings

A static embedding (§2.4) gives "bank" one vector. In a transformer, the embedding lookup is only
the *first* step. Every layer of attention mixes in information from the surrounding tokens, so the
vector for "bank" at the top of the network depends on its sentence.

```mermaid
flowchart LR
    subgraph S["Static (Word2Vec)"]
        W["'bank'"] --> V1["one vector,<br/>every context"]
    end
    subgraph C["Contextual (transformer)"]
        A1["'...deposited my salary at the bank...'"] --> L1["N layers of<br/>attention"] --> O1["bank vector A<br/>(finance)"]
        A2["'...picnic on the grassy bank of the river...'"] --> L2["N layers of<br/>attention"] --> O2["bank vector B<br/>(river)"]
    end
    S ~~~ C
```

*Figure 2.13 — Static versus contextual embeddings. The same token ID produces different vectors in
different sentences once attention has mixed in its context.*

Figure 2.13 predicts something measurable: the two financial uses of "bank" should end up closer to
each other than to the river use. This experiment uses `all-MiniLM-L6-v2`, a 6-layer, 384-wide
BERT-style encoder that Chapter 5 uses as its default local embedding model:

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

repo = "sentence-transformers/all-MiniLM-L6-v2"        # a 6-layer, 384-wide BERT-style encoder
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(repo).eval()

SENTENCES = {
    "money_1": "I deposited my salary at the bank this morning.",
    "money_2": "The bank approved the loan after checking my credit.",
    "river": "We had a picnic on the grassy bank of the river.",
}


def word_states(sentence: str, word: str) -> torch.Tensor:
    enc = tok(sentence, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
    i = tokens.index(word)
    return torch.stack([h[0, i] for h in out.hidden_states])   # (n_layers + 1, hidden)


states = {k: word_states(s, "bank") for k, s in SENTENCES.items()}
print("hidden_states per token:", tuple(states["river"].shape))
static = model.get_input_embeddings().weight[tok.convert_tokens_to_ids("bank")]
print("static lookup for 'bank' is one vector:", tuple(static.shape))
print("layer  money_1~money_2  money_1~river")
for layer in range(states["river"].shape[0]):
    a = F.cosine_similarity(states["money_1"][layer], states["money_2"][layer], dim=0).item()
    b = F.cosine_similarity(states["money_1"][layer], states["river"][layer], dim=0).item()
    print(f"{layer:5d}  {a:15.3f}  {b:13.3f}")
```

Expected output:

```text
hidden_states per token: (7, 384)
static lookup for 'bank' is one vector: (384,)
layer  money_1~money_2  money_1~river
    0            0.970          0.988
    1            0.933          0.870
    2            0.903          0.800
    3            0.887          0.783
    4            0.909          0.781
    5            0.925          0.827
    6            0.824          0.722
```

**Reading the table.**

- `output_hidden_states=True` returns the embedding-layer output (layer 0) plus the output of each of
  the 6 transformer layers: 7 vectors per token.
- **Layer 0 is misleading.** It is the token embedding *plus a position embedding*. "bank" sits at
  nearly the same position in `money_1` and `river`, so at layer 0 those two are the *most* similar
  pair (0.988), purely because of position.
- **From layer 1 onwards, context dominates.** The two financial uses stay closer to each other than
  to the river use at every layer, and the gap at the final layer is 0.824 against 0.722. The model
  has separated the senses without ever being told they exist.
- The similarities never approach zero, because the vectors still share the token's identity and the
  general geometry of the space. Raw cosine values from different models are not comparable, a point
  Chapter 5 returns to when setting retrieval thresholds.

### From token vectors to a sentence vector: pooling

Retrieval needs one vector per sentence or chunk, so the token vectors must be **pooled**. The two
common choices are the vector of the first token (`[CLS]`) and the mean of all token vectors,
excluding padding:

```python
pairs = [
    ("How do I reset my password?", "I forgot my login credentials."),
    ("How do I reset my password?", "What's the weather tomorrow?"),
    ("The invoice is overdue.", "Payment for the bill is late."),
]


def embed(texts, pooling):
    enc = tok(texts, padding=True, return_tensors="pt")
    with torch.no_grad():
        h = model(**enc).last_hidden_state                       # (B, T, 384)
    if pooling == "cls":
        return h[:, 0]
    mask = enc["attention_mask"].unsqueeze(-1).float()           # (B, T, 1): ignore padding
    return (h * mask).sum(1) / mask.sum(1)


for pooling in ("cls", "mean"):
    sims = []
    for a, b in pairs:
        e = embed([a, b], pooling)
        sims.append(F.cosine_similarity(e[0], e[1], dim=0).item())
    print(f"{pooling:4} pooling:", "  ".join(f"{s:.3f}" for s in sims))
```

Expected output (continuing the script above):

```text
cls  pooling: 0.891  0.702  0.828
mean pooling: 0.637  0.038  0.629
```

With CLS pooling, the *unrelated* pair (password reset versus weather) scores 0.702, almost as high
as the related pairs, so the vectors are nearly useless for search. With mean pooling, the unrelated
pair falls to 0.038 while the paraphrases stay above 0.6. The reason is training, not a universal
truth about pooling: this model was fine-tuned with mean pooling, so only mean-pooled vectors were
shaped to reflect similarity. Raw, un-fine-tuned BERT is worse still. Its vectors occupy a narrow
cone of the space (they are **anisotropic**, Ethayarajh, 2019), so unrelated sentences look similar
whichever pooling you use. Sentence-BERT (Reimers and Gurevych, 2019) fixed this by fine-tuning
encoders on sentence pairs, the foundation of the embedding models in Chapter 5.

**The production rule: use the pooling the model was trained with.** The `sentence-transformers`
library reads it from the model's configuration, which is why Chapter 5 uses
`SentenceTransformer(...).encode(...)` rather than hand-written pooling.

### Which layer?

For a trained sentence encoder, use its final output with its configured pooling. When you extract
features from a *raw* pretrained model, intermediate layers often transfer better than the last one.
Probing studies found that BERT encodes surface and syntactic features in lower and middle layers and
more task-specific information near the top (Tenney, Das and Pavlick, 2019). Token-level vectors are
also used directly by **late-interaction** retrievers such as ColBERT, which store one vector per
token and match query tokens against document tokens. They are more accurate than single-vector
search and much more expensive to store (§5.6).

---

## 2.13 Pretraining and Fine-Tuning

### The paradigm

Modern NLP rests on **transfer learning**. A model is pretrained once, at great cost, with a
self-supervised objective on unlabelled text. It is then *adapted* cheaply to many downstream tasks.
The adaptation options form a ladder that you will climb throughout the course:

```mermaid
flowchart TB
    P["Pretrained model<br/>(self-supervised, trained once at great cost)"] --> A["Prompting and in-context learning<br/>no training · minutes · Chapter 4"]
    P --> B["Retrieval-augmented generation<br/>no training, adds knowledge · Chapter 6"]
    P --> C["Feature extraction (linear probe)<br/>frozen model + small head · §2.13"]
    P --> D["Parameter-efficient fine-tuning<br/>LoRA / QLoRA, ~0.1–2% of weights · Chapter 8"]
    P --> E["Full fine-tuning<br/>every weight updated · §2.13, Chapter 8"]
    P --> F["Instruction tuning and preference alignment<br/>SFT, RLHF, DPO · §3.7, Chapter 8"]
```

*Figure 2.14 — Ways to adapt a pretrained model, roughly ordered from cheapest to most expensive.
Chapter 8 (§8.1) turns this into a decision framework.*

Every option in Figure 2.14 starts from the same pretrained weights; they differ in how much of the
model changes and how much labelled data is needed. For encoder models in classic NLP the two
workhorses were **feature extraction**, where the encoder is frozen and only a small classifier is
trained on its outputs, and **full fine-tuning**, where every weight is updated together with a new
task head. The experiment below compares them head to head.

### Experiment: frozen features versus fine-tuning

The task is SST-2 binary sentiment classification on movie-review sentences, a standard GLUE
benchmark. To keep everything CPU-friendly, the model is BERT-Mini (4 layers, width 256, 4 heads),
one of the 24 compact BERT models Google released (Turc et al., 2019), trained on 8,000 sentences.

```python
"""finetune_sst2.py — frozen-feature linear probe vs full fine-tuning of a small BERT, on a CPU."""
import time

import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

MODEL = "google/bert_uncased_L-4_H-256_A-4"          # BERT-Mini: 4 layers, 256 wide, 4 heads
ds = load_dataset("stanfordnlp/sst2")                  # movie-review sentences, label 1 = positive
train = ds["train"].shuffle(seed=0).select(range(8000))
val = ds["validation"]                                 # 872 labelled sentences
tok = AutoTokenizer.from_pretrained(MODEL)

# ---------- 1. Feature extraction: the encoder is frozen, only a logistic regression is trained ----------
encoder = AutoModel.from_pretrained(MODEL).eval()
print(f"encoder parameters: {sum(p.numel() for p in encoder.parameters()):,}")


@torch.no_grad()
def features(texts: list[str], bs: int = 128) -> np.ndarray:
    chunks = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt")
        h = encoder(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        chunks.append(((h * mask).sum(1) / mask.sum(1)).numpy())     # mean pooling
    return np.concatenate(chunks)


t0 = time.time()
probe = LogisticRegression(max_iter=3000).fit(features(train["sentence"]), train["label"])
probe_acc = probe.score(features(val["sentence"]), val["label"])
print(f"linear probe: val accuracy {probe_acc:.3f} ({time.time() - t0:.0f}s)")


# ---------- 2. Full fine-tuning: every weight is updated, plus a new classification head ----------
def tokenize(batch):
    return tok(batch["sentence"], truncation=True, max_length=64)


train_t, val_t = train.map(tokenize, batched=True), val.map(tokenize, batched=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)


def compute_metrics(pred):
    return {"accuracy": float((pred.predictions.argmax(-1) == pred.label_ids).mean())}


args = TrainingArguments(
    output_dir="out-sst2",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=128,
    num_train_epochs=2,
    learning_rate=1e-4,
    weight_decay=0.01,
    warmup_steps=0.1,                 # a float < 1 is a fraction of total steps
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=100,
    report_to="none",
    seed=0,
)
trainer = Trainer(model=model, args=args, train_dataset=train_t, eval_dataset=val_t,
                  processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                  compute_metrics=compute_metrics)
t0 = time.time()
trainer.train()
print(f"fine-tuned: {trainer.evaluate()} ({time.time() - t0:.0f}s)")
```

Expected output (abridged: loading reports and progress bars removed; timings depend on your CPU):

```text
encoder parameters: 11,170,560
linear probe: val accuracy 0.719 (24s)
{'loss': '0.6053', 'grad_norm': '4.268', 'learning_rate': '8.911e-05', 'epoch': '0.4'}
{'loss': '0.4434', 'grad_norm': '4.749', 'learning_rate': '6.689e-05', 'epoch': '0.8'}
{'eval_loss': '0.4508', 'eval_accuracy': '0.797', ..., 'epoch': '1'}
{'loss': '0.3679', 'grad_norm': '5.221', 'learning_rate': '4.467e-05', 'epoch': '1.2'}
{'loss': '0.3006', 'grad_norm': '7.456', 'learning_rate': '2.244e-05', 'epoch': '1.6'}
{'loss': '0.3105', 'grad_norm': '5.807', 'learning_rate': '2.222e-07', 'epoch': '2'}
{'eval_loss': '0.4497', 'eval_accuracy': '0.805', ..., 'epoch': '2'}
fine-tuned: {'eval_loss': 0.44966328144073486, 'eval_accuracy': 0.805045871559633, ...} (171s)
```

When loading the classification model, Transformers also prints a load report. It lists the
pretraining heads it discarded (`cls.predictions.*`, `cls.seq_relationship.*`) as UNEXPECTED and the
new `classifier.weight` and `classifier.bias` as MISSING, meaning newly initialized. That is exactly
what should happen when you put a new head on a pretrained encoder. If the *encoder's own* weights
appear as missing, you loaded the wrong checkpoint.

**Line by line, the parts that matter.**

- `features(...)` runs the frozen encoder under `torch.no_grad()` and mean-pools over real tokens
  only, as §2.12 established. A logistic regression on these 256-dimensional vectors is the whole
  "probe".
- `AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)` loads the pretrained
  encoder and adds a randomly initialized linear head on the pooled `[CLS]` representation. In
  fine-tuning, CLS pooling works well because the head and the encoder are trained *together*, so
  the encoder learns to put the needed information there.
- `DataCollatorWithPadding` pads each batch only to its own longest sequence (*dynamic padding*), which
  is much faster than padding everything to `max_length`.
- `warmup_steps=0.1`: in Transformers 5 a float below 1 means a fraction of total steps (the older
  `warmup_ratio` argument was removed).
- `processing_class=tok` replaces the older `tokenizer=` argument of `Trainer`.
- `eval_strategy="epoch"` evaluates after every epoch, and `save_strategy="no"` skips writing
  checkpoints, which suits an experiment. A real job would save the best model
  (`load_best_model_at_end=True` with a matching save strategy).
- `report_to="none"` disables experiment trackers. Chapter 12 (§12.10) wires these logs into one.

**Interpreting the result with Chapter 1's tools.** Fine-tuning reaches 0.805 accuracy against the
probe's 0.719, an 8.6-point gain. With 872 validation sentences, the standard error of an accuracy
near 0.8 is about $\sqrt{0.8 \times 0.2 / 872} \approx 0.014$, and even treating the two scores as
independent, the standard error of their difference is only about 0.02, so the gap is more than four
standard errors. Because both models were scored on the *same* sentences, the right test is paired:
McNemar's test from Lab 1.4. Here the margin is so large that the conclusion is not in doubt.

| | Linear probe (frozen encoder) | Full fine-tuning |
|---|---|---|
| Validation accuracy (this run) | 0.719 | 0.805 |
| Training time on a laptop CPU | ~24 s | ~171 s |
| Parameters trained | 257 (256 weights + 1 bias in the logistic regression) | All 11.2M + the new head |
| One encoder serving many tasks | Yes: compute features once, train many heads | No: one model copy per task (unless using adapters, Chapter 8) |
| Risk of catastrophic forgetting | None | Real; use small learning rates and few epochs |
| Best when | Little data, many tasks, tight budgets, or frozen API embeddings | Enough labelled data and one important task |

### Practical fine-tuning guidance

- **Learning rate.** Pretrained encoders are fine-tuned with small learning rates, typically
  $2 \times 10^{-5}$ to $10^{-4}$, for 2 to 4 epochs. Small models such as BERT-Mini tolerate the
  higher end.
- **Watch for catastrophic forgetting.** Aggressive learning rates or long training can erase useful
  pretrained knowledge. Evaluate on held-out data every epoch, and stop when validation loss stops
  improving.
- **Layer-wise learning-rate decay** *(ADVANCED)*: lower layers, which hold more general features, get
  smaller learning rates than upper layers.
- **Data hygiene matters more than tricks.** Deduplicate, check for leakage between training and
  evaluation sets, and inspect label noise. Chapter 8 (§8.8) covers dataset preparation in depth.

### Fine-tune a small model, or prompt a large one?

This decision comes up constantly in production:

| Situation | Better choice | Reasoning |
|-----------|---------------|-----------|
| Thousands of labelled examples, millions of calls per day, a fixed label set | Fine-tuned small encoder | Runs on a CPU in milliseconds; per-call cost is negligible |
| Few or no labels, labels change often, or nuanced reasoning is needed | LLM with a good prompt (Chapter 4) | No training; label changes are prompt edits |
| No labels but high volume | Use an LLM to label data, then distill into a small classifier | Pays the LLM cost once (§8.9) |
| Strict latency (tens of milliseconds), offline or edge | Small encoder | LLM round trips are too slow or unavailable |

> [!IMPORTANT]
> **Interview focus:** "You need to classify 5 million support tickets a day into 20 categories.
> What do you build?" A strong answer starts with an LLM to bootstrap labels and a baseline, measures
> the agreement between LLM labels and human labels, distills into a fine-tuned encoder for the
> high-volume path, and routes low-confidence cases to the LLM. Mention the evaluation set and the
> confidence interval you will report (§1.3).

---

## 2.14 Hands-On Labs

### Lab 2.1 — Tokenizer workbench

**Goal:** understand tokenization well enough to predict costs and spot tokenizer bugs.

1. Extend `ByteBPE` from §2.3 with GPT-2-style pre-tokenization. Split text with the `regex` package
   pattern `r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""` and run BPE
   within each chunk. Verify that cross-word merges such as `the l` disappear.
2. Train it with 512 merges on Tiny Shakespeare (the file from Lab 2.2). Report the compression ratio
   (bytes per token) and compare it with `o200k_base` on the same text.
3. Pick five languages your product could serve. Measure tokens per sentence for 20 parallel
   sentences with `o200k_base` and with Anthropic's `count_tokens`, and produce a table of relative
   cost against English.

**Deliverable:** `tokenizer_report.md` with your table and a one-paragraph recommendation.

### Lab 2.2 — A GPT from scratch

**Goal:** build, train and sample from a complete decoder-only transformer, and understand every line.

The model is a character-level GPT: the vocabulary is the 65 distinct characters of the Shakespeare
corpus. With characters instead of BPE tokens, the tokenizer is a two-line dictionary and all your
attention goes to the model. The three classes from §2.9 are repeated so that the file runs on its own.

```python
"""mini_gpt.py — a character-level GPT you can train on a laptop CPU in a few minutes."""
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64      # maximum context length T
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128         # model width d
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)    # fused Q, K, V projection
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)       # output projection W_O
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                           # each (B, T, C)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)               # (B, h, T, hd)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(                             # softmax(QK^T/sqrt(hd)) V
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                # merge heads
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.n_embd), MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))     # tokens exchange information (pre-norm residual)
        x = x + self.mlp(self.ln2(x))      # each token is processed independently
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)        # learned absolute positions
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight                      # weight tying
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))           # (B, T, C) + (T, C)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))                            # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])            # crop to the context window
            logits = logits[:, -1, :] / temperature                    # only the last position
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def main() -> None:
    torch.manual_seed(1337)
    path = Path("tinyshakespeare.txt")
    if not path.exists():
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    cfg = GPTConfig(vocab_size=len(chars))
    model = GPT(cfg)
    print(f"chars={len(text):,} vocab={len(chars)} params={sum(p.numel() for p in model.parameters()):,}")

    def get_batch(which: str, batch_size: int = 32):
        src = train_data if which == "train" else val_data
        ix = torch.randint(len(src) - cfg.block_size - 1, (batch_size,))
        x = torch.stack([src[i:i + cfg.block_size] for i in ix])
        y = torch.stack([src[i + 1:i + cfg.block_size + 1] for i in ix])    # targets shifted by one
        return x, y

    @torch.no_grad()
    def estimate_loss(iters: int = 50) -> dict[str, float]:
        model.eval()
        result = {}
        for which in ("train", "val"):
            losses = torch.tensor([model(*get_batch(which))[1].item() for _ in range(iters)])
            result[which] = losses.mean().item()
        model.train()
        return result

    max_steps, warmup = 2000, 100
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, max_steps) / max_steps)))
    t0 = time.time()
    for step in range(max_steps + 1):
        if step % 500 == 0:
            losses = estimate_loss()
            print(f"step {step:5d}  train {losses['train']:.3f}  val {losses['val']:.3f}  ({time.time() - t0:.0f}s)")
        if step == max_steps:
            break
        x, y = get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    start = torch.tensor([[stoi["\n"]]])
    sample = model.generate(start, max_new_tokens=300, temperature=0.8, top_k=20)[0].tolist()
    print("".join(itos[i] for i in sample))


if __name__ == "__main__":
    main()
```

Run it with `python mini_gpt.py`. It downloads the 1.1 MB corpus on first run. Expected output (the
timings came from a laptop CPU running other jobs; your sample text will differ):

```text
chars=1,115,394 vocab=65 params=809,856
step     0  train 4.208  val 4.203  (4s)
step   500  train 2.111  val 2.145  (115s)
step  1000  train 1.850  val 1.961  (205s)
step  1500  train 1.705  val 1.850  (302s)
step  2000  train 1.679  val 1.825  (412s)

So to good of my look fach, I the lades in my face.

AMIDUS:
She pirshow.

PULI&CET:
O he weart be but to feath, and my good hight:
Most a mine that with not he all brot of the sught.
But can do are and than, and me of tife the day,
As in hold hath is do noth with thrather as of the love
Thats to ev
```

**Walkthrough of the parts not covered in §2.9.**

- **Data.** `stoi` and `itos` are the whole tokenizer. `get_batch` samples 32 random windows of 64
  characters. The targets `y` are the same windows shifted one character to the right, so a single
  forward pass yields 64 next-character predictions per window: teacher forcing (§2.6) in its purest
  form.
- **Embeddings.** `tok_emb(idx) + pos_emb(pos)` adds a `(T, C)` position matrix to a `(B, T, C)`
  token tensor through broadcasting, the learned absolute scheme of §2.10.
- **Weight tying.** `self.lm_head.weight = self.tok_emb.weight` shares one matrix between input and
  output, saving 8,320 parameters here and many millions in larger models.
- **Initialization.** Normal with standard deviation 0.02 follows GPT-2. It matters more than it
  looks: on one batch, this model's initial loss is 4.21 with GPT-2 initialization but 83.1 with
  PyTorch's defaults, because the default $\mathcal{N}(0, 1)$ embedding table, tied to the output
  layer, produces huge initial logits.
- **Loss.** `logits.view(-1, vocab)` flattens batch and time so that `cross_entropy` (§1.3) treats
  all $32 \times 64 = 2{,}048$ predictions as one batch.
- **Training discipline.** AdamW with weight decay, warmup followed by cosine decay, and gradient
  clipping at 1.0: the recipe from §1.8, unchanged at billion-parameter scale.
- **Generation.** `generate` crops the context to `block_size`, because the position table has only
  64 rows. It takes the logits at the *last* position only, applies temperature and top-k filtering
  (§3.6 covers these properly), samples, appends, and repeats. Notice that it recomputes the whole
  window for every new character. Chapter 3's KV cache (§3.9) removes exactly that waste.

**Reading the results.**

- **The initial loss is a free sanity check.** An untrained model should predict roughly uniformly
  over 65 characters, a loss of $\ln 65 = 4.174$. The measured 4.208 is close. A starting loss far
  above $\ln V$ signals a bug, such as bad initialization or wrong targets.
- **The final validation loss of 1.825 nats per character** is a perplexity of $e^{1.825} \approx 6.2$:
  the model is about as uncertain as a choice among six equally likely characters, against 65 for
  the untrained model.
- **The train–validation gap** grows from 0.03 to 0.15 over training. That is mild overfitting, held in
  check by dropout and weight decay, and the signal to stop or regularize further with a larger model.
- **The sample** has learned format, not meaning: speaker names in capitals followed by a colon, line
  breaks at verse-like lengths, common words and plausible pseudo-words ("pirshow"). Larger models
  and more data are the path from here to fluent text. For reference, the nanoGPT repository reports
  a validation loss of about 1.47 for a 6-layer, 384-wide version of this model trained for about 3
  minutes on one A100 GPU.

#### Ablations: what the mask and the positions buy

Two one-line changes show why the causal mask and the position embeddings exist. Each was trained with
the same data, seed and optimizer as the full model:

```python
# Ablation A — in CausalSelfAttention.forward, let every position see the future:
y = F.scaled_dot_product_attention(q, k, v, is_causal=False,
                                   dropout_p=self.dropout if self.training else 0.0)

# Ablation B — after constructing the model, remove all position information:
model.pos_emb.weight.data.zero_()
model.pos_emb.weight.requires_grad_(False)
```

Measured results:

| Variant | Steps | Train loss | Validation loss | Generated text |
|---------|-------|------------|-----------------|----------------|
| Full model | 2,000 | 1.679 | 1.825 | Shakespeare-like format and words (above) |
| A: no causal mask | 400 | 0.212 | 0.221 | Almost entirely newlines, with a few scattered characters ("H", "e", "?", "!") |
| B: no position embeddings | 2,000 | 1.864 | 1.971 | Plausible format, weaker words: "COLIOUS: / A nd the father we worth for man..." |

The loss curve of ablation A is the more instructive one:

```text
[nomask] step     0  train 4.200  val 4.196
[nomask] step   100  train 2.523  val 2.531
[nomask] step   200  train 2.300  val 2.305
[nomask] step   300  train 0.277  val 0.285
[nomask] step   400  train 0.212  val 0.221
```

- **Without the mask, the loss becomes impossibly good.** A loss of 0.22 nats per character is a
  perplexity of about 1.25, far better than any real model of Shakespeare. Between steps 200 and 300
  the model discovers that the answer for position $i$ sits in its input at position $i + 1$, and it
  learns to copy. Validation loss collapses too, because the shortcut works on any text. Generation
  then fails completely, because at inference time the next character is not in the input. **A loss
  that looks too good is a leak.** The same instinct protects you from contaminated evaluation sets in
  Chapter 12.
- **Without position embeddings the model still works, only worse.** Validation loss rises by 0.15
  nats. The model is not order-blind, because the causal mask itself leaks position: the token at
  position $i$ attends over exactly $i$ tokens and can infer roughly where it is (Haviv et al., 2022).
  Fine-grained order still suffers, which is why production models use explicit schemes such as RoPE.

**Extensions** (Exercises 3–5 in §2.17): add grouped-query attention, swap learned positions for RoPE,
and replace the GELU MLP with SwiGLU. Each is a few lines and gives you the anatomy of a Llama-style
model, which Chapter 3 (§3.2) examines at full scale.

### Lab 2.3 — Encoder workbench

**Goal:** develop intuition for encoder representations and adaptation.

1. Repeat the contextual-embedding experiment of §2.12 for three more ambiguous words of your choice
   (for example "python", "spring", "charge"). Plot similarity by layer for same-sense and
   different-sense pairs.
2. Replace mean pooling with CLS pooling in the probe of §2.13. Predict the effect before you run it,
   then explain the result.
3. Vary the training set size (500, 2,000 and 8,000 sentences) for both the probe and fine-tuning.
   Plot accuracy with Wilson confidence intervals from `eval_stats.py` (Lab 1.4). At what size does
   fine-tuning clearly win?

**Deliverable:** a short notebook with plots and a three-sentence conclusion for each part.

---

## 2.15 Knowledge Checkpoint

Answer each question before expanding the solution.

<details>
<summary><strong>1.</strong> What is the shape of the attention-score tensor for batch 4, 8 heads and 1,024 tokens, and how much memory does one layer's scores take in FP16?</summary>

`(4, 8, 1024, 1024)`, which is $4 \times 8 \times 1024^2 = 33{,}554{,}432$ elements. At 2 bytes each that
is about 67 MB per layer if materialized. Fused kernels such as FlashAttention avoid storing it (§2.7).
</details>

<details>
<summary><strong>2.</strong> Why can a byte-level BPE tokenizer encode any string, and what does that cost?</summary>

Its base vocabulary is all 256 byte values, and every string has a UTF-8 byte representation, so
nothing is ever unknown. The cost is length: text that is poorly covered by learned merges, such as
rare scripts or emoji, falls back to one token per byte, which raises price and latency (§2.3).
</details>

<details>
<summary><strong>3.</strong> Why are <code>' hello'</code> and <code>'hello'</code> different tokens, and why should a prompt engineer care?</summary>

GPT-style pre-tokenizers attach the leading space to the word, so the space is part of the token.
Formatting differences such as a trailing space, a missing space or different capitalization
therefore change the token sequence the model sees, and can change its behaviour (§2.3).
</details>

<details>
<summary><strong>4.</strong> What exactly does the causal mask prevent, and why is it needed during training but not as a separate step during generation?</summary>

It prevents position $i$ from attending to positions $j > i$. During training the whole target
sequence is in the input (teacher forcing), so without the mask each position could read the very
token it must predict. During generation the future tokens do not exist yet. The same mask still
applies inside the model, but it changes nothing about which tokens are available (§2.7, Lab 2.2).
</details>

<details>
<summary><strong>5.</strong> Which sublayer of a transformer block moves information between token positions, and which processes each position independently?</summary>

Attention is the only place where information moves between positions. The MLP applies the same
function to each position's vector independently (§2.9).
</details>

<details>
<summary><strong>6.</strong> Why can GPT-2 not process a 1,025th token, while a RoPE model can at least run on longer inputs?</summary>

GPT-2 uses a learned position table with exactly 1,024 rows, so position 1,024 (zero-based) has no
vector. RoPE computes rotations from a formula for any position, so the model runs, but quality
degrades beyond the trained length unless frequencies are rescaled and the model is fine-tuned on
longer data (§2.10).
</details>

<details>
<summary><strong>7.</strong> A model has 32 layers, 8 key/value heads of dimension 128, and stores its KV cache in FP16. How large is the cache per token, and for an 8,192-token context?</summary>

Per token: $2 \text{ (K and V)} \times 32 \times 8 \times 128 \times 2 \text{ bytes} = 131{,}072$ bytes,
which is 128 KiB. For 8,192 tokens that is exactly 1 GiB per sequence. With 32 KV heads (full MHA) it
would be 4 GiB, which is why GQA matters (§2.8).
</details>

<details>
<summary><strong>8.</strong> In §2.12, why did CLS pooling make unrelated sentences look similar for <code>all-MiniLM-L6-v2</code>?</summary>

The model was fine-tuned with mean pooling, so only mean-pooled vectors were trained to reflect
semantic similarity. The CLS vector was never optimized for that purpose and keeps the anisotropic
geometry of pretrained representations. Always use the pooling a model was trained with.
</details>

<details>
<summary><strong>9.</strong> What does initializing an LSTM's forget-gate bias to a positive value accomplish?</summary>

It makes the forget gate start near 1, so the cell state, and the gradient flowing back through it,
is preserved across many steps from the beginning of training. In §2.5, a forget bias of 3 kept the
100-step gradient at about 0.2, against $10^{-22}$ with a bias of 0.
</details>

<details>
<summary><strong>10.</strong> In the §2.12 experiment, why is layer 0 misleading about word sense?</summary>

Layer 0 is the token embedding plus the position embedding, before any attention. The "bank" vectors
differ only by position there, so sentences where "bank" sits at similar positions look most similar,
regardless of meaning.
</details>

<details>
<summary><strong>11.</strong> When would you prefer a linear probe on frozen embeddings over full fine-tuning?</summary>

When labelled data is scarce, when one encoder (or one embedding API) must serve many tasks, when
training compute is constrained, or when you need many cheap task heads. Fine-tuning wins when there
is enough data for an important single task, as the 0.719 against 0.805 result in §2.13 shows.
</details>

---

## 2.16 Interview Questions

**Q1. Walk me through what happens between sending a prompt and receiving the first generated token.** *(Easy)*
The text is tokenized into IDs. Each ID is mapped to an embedding vector, and position information is
added (or applied inside attention, with RoPE). The sequence passes through $L$ transformer blocks,
each applying causal self-attention (mixing information across tokens) and an MLP (transforming each
token), with residual connections and normalization. The final hidden state at the *last* position
is projected to logits over the vocabulary. A decoding strategy (greedy or sampling) picks the token.
In serving systems this first forward pass over the whole prompt is called **prefill**; subsequent
tokens are produced one at a time in the **decode** phase, reusing cached keys and values.
*Follow-ups:* Which phase is compute-bound and which memory-bound? (§3.9, §3.11.) Why is the first
token's latency sensitive to prompt length?

**Q2. Why are attention scores divided by $\sqrt{d_k}$?** *(Easy)*
For random vectors with unit-variance components, the dot product's variance grows linearly with
$d_k$. Large scores saturate the softmax into near one-hot distributions, whose gradients are tiny.
Dividing by $\sqrt{d_k}$ keeps the score variance near 1 regardless of head size. Quote the
measurement: at $d = 1024$ the unscaled maximum weight averaged 0.95, against 0.16 scaled (§2.7).
*Follow-up:* How does this relate to softmax temperature?

**Q3. Compare BPE, WordPiece and Unigram tokenization.** *(Medium)*
BPE merges the most *frequent* adjacent pair repeatedly and encodes by replaying merges. WordPiece
merges the pair that most increases training likelihood and encodes greedily by longest match, with
`##` continuation markers. Unigram starts from a large vocabulary, prunes pieces by their effect on
likelihood, and encodes with Viterbi, optionally sampling segmentations. Byte-level BPE (GPT-2,
`tiktoken`) guarantees coverage of any input. SentencePiece is a library that implements BPE and
Unigram on raw text, treating spaces as symbols.
*Follow-up:* What is pre-tokenization and why does it matter?

**Q4. Our product's Japanese users cost three times as much per request as English users. Why, and what can we do?** *(Medium)*
Tokenizers trained mostly on English text cover other scripts with fewer merges, so the same content
needs more tokens; older OpenAI encodings needed twice as many tokens as `o200k_base` for the
Japanese sentence in §2.3. Options: measure per-language token counts with each candidate model,
since newer tokenizers are far more efficient for many languages; shorten prompts and system
instructions (for example, keep instructions in English when quality allows); cache shared prefixes
(§11.6); and route by cost-quality trade-offs. Present it with a measured table, not estimates.

**Q5. What does the causal mask do, and what happens if you train a decoder without it?** *(Medium)*
It stops each position from attending to later positions. Without it, the target for position $i$
is visible in the input at position $i+1$, so the model learns to copy rather than predict. Training
loss collapses towards zero, but generation fails, because at inference the future does not exist.
Lab 2.2 measures this.
*Follow-up:* What mask would you use for a prefix-LM, and why?

**Q6. Compare MHA, MQA and GQA.** *(Medium)*
MHA gives every query head its own key and value heads. MQA shares one K/V head across all query
heads, shrinking the KV cache by the number of heads at some cost to quality. GQA shares one K/V head
per *group* of query heads, keeping most of MHA's quality with most of MQA's memory savings. Give the
cache formula $2 \times L \times n_{kv} \times d_{\text{head}} \times \text{bytes}$ per token, and note
that the projection weights also shrink.
*Follow-up:* Why does the KV cache rather than the weights limit batch size at long contexts?

**Q7. Why do modern LLMs use pre-norm instead of post-norm?** *(Medium)*
Pre-norm normalizes the input of each sublayer and leaves the residual stream untouched, so the
identity path carries gradients cleanly through very deep stacks. It trains more stably, needs less
warmup, and tolerates higher learning rates. Post-norm can reach slightly better results when it
trains successfully but is fragile at depth. Pre-norm needs a final normalization layer.
*Follow-up:* What is RMSNorm and why do Llama-family models use it? (§1.10, §3.2.)

**Q8. Explain RoPE and why it is preferred over learned absolute positions.** *(Hard)*
RoPE rotates each pair of query and key dimensions by an angle proportional to the position, with
frequencies that vary across pairs. The dot product of a rotated query and key depends only on their
offset, so attention becomes relative-position-aware without any parameters (§2.10 shows identical
scores for offsets of 2 at positions 3, 10 and 500). It composes with KV caching, since cached keys
never need re-rotation, and its frequencies can be rescaled (position interpolation, NTK-aware
scaling, YaRN) for context extension with modest fine-tuning.
*Follow-ups:* Why is RoPE applied to Q and K but not V? What goes wrong beyond the trained length?

**Q9. Estimate the parameter count of a decoder with 24 layers, width 2,048 and a 50k vocabulary.** *(Medium)*
Blocks: $12 \times 24 \times 2048^2 \approx 1.21$ billion. Embeddings: $50{,}000 \times 2{,}048 \approx 102$
million, doubled if input and output embeddings are untied. Total about 1.3 billion (about 1.4 billion
untied). Then convert to memory: about 2.6 GB of weights in BF16 (§1.8, §3.3).
*Follow-up:* How do SwiGLU and GQA change the per-block constant?

**Q10. When would you deploy an encoder-only model rather than calling an LLM?** *(Medium)*
For high-volume classification, routing, PII detection and guardrails, reranking (cross-encoders) and
embeddings: tasks with a fixed output space where a small fine-tuned encoder matches the LLM's
accuracy at a tiny fraction of the cost and latency, and can run on a CPU inside your own network.
Use the LLM to bootstrap labels and to handle low-confidence cases.

**Q11. Why do vanilla RNNs suffer from vanishing gradients, and how do LSTMs help?** *(Medium)*
Backpropagation through time multiplies one Jacobian per step; when their norms are below one the
product shrinks exponentially. The LSTM's cell state is updated *additively*, with a derivative along
that path equal to the forget gate, so when the gate stays near 1 the gradient passes through almost
unchanged. Positive forget-bias initialization makes this the default from the start of training.
Mention the measured collapse from $10^{-1}$ to exactly 0 over 100 steps for a vanilla RNN (§2.5).

**Q12. What does "self-attention is permutation-equivariant" mean, and what are the consequences?** *(Hard)*
Permuting the input tokens permutes the outputs identically and changes nothing else, so attention
alone cannot tell word orders apart. Position information must be injected, which is why the choice
of positional scheme affects length generalization. A consequence for retrieval: an order-insensitive
pooling of token vectors loses order information unless the encoder's positional signal has already
been mixed into each token's vector.
*Follow-up:* Does the causal mask make positional encodings unnecessary? (Partly; some research shows
decoders without explicit positions can infer them, but practical LLMs still use RoPE.)

**Q13. A teammate fed raw BERT `[CLS]` vectors into a vector database and retrieval is poor. Diagnose it.** *(Medium)*
Raw pretrained BERT was never trained for sentence similarity: its vectors are anisotropic, so
unrelated sentences score high, and the CLS vector was trained for next-sentence prediction, not
semantic similarity. Use a sentence-embedding model trained contrastively (Sentence-BERT lineage)
with its configured pooling, normalize the vectors, and evaluate retrieval with labelled query–document
pairs (Chapter 5).

**Q14. What are the trade-offs between a linear probe and full fine-tuning?** *(Medium)*
A probe is cheap, fast, reuses one frozen encoder for many tasks, and cannot cause catastrophic
forgetting, but it is limited by features not trained for the task. Full fine-tuning adapts every
layer and usually wins with enough data (0.805 against 0.719 in §2.13), at the cost of compute, one
model copy per task, and forgetting risk. Parameter-efficient methods such as LoRA sit between the two
(Chapter 8).

---

## 2.17 Exercises

1. **Pre-tokenization.** Complete Lab 2.1, step 1. Report how many of your first 50 merges cross word
   boundaries before and after adding the regex.
2. **Mask combinatorics.** Implement a function that builds the combined causal-plus-padding mask for
   a left-padded batch. Reproduce the fully-masked-row `NaN`, then fix it two ways: by masking
   outputs, and with SDPA's boolean `attn_mask`.
3. **GQA in the mini-GPT.** Add an `n_kv_head` setting to `CausalSelfAttention` (use
   `enable_gqa=True`). Train with 4, 2 and 1 KV heads for 2,000 steps. Report parameters, validation
   loss and the KV-cache size per token for each.
4. **RoPE in the mini-GPT.** Replace the learned position table with RoPE applied to Q and K. Train
   it, then evaluate validation loss on 128-character windows, twice the training length. The
   learned-position model cannot run on such windows at all; how much does the RoPE model's loss
   degrade, and at which positions?
5. **SwiGLU.** Replace the GELU MLP with SwiGLU at matched parameter count (hidden width
   $\approx \tfrac{8}{3}d$, rounded to a multiple of 64). Compare validation loss after 2,000 steps.
6. **Cost model.** Using `tiktoken` and the token-counting API, estimate the monthly input-token
   volume of a support assistant handling 50,000 conversations per day across English, Spanish and
   Hindi with a 600-token system prompt. Show how much prompt caching of the system prompt would save
   under your provider's published caching prices.
7. **Embedding artifacts.** Re-run the Word2Vec experiment of §2.4 after removing speaker-label lines
   (lines ending with a colon). How do the neighbours of "king" change? Relate the result to
   boilerplate removal before embedding documents for RAG.
8. **Parameter audit.** Load the configuration (not the weights) of an open model with GQA and SwiGLU,
   such as a Qwen or Llama checkpoint, with `AutoConfig.from_pretrained`. Instantiate the model on the
   `meta` device and count parameters per component. Explain every difference from the $12Ld^2$
   estimate.

---

## 2.18 References and Further Reading

**Courses, books and code**
- Stanford CS224N, *Natural Language Processing with Deep Learning*: https://web.stanford.edu/class/cs224n/
- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (video): https://www.youtube.com/watch?v=kCc8FmEb1nY
- Andrej Karpathy, *nanoGPT*: https://github.com/karpathy/nanoGPT
- Andrej Karpathy, *minbpe* (minimal BPE implementations): https://github.com/karpathy/minbpe
- Jay Alammar, *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/
- Harvard NLP, *The Annotated Transformer*: https://nlp.seas.harvard.edu/annotated-transformer/
- Hugging Face *LLM Course*: https://huggingface.co/learn/llm-course
- Hugging Face *Tokenizers* documentation: https://huggingface.co/docs/tokenizers
- OpenAI `tiktoken`: https://github.com/openai/tiktoken
- Anthropic token counting: https://docs.claude.com/en/docs/build-with-claude/token-counting
- PyTorch `scaled_dot_product_attention`: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- Unicode Standard Annex #15, *Unicode Normalization Forms*: https://unicode.org/reports/tr15/
- Rich Sutton, *The Bitter Lesson* (2019): http://www.incompleteideas.net/IncIdeas/BitterLesson.html

**Tokenization**
- Sennrich, Haddow and Birch, *Neural Machine Translation of Rare Words with Subword Units* (2016): https://arxiv.org/abs/1508.07909
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019): https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Kudo, *Subword Regularization* (Unigram LM, 2018): https://arxiv.org/abs/1804.10959
- Kudo and Richardson, *SentencePiece* (2018): https://arxiv.org/abs/1808.06226
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages* (2023): https://arxiv.org/abs/2305.15425
- Land and Bartolo, *Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models* (2024): https://arxiv.org/abs/2405.05417

**Word embeddings**
- Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* (2013): https://arxiv.org/abs/1301.3781
- Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013): https://arxiv.org/abs/1310.4546
- Pennington, Socher and Manning, *GloVe: Global Vectors for Word Representation* (EMNLP 2014): https://aclanthology.org/D14-1162/ (pretrained vectors: https://nlp.stanford.edu/projects/glove/)
- Bojanowski et al., *Enriching Word Vectors with Subword Information* (FastText, 2017): https://arxiv.org/abs/1607.04606
- Bolukbasi et al., *Man is to Computer Programmer as Woman is to Homemaker?* (2016): https://arxiv.org/abs/1607.06520
- Caliskan, Bryson and Narayanan, *Semantics derived automatically from language corpora contain human-like biases* (2017): https://arxiv.org/abs/1608.07187
- Nissim, van Noord and van der Goot, *Fair is Better than Sensational* (2020): https://arxiv.org/abs/1905.09866

**Recurrent networks and attention**
- Hochreiter and Schmidhuber, *Long Short-Term Memory* (1997): https://doi.org/10.1162/neco.1997.9.8.1735
- Cho et al., *Learning Phrase Representations using RNN Encoder–Decoder* (GRU, 2014): https://arxiv.org/abs/1406.1078
- Sutskever, Vinyals and Le, *Sequence to Sequence Learning with Neural Networks* (2014): https://arxiv.org/abs/1409.3215
- Bahdanau, Cho and Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2014): https://arxiv.org/abs/1409.0473
- Luong, Pham and Manning, *Effective Approaches to Attention-based Neural Machine Translation* (2015): https://arxiv.org/abs/1508.04025
- Jozefowicz, Zaremba and Sutskever, *An Empirical Exploration of Recurrent Network Architectures* (2015): https://proceedings.mlr.press/v37/jozefowicz15.html

**Transformers**
- Vaswani et al., *Attention Is All You Need* (2017): https://arxiv.org/abs/1706.03762
- Xiong et al., *On Layer Normalization in the Transformer Architecture* (2020): https://arxiv.org/abs/2002.04745
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA, 2019): https://arxiv.org/abs/1911.02150
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models* (2023): https://arxiv.org/abs/2305.13245
- Shazeer, *GLU Variants Improve Transformer* (2020): https://arxiv.org/abs/2002.05202
- Jiang et al., *Mixtral of Experts* (2024): https://arxiv.org/abs/2401.04088
- Press and Wolf, *Using the Output Embedding to Improve Language Models* (weight tying, 2017): https://arxiv.org/abs/1608.05859
- Dao et al., *FlashAttention* (2022): https://arxiv.org/abs/2205.14135
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021): https://arxiv.org/abs/2104.09864
- Press, Smith and Lewis, *Train Short, Test Long* (ALiBi, 2021): https://arxiv.org/abs/2108.12409
- Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation* (2023): https://arxiv.org/abs/2306.15595
- Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (2023): https://arxiv.org/abs/2309.00071
- Gu and Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023): https://arxiv.org/abs/2312.00752
- Haviv et al., *Transformer Language Models without Positional Encodings Still Learn Positional Information* (2022): https://arxiv.org/abs/2203.16634

**Model families and transfer learning**
- Devlin et al., *BERT* (2018): https://arxiv.org/abs/1810.04805
- Liu et al., *RoBERTa* (2019): https://arxiv.org/abs/1907.11692
- Clark et al., *ELECTRA* (2020): https://arxiv.org/abs/2003.10555
- Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5, 2019): https://arxiv.org/abs/1910.10683
- Lewis et al., *BART* (2019): https://arxiv.org/abs/1910.13461
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3, 2020): https://arxiv.org/abs/2005.14165
- Turc et al., *Well-Read Students Learn Better* (the compact BERT models, 2019): https://arxiv.org/abs/1908.08962
- Reimers and Gurevych, *Sentence-BERT* (2019): https://arxiv.org/abs/1908.10084
- Ethayarajh, *How Contextual are Contextualized Word Representations?* (2019): https://arxiv.org/abs/1909.00512
- Tenney, Das and Pavlick, *BERT Rediscovers the Classical NLP Pipeline* (2019): https://arxiv.org/abs/1905.05950

**Interpretability** *(RESEARCH)*
- Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021): https://transformer-circuits.pub/2021/framework/index.html
- Olsson et al., *In-context Learning and Induction Heads* (2022): https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
- Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories* (2021): https://arxiv.org/abs/2012.14913

---

**Next:** [Chapter 3 — Large Language Models](03_Large_Language_Models.md), which scales the mini-GPT
up to real LLMs: how they are pretrained and aligned, how much memory they need, how they decode, and
how they are served efficiently.
