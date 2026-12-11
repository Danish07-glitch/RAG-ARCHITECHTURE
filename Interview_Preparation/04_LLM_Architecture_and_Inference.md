# Interview Preparation 04 — LLM Architecture and Inference

> **Questions Q1–Q30** · Chapters 2 and 3 · Roadmap weeks 3–6 · Difficulty: *(Easy)*, *(Medium)*, *(Hard)*
>
> These are representative questions of the kind asked in GenAI engineering interviews. None is
> attributed to a company. The numbers in the answers come from formulas shown in the answer or from the
> course's own runs, with the section that produced them.

**How to use this file.** Read the question, answer it aloud in 60 to 90 seconds, then read the model
answer and the follow-up. The model answers are deliberately short: they are what a strong candidate says
first, not everything there is to know. Each ends with **Go deeper**, the section and chapter question
where the full explanation lives. If an answer surprises you, study that section before drilling the
question again.

---

## Tokenization, Attention and the Transformer (Q1–Q10)

**Q1. What is a token, and why does an LLM not read characters or words?** *(Easy)*

A token is a unit from the model's fixed vocabulary, usually a frequent word or a piece of one, learned by
an algorithm such as byte-level BPE. Characters would make sequences several times longer, and attention's
cost grows with sequence length. Whole words would need an enormous vocabulary and still miss new words.
Subwords are the compromise: common words are one token, rare words split into pieces, and byte-level
fallback means no input is ever unknown. Everything you pay for (cost, latency, context length) is counted
in tokens: an English sentence of 65 characters was 12 tokens in §2.3, about 5 characters per token.

- *Follow-up:* Why are some languages more expensive? (The vocabulary was learned mostly from English
  text; a Hindi sentence took 59 tokens under `r50k_base` and 13 under `o200k_base`, §2.3.)
- **Go deeper:** §2.3 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q3 and Q4.

**Q2. Why do LLMs struggle to count the letters in a word or reverse a string?** *(Easy)*

The model never sees the letters. "strawberry" reaches it as one to three token ids, and the spelling of
each token is something it must have memorized indirectly from training text. Counting and reversing are
character-level operations on an input that is not character-level. Numbers have the same problem: recent
encodings split digit runs into groups of at most three, so long arithmetic is done on chunks. The
engineering answer is not a better prompt but a tool: let the model call code for string and arithmetic
operations.

- *Follow-up:* Would a character-level model fix it? (For this task, yes, at the price of much longer
  sequences for everything else.)
- **Go deeper:** §2.3 · Chapter 9, §9.3 (tools).

**Q3. Explain self-attention in four sentences.** *(Easy)*

Each token's vector is projected into a query, a key and a value. The query of each token is compared with
the keys of all tokens it may attend to, by scaled dot products, and a softmax turns the scores into
weights that sum to one. The token's output is the weighted sum of the values. Several heads do this in
parallel with different projections, so that each can track a different relationship.

- *Follow-up:* What does the causal mask add? (Scores for future positions are set to $-\infty$ before the
  softmax, so a token cannot see what comes after it.)
- **Go deeper:** §2.7, §2.8 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q2 and Q5.

**Q4. How does the cost of attention grow with sequence length, and what do long-context models do about
it?** *(Medium)*

For a prompt of $n$ tokens, the score matrix has $n^2$ entries per head and layer, so prefill compute
grows quadratically. FlashAttention computes it in tiles without materializing the matrix, which removes
the quadratic *memory* traffic but not the quadratic arithmetic. During generation, each new token attends
to all cached keys, so decode cost and KV-cache memory grow linearly with context. Long-context models
combine efficient kernels with architectural limits: sliding-window layers that see only the last $W$
tokens, grouped-query attention for a smaller cache, and position encodings extended by continued training
on long documents.

- *Follow-up:* Why does a long prompt hurt time to first token more than time per output token? (Prefill
  does the quadratic work once; each decode step only adds one row.)
- **Go deeper:** §2.7, §3.4, §3.9, §3.11.

**Q5. Why does a transformer use several attention heads rather than one large one?** *(Easy)*

One softmax produces one weighting over the context, so a single head must average every relationship it
cares about into one distribution. Several heads, each with its own lower-dimensional projections, can
attend to different positions at once: one to the previous token, one to a matching bracket, one to the
subject of the sentence. The total cost is about the same as one full-width head, because the head
dimension shrinks as the number of heads grows.

- *Follow-up:* What are MQA and GQA? (Heads share key and value projections, one set for all heads or one
  per group, which shrinks the KV cache.)
- **Go deeper:** §2.8 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q6.

**Q6. What do residual connections and normalization do in a transformer?** *(Medium)*

Each sublayer adds its output to its input, $x + f(x)$, so information and gradients have a direct path
through dozens of layers; without it, deep stacks are very hard to train. Normalization keeps the scale of
the activations stable. Modern LLMs normalize *before* each sublayer (pre-norm) and use RMSNorm, which
divides by the root mean square without subtracting the mean. Pre-norm leaves the residual path untouched,
which makes training stable without long learning-rate warmups.

- *Follow-up:* What breaks in post-norm at depth? (Gradients near the input shrink, and training needs
  careful warmup to avoid diverging.)
- **Go deeper:** §2.9 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q7.

**Q7. Where do a transformer's parameters live?** *(Medium)*

Mostly in the feed-forward (MLP) blocks. In the classic layout, attention has four $d \times d$ matrices
($4d^2$) and the MLP two $d \times 4d$ matrices ($8d^2$), so the MLP holds two thirds of each layer.
Modern models push this further. Llama 3 8B, with $d = 4096$, an MLP width of 14,336 and SwiGLU's three
matrices, has $3 \times 4096 \times 14336 \approx 176$ M MLP parameters per layer. Its attention, with 8
key-value heads of 128 dimensions for 32 query heads, has about 42 M. The embedding matrix adds vocabulary
× $d$, which matters for small models.

- *Follow-up:* Why does it matter? (Weight memory and per-token compute follow the parameter count; LoRA
  on all linear layers adapts the MLPs too, §8.6.)
- **Go deeper:** §2.9, §3.2, §3.3 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q9.

**Q8. What does "decoder-only" mean, and why did it win for LLMs?** *(Medium)*

A decoder-only model is a stack of causally masked self-attention blocks trained to predict the next
token. Encoder-only models (BERT) see the whole input in both directions and suit classification and
embeddings; encoder-decoder models (T5) map an input sequence to an output sequence. Decoder-only won for
general LLMs because one objective on raw text scales simply, every task can be phrased as continuing
text, and the KV cache makes generation efficient. Encoders remain the right tool for embeddings and cheap
classifiers.

- *Follow-up:* When would you deploy an encoder instead of calling an LLM? (High-volume classification or
  retrieval embeddings: milliseconds on a CPU.)
- **Go deeper:** §2.11 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q10.

**Q9. How does a model turn its last hidden state into the next token?** *(Easy)*

The final hidden vector of the last position is multiplied by the output matrix (often the transposed
input embedding matrix, "tied" weights) to give one logit per vocabulary entry. A softmax turns the logits
into probabilities, and the decoding strategy picks a token: the most likely one, or a sample after
temperature and truncation. That token is appended and the process repeats.

- *Follow-up:* How can you use the logits directly? (Score fixed answers, such as class labels, by their
  probabilities instead of generating text, as Chapter 4 and §8.10 do for TREC.)
- **Go deeper:** §3.5, §3.6.

**Q10. Why can a transformer train on every position at once but must generate one token at a time?**
*(Medium)*

In training, the whole target text is known, so the model reads it all in one pass and predicts every next
token in parallel, with the causal mask hiding the future from each position (teacher forcing). In
generation, the next token does not exist until the model has produced it, so each new token needs another
forward pass. The KV cache keeps the keys and values of earlier tokens so that each step computes only the
new one.

- *Follow-up:* What is exposure bias? (In training the model always sees correct prefixes; at generation
  it conditions on its own possibly wrong tokens, so errors can compound.)
- **Go deeper:** §2.9, §2.14, §3.9.

---

## Architecture, Memory, Context and Decoding (Q11–Q20)

**Q11. How much memory does it take to serve a 70B model?** *(Medium)*

Start with the weights: 70 B parameters × 2 bytes in BF16 is 140 GB, two 80 GB GPUs at least. In 4 bits
with scales (about 4.5 bits per weight), it is about 39 GB, one 48 or 80 GB GPU. Then the KV cache: for
Llama 3 70B (80 layers, 8 key-value heads of 128 dimensions), $2 \times 80 \times 8 \times 128 \times 2$
bytes = 320 KiB per token, so 2.5 GiB per 8k-token conversation in BF16. Twenty such conversations need 50
GiB of cache on top of the weights. Say the formula first; the numbers follow.

- *Follow-up:* What if the GPUs are 24 GB cards? (Tensor parallelism across several, or a smaller model;
  the cache, not the weights, often decides the count.)
- **Go deeper:** §3.3, §3.9 · [Chapter 3](../03_Large_Language_Models.md), Q2 and Q18.

**Q12. Why does grouped-query attention matter so much for serving?** *(Medium)*

The KV cache stores keys and values for every key-value head. With 32 query heads sharing 8 key-value
heads, the cache is a quarter of the size it would be with one key-value head per query head. Since the
cache, not the weights, usually limits how many conversations fit on a GPU, GQA roughly quadruples the
concurrent batch at long contexts, and with it throughput. The quality cost is small, which is why nearly
every recent open model uses it.

- *Follow-up:* What does MLA do differently? (DeepSeek's multi-head latent attention caches one compressed
  latent vector per token and reconstructs keys and values from it.)
- **Go deeper:** §3.2, §3.9 · [Chapter 3](../03_Large_Language_Models.md), Q5.

**Q13. What limits a model's usable context length?** *(Medium)*

Four things. The length the model was trained on, since position encodings do not extrapolate far without
extension. Memory, because the KV cache grows linearly with context. Prefill compute, which grows
quadratically. And quality: models use information at the start and end of a long context better than in
the middle ("lost in the middle"), so a document placed in a 100k-token prompt may be ignored even though
it fits. The advertised window is a limit, not a promise of equal use.

- *Follow-up:* How do you test it for your use case? (Plant the needed fact at different depths of
  realistic contexts and measure answers, not just retrieval of a planted string.)
- **Go deeper:** §3.4, §6.12, §6.21 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q13.

**Q14. Does a million-token context window make RAG unnecessary?** *(Medium)*

No, for most products. Long context costs money and latency on every request: you pay for every token you
send, and prefill time grows with it. It cannot filter documents per user, it degrades in the middle of
long inputs, and corpora larger than the window still need selection. Long context is excellent when the
relevant material is one large, known document set, such as a contract or a codebase, and it combines well
with RAG: retrieve generously, then let the model read more. Decide by measuring both on your questions.

- *Follow-up:* What does prompt caching change? (It cuts the cost and latency of a repeated long prefix,
  which makes "load the whole manual" more attractive for repeated questions on the same document.)
- **Go deeper:** §6.21, §11.6 · [Chapter 6](../06_Retrieval_Augmented_Generation.md), Q1.

**Q15. What does temperature do mathematically?** *(Easy)*

It divides the logits before the softmax: $p_i = e^{z_i/T} / \sum_j e^{z_j/T}$. Below 1 it sharpens the
distribution toward the top token, and as $T \to 0$ it becomes greedy decoding. Above 1 it flattens the
distribution and moves probability into the tail, which is why high temperatures without truncation
produce word salad. Truncation methods (top-k, top-p, min-p) then cut the tail; min-p keeps text fluent at
higher temperatures because its threshold scales with the top token's probability.

- *Follow-up:* Why are two runs at temperature 0 sometimes different? (Batching and floating-point
  non-associativity change logits slightly, enough to flip near-ties.)
- **Go deeper:** §3.5, §3.6 · [Chapter 3](../03_Large_Language_Models.md), Q7 and Q8.

**Q16. What are log-probabilities useful for in production?** *(Medium)*

They turn a generator into a scorer. For classification, compare the probabilities of the label tokens
instead of parsing free text, which removes format errors. Chapter 4 and §8.10 score TREC labels this way.
They give a confidence signal for routing low-confidence cases to a person or a larger model, a way to
flag low-probability spans in an answer for verification, and the raw material for calibration
measurements. Not every API exposes them, and reasoning models often do not.

- *Follow-up:* Are LLM probabilities calibrated? (Often not, especially after preference tuning; measure
  calibration on your data before using them as thresholds.)
- **Go deeper:** §3.5, §3.8, §4.3.

**Q17. How does a model know when to stop generating?** *(Easy)*

It generates a special end-of-turn token, such as `<|im_end|>` for Qwen, which it learned to produce at
the end of replies during fine-tuning. The runtime also stops on configured stop sequences and on the
`max_tokens` limit. Always check the reason the generation finished: a reply cut off by the limit looks
like a complete reply to downstream code. In fine-tuning, the end-of-turn token must be inside the loss
mask, or the model never learns to stop.

- *Follow-up:* How would you detect truncation in an API response? (The finish reason, such as `length` or
  `max_tokens`, instead of a normal stop.)
- **Go deeper:** §3.6, §8.3.

**Q18. What sets the speed of token generation on a GPU at batch size 1?** *(Medium)*

Memory bandwidth. Each decode step reads every weight once to produce one token per sequence, while doing
only about two operations per weight, so the GPU waits on memory. An upper bound is bandwidth divided by
the bytes of the weights: an 8B model in BF16 is 16 GB, and at about 2 TB/s (an A100 80 GB) that is at
most about 125 tokens per second. Quantizing the weights to 4 bits raises the bound about fourfold.
Batching amortizes each weight read over many sequences, which is why throughput rises with batch size
until compute becomes the limit.

- *Follow-up:* What did batching do on a CPU in §3.11? (A decode step for 16 sequences took 2.3 times as
  long as for one, so throughput rose 7.1 times, while each user's time per token went from 72 to 161 ms.)
- **Go deeper:** §3.11 · [Chapter 3](../03_Large_Language_Models.md), Q6 and Q13.

**Q19. What is a chat template, and what goes wrong when it is wrong?** *(Medium)*

A chat template is the exact text format, written as a Jinja template shipped with the tokenizer, that
turns a list of messages into tokens: role markers, special tokens, where the system prompt goes, how a
tool call is written. The model was post-trained on that format, so any deviation produces inputs it has
never seen. The symptoms are quiet: worse quality, replies that do not stop, ignored system prompts.
Always render with the tokenizer's `apply_chat_template`, and use exactly the same template and system
prompt to fine-tune and to serve.

- *Follow-up:* What did removing the instruction cost the TREC adapter? (Accuracy fell from 0.974 to
  0.656, §8.12.)
- **Go deeper:** §3.4, §8.3, §8.12.

**Q20. How are models extended to longer contexts after pretraining?** *(Hard)*

Most models use RoPE, which encodes position as a rotation of query and key pairs at fixed frequencies.
Context extension rescales those rotations so that longer positions fall into the range the model learned:
position interpolation compresses all positions, NTK-aware scaling changes the frequency base, and YaRN
treats frequencies differently by band and adjusts attention temperature. A short continued training on
long documents then adapts the model. Without that training, scaling alone degrades quality.

- *Follow-up:* Why is the "effective" context often shorter than the advertised one? (Training data rarely
  needs reasoning across the whole length, so use of distant information stays weaker.)
- **Go deeper:** §2.10, §3.4 · [Chapter 2](../02_Deep_Learning_and_NLP.md), Q8.

---

## Alignment, Hallucination, Serving and Benchmarks (Q21–Q30)

**Q21. What does post-training add to a base model?** *(Easy)*

A base model continues text; it does not follow instructions or hold a conversation. Supervised
fine-tuning on instruction-reply conversations teaches the chat format and instruction following.
Preference optimization (RLHF, DPO) shapes which replies the model prefers: helpful, safe, in a certain
style. Reinforcement learning with verifiable rewards trains reasoning on tasks whose answers can be
checked. Most of the model's knowledge still comes from pretraining; post-training mostly decides how it
is used.

- *Follow-up:* When would you fine-tune a base model rather than an instruct model? (Continued pretraining
  on domain text, or a chat format of your own.)
- **Go deeper:** §3.7, §8.2 · [Chapter 3](../03_Large_Language_Models.md), Q9 and Q10.

**Q22. What is reward hacking, and how do you catch it?** *(Medium)*

Reward hacking is a policy earning a high reward without doing the task the reward was meant to measure. A
learned reward model has blind spots, such as a preference for length or confident tone, and a program
that checks too little, such as a format check, can be satisfied without the content. You catch it by
reading samples throughout training, not only the reward curve, by evaluating on held-out tasks with
independent metrics, and, in RLHF, by limiting how far the policy may drift from the reference model.

- *Follow-up:* What did DPO teach when the preference pairs differed only in length? (Length: replies fell
  from 64.9 to 10.0 words, and content went with them, §8.11.)
- **Go deeper:** §3.7, §8.11.

**Q23. How do you measure hallucination in your own product?** *(Medium)*

Define it first: unsupported claims relative to the provided sources (groundedness), or false claims about
the world (factuality). For a RAG product, measure groundedness: split answers into claims and check each
against the retrieved passages, with an NLI model or a judge validated against human labels. Track the
abstention rate alongside it, since a model that refuses everything never hallucinates. Run it offline on
a golden set before release and on sampled traffic after it.

- *Follow-up:* Why not just ask the model whether it hallucinated? (Self-assessment is unreliable;
  verification needs evidence from outside the model.)
- **Go deeper:** §3.8, §6.14, §12.8 · [Chapter 3](../03_Large_Language_Models.md), Q11.

**Q24. What is prefix caching, and how do you design prompts to benefit from it?** *(Medium)*

If many requests start with the same tokens, such as a long system prompt or a shared document, the server
can keep the KV cache of that prefix and skip its prefill. Engines such as vLLM do it automatically, and
providers offer it as prompt caching, usually at a discount on the cached tokens. It only matches exact
prefixes, so put the stable parts first (system prompt, tools, shared documents) and the variable parts
(user question, retrieved passages) last. A timestamp at the top of the system prompt silently disables
it.

- *Follow-up:* What does it save? (Prefill time, so time to first token, and input-token cost; it does not
  speed up decoding.)
- **Go deeper:** §3.11, §11.6, §11.17.

**Q25. What is PagedAttention, and why does it raise throughput?** *(Medium)*

Without it, a server reserves one contiguous block of KV-cache memory per request, sized for the maximum
length, and most of that reservation is wasted. PagedAttention, introduced by vLLM, stores the cache in
fixed-size blocks, like virtual-memory pages, allocated as the sequence grows. Less waste means more
sequences fit in memory at once, and since decode throughput grows with batch size, throughput rises.
Blocks can also be shared between requests with a common prefix.

- *Follow-up:* What is continuous batching? (New requests join the running batch at any decode step
  instead of waiting for the whole batch to finish.)
- **Go deeper:** §3.9, §3.11 · [Chapter 3](../03_Large_Language_Models.md), Q13.

**Q26. Compare weight-only quantization with quantizing weights and activations.** *(Hard)*

Weight-only quantization (for example 4-bit weights with 16-bit activations, W4A16) stores weights in few
bits and dequantizes them inside each matrix multiplication. It cuts memory and speeds up decode, which is
memory-bound, but not prefill, which is compute-bound. Quantizing activations too (W8A8, or FP8 on recent
GPUs) lets the matrix multiplications themselves run in low precision, which speeds up compute-bound work
such as prefill and large batches. Activations have outliers that make them harder to quantize, which is
what methods like SmoothQuant address.

- *Follow-up:* Which would you pick for a chat service with long prompts? (FP8 weights and activations if
  the hardware supports it, since prefill dominates; otherwise W4A16 when memory is the constraint.)
- **Go deeper:** §3.10, §3.11 · [Chapter 3](../03_Large_Language_Models.md), Q12.

**Q27. How do you choose the quantization level for a deployment?** *(Medium)*

Evaluate candidates on your own task, not only perplexity. In §3.10, per-row INT8 changed a small model's
perplexity by 0.3%, while the best naive INT4 variant raised it by 29%. In §8.14, the fine-tuned TREC
model kept its accuracy in NF4 (0.982 against 0.974 unquantized) but collapsed to 0.490 with evenly spaced
int4 levels at the same 4 bits, damage that perplexity had understated. Start with 8-bit as the safe
default, try calibrated 4-bit methods (AWQ, GPTQ, GGUF K-quants) when memory requires it, and ship only
what passes the task evaluation.

- *Follow-up:* Do larger models tolerate quantization better? (Generally yes, but measure; the course's
  results come from small models.)
- **Go deeper:** §3.10, §8.7, §8.14.

**Q28. What knobs trade latency against throughput in a serving engine?** *(Medium)*

The maximum number of concurrent sequences: more sequences raise throughput and slow each user's tokens.
Chunked prefill: splitting long prompts keeps decode steps of other users smooth at some cost to the long
request's time to first token. Tensor parallelism: more GPUs per replica lower latency but add
communication. Speculative decoding: lower latency at small batch sizes, less benefit when the GPU is
already busy. Quantization usually helps both. Tune against explicit targets for time to first token and
time per output token at your real traffic mix.

- *Follow-up:* When does speculative decoding stop helping? (At large batches, where the GPU is
  compute-bound and verifying draft tokens is no longer free.)
- **Go deeper:** §3.11, §11.11 · [Chapter 3](../03_Large_Language_Models.md), Q14.

**Q29. What is benchmark contamination, and how does it affect model selection?** *(Medium)*

Contamination means test items, or close paraphrases, were in the model's training data, so its score
measures memory rather than ability. Public benchmarks circulate on the web, which makes some
contamination likely for any large crawl. Signs include much higher scores on old benchmark versions than
on fresh ones. For model selection, treat public scores as a shortlist filter and decide on your own
evaluation set, built from your inputs and never published.

- *Follow-up:* How can a benchmark resist contamination? (Use problems published after the model's
  training cutoff, as LiveCodeBench does, or keep the test set private.)
- **Go deeper:** §3.12, §12.3 · [Chapter 3](../03_Large_Language_Models.md), Q15.

**Q30. How do you read a leaderboard score?** *(Medium)*

Ask five questions. Which prompt format and how many shots? Scores move several points with formatting.
Which metric, and how was the answer extracted? How many items, and what is the confidence interval? On
500 items, a 95% interval is about ±4 points near 60%. Could the test set be contaminated? And does the
benchmark resemble your task? A two-point lead on a general benchmark rarely predicts which model is
better for your product; a paired comparison on your own data does.

- *Follow-up:* How many evaluation items do you need to detect a 3-point difference? (Usually hundreds to
  thousands; a paired test on the same items needs far fewer than comparing two independent intervals.)
- **Go deeper:** §1.3, §3.12, §12.4 · [Chapter 3](../03_Large_Language_Models.md), Q15.

---

## Self-Check

| If you struggled with | Study | Then drill |
|---|---|---|
| Q1–Q2 (tokens) | §2.3 | Chapter 2, Q3–Q4 |
| Q3–Q10 (attention and the block) | §2.7–2.11 | Chapter 2, Q2, Q5–Q9 |
| Q11–Q14 (memory and context) | §3.3, §3.4, §3.9 | Chapter 3, Q2, Q5, Q17, Q18 |
| Q15–Q20 (decoding and templates) | §3.5, §3.6, §8.3 | Chapter 3, Q7–Q8 |
| Q21–Q23 (alignment and hallucination) | §3.7, §3.8, §12.8 | Chapter 3, Q9–Q11 |
| Q24–Q28 (serving and quantization) | §3.10, §3.11 | Chapter 3, Q6, Q12–Q14 |
| Q29–Q30 (benchmarks) | §3.12, §12.3–12.4 | Chapter 3, Q15 |
