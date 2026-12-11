# Course Roadmap — 26 Weeks to Job-Ready

> **Duration:** 26 weeks at 10–12 hours a week, plus an optional five-week extension · **Starting point:**
> about three years of professional Python backend or full-stack engineering · **At the end:** the
> foundations to explain how LLMs work, five portfolio projects and a deployed, evaluated capstone with
> a release gate, a resume written from measured results, and a rehearsed project deep dive.

---

## The Roadmap at a Glance

This roadmap turns the course into a weekly plan. Every week names its topics, objectives, reading,
coding, project work, expected outcome and interview preparation, and every level ends with a
milestone assessment.

```mermaid
flowchart LR
    subgraph F["Foundations · weeks 1–8"]
        direction TB
        W1["Math & ML · 1–2"] --> W3["Deep learning & NLP · 3–4"]
        W3 --> W5["LLMs · 5–6"] --> W7["Prompting · 7"] --> W8["Embeddings · 8"]
    end
    subgraph B["Building · weeks 9–21"]
        direction TB
        W9["RAG + P1 · 9–11"] --> W12["Frameworks · 12"] --> W13["P2 · 13"]
        W13 --> W14["Fine-tuning · 14–15"] --> W16["P5 · 16"]
        W16 --> W17["Agents + P3 · 17–19"] --> W20["Multimodal · 20–21"]
    end
    subgraph P["Production · weeks 22–26"]
        direction TB
        W22["Production + P7 · 22–23"] --> W24["LLMOps + P8 · 24–25"]
        W24 --> W26["Capstone & career · 26"]
    end
    F ~~~ B ~~~ P
```
*Figure 0.2 — The 26 weeks in three phases. Projects run inside the phases; the capstone (P8) starts
in week 21.*

### The arithmetic, and the choice it forces

The plan has to fit the time, so here is the arithmetic. Each chapter states its own estimate for a
full-depth study; together they come to about 250–300 hours. The projects add about 80 hours for P1–P7
and 55–70 hours for the capstone. Twenty-six weeks at 10–12 hours give 260–312 hours. Everything at full
depth would take about 40 weeks at this pace.

The roadmap therefore makes a deliberate choice, guided by what matters most for hiring:

- **Inside the 26 weeks** you study every **must-know** (CORE) topic closely and run the labs listed for
  each week. You build five projects (P1, P2, P3, P5, P7) at their core scope, and take the capstone (P8)
  to milestone M2: a deployed, signed-in slice with an evaluation gate in CI (§13.2).
- **Advanced** topics are read lightly: the *In plain words* and *Key takeaways* boxes of Chapters 6–13,
  or the first and last paragraphs of the section in Chapters 1–5. That is enough to recognize them and to
  know where to look later.
- **Research-level** topics are optional and left for later.
- **The extension (weeks 27–31)** completes the capstone (M3 security, M4 hardening, M6 deep area), adds
  one elective project (P4 or P6), and makes a depth pass over the advanced topics that matter for your
  target role. Many learners start applying in week 26 and run the extension alongside interviews.

With 15–18 hours a week, the extension fits inside the 26 weeks instead.

### Where the hiring value is

The order of the course follows the dependencies between topics. Hiring value is a different ranking.
In our editorial judgment, for the roles this course targets, the skills that most often decide
an outcome are, roughly in order:

1. **Retrieval and RAG** (Chapters 5–6): nearly every LLM application retrieves something.
2. **Evaluation** (Lab 1.4, §4.10, §6.14, Chapter 12): the skill that separates engineers who can improve
   a system from those who can only change it.
3. **Production engineering** (Chapter 11): streaming, caching, rate limits, reliability, security, cost.
   This is where your backend experience counts most.
4. **Agents and tools** (Chapter 9), with their failure modes and permissions.
5. **LLM internals** (Chapters 2–3): rarely the job itself, but a frequent interview topic.
6. **Fine-tuning** (Chapter 8) and **multimodal** (Chapter 10): central for some roles and optional for
   others. §13.4 maps roles to the projects worth featuring.

When a week runs short, protect the first three.

---

## How Each Week Works

Each week follows the rhythm described in the [README](README.md):

| Block | Hours | What you do |
|---|---|---|
| Read | 3–4 | The must-know sections, closely; re-derive the formulas; run the listings |
| Labs | 3–4 | The labs named for the week; change parameters and see what breaks |
| Project | 2–3 | The current project; small commits with messages that say why |
| Interview | 1–2 | One or two coding problems, and five to ten questions answered aloud |

Weeks marked **project week** shift the reading hours to the project.

**How to read each week's plan.** *Read* lists the sections in three tiers: **must-know** (study
closely), **advanced** (read the summary boxes or first and last paragraphs) and **research** (optional).
*Further reading* names one or two sources from that chapter's References section, where the links
are. *Interview* points to the chapter's interview questions and the matching file in
[Interview Preparation](Interview_Preparation/README.md), which is organized as follows:

| File | Contents |
|---|---|
| 01 | Python coding and data structures |
| 02 | Backend, distributed systems and SQL |
| 03 | Machine learning and deep learning |
| 04 | LLM architecture and inference (Q1–Q30) |
| 05 | Prompting, embeddings and RAG (Q31–Q65) |
| 06 | Agents, fine-tuning and evaluation (Q66–Q95) |
| 07 | Production, troubleshooting, cost and latency (Q96–Q120) |
| 08 | The AI system design framework, with exercises SD01–SD10 |

**Milestone assessments.** At the end of every level, before moving on, check four things:

1. **Checkpoint.** Answer the chapter's Knowledge Checkpoint closed-book, then check your answers. Aim for
   at least four in five correct, and re-read the sections behind the ones you missed.
2. **From a blank file.** Rebuild the level's key lab from memory, without copying, until it runs.
3. **Out loud.** Explain each must-know topic in two minutes, as if to an interviewer.
4. **Evidence.** Commit the artifact the milestone names, so your portfolio grows every level.

---

## Phase 1 — Foundations (Weeks 1–8)

### Week 1 — Linear algebra, probability and evaluation statistics

| | |
|---|---|
| **Topics** | How much math the job needs; vectors, matrices and shapes; probability, softmax and cross-entropy; standard errors, the bootstrap and paired tests |
| **Objectives** | Compute similarities and shapes without hesitation; explain why a score needs an error bar |
| **Read** | Must-know: §1.1, §1.2, §1.3. Advanced: low-rank factorization and SVD intuition, KL divergence (in §1.2–1.3). Research: measure-theoretic probability (skip) |
| **Further reading** | 3Blue1Brown, *Essence of Linear Algebra*; *Dive into Deep Learning*, preliminaries (both in §1.15) |
| **Code** | Lab 1.1 (vector similarity toolkit); Lab 1.4 (the evaluation-statistics helper, `eval_stats.py`, reused all course) |
| **Project** | Create the repository template you will reuse: `uv` project, lock file, `pytest`, a CI workflow, `.gitignore` with `.env` |
| **Outcome** | `eval_stats.py` with tests; a repository template that passes its own CI |
| **Interview** | §1.13 (statistics and linear algebra questions); file 01: two easy problems on arrays and hashing |

### Week 2 — Calculus, learning and neural networks

| | |
|---|---|
| **Topics** | Gradients and the chain rule; supervised learning, bias and variance; metrics; neural networks, backpropagation, losses and optimizers; embeddings |
| **Objectives** | Derive backpropagation for a small network; choose a metric for a task and defend it |
| **Read** | Must-know: §1.4–§1.9 (except the advanced parts), §1.10 checklist. Advanced: Jacobians and vector–Jacobian products, learning-rate schedules and mixed precision. Research: convergence proofs (skip) |
| **Further reading** | Kingma and Ba, *Adam: A Method for Stochastic Optimization* (§1.15) |
| **Code** | Lab 1.2 (extend the autograd engine); Lab 1.3 (training discipline in PyTorch) |
| **Project** | Add a `metrics` module to the template: precision, recall, F1, with tests |
| **Outcome** | A working autograd engine you can explain line by line |
| **Interview** | §1.13; file 03 (ML fundamentals); file 01: two problems |

> **Milestone assessment — Level 1.** Checkpoint §1.12; rebuild Lab 1.4 from a blank file; explain
> cross-entropy, backpropagation and the paired bootstrap aloud; commit `eval_stats.py` with tests.

### Week 3 — Text, tokenization and attention

| | |
|---|---|
| **Topics** | Architectures and inductive bias; text as data and Unicode hygiene; BPE, WordPiece and Unigram; token economics; scaled dot-product self-attention and masking |
| **Objectives** | Train a small BPE tokenizer; implement causal self-attention and explain every shape |
| **Read** | Must-know: §2.1, §2.2, §2.3, §2.7. Advanced: §2.4 (Word2Vec, GloVe, FastText), §2.5 (RNN, LSTM, GRU), §2.6 (seq2seq and additive attention) |
| **Further reading** | Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units*; Alammar, *The Illustrated Transformer* (both in §2.18) |
| **Code** | Lab 2.1 (tokenizer workbench) |
| **Project** | — (reading-heavy week) |
| **Outcome** | A tokenizer and an attention function with tests; a table of token counts across languages |
| **Interview** | §2.16 (tokenization and attention); file 04, Q1–Q10 |

### Week 4 — The transformer

| | |
|---|---|
| **Topics** | Multi-head attention, MQA and GQA; the transformer block and residual stream; positional encodings; encoder, decoder and encoder–decoder models; contextual embeddings; pretraining and fine-tuning |
| **Objectives** | Build and train a mini-GPT; count its parameters by hand |
| **Read** | Must-know: §2.8–§2.13. Advanced: mixture of experts (in §2.9). Research: state-space models, mechanistic interpretability (skip) |
| **Further reading** | Vaswani et al., *Attention Is All You Need* (§2.18) |
| **Code** | Lab 2.2 (a GPT from scratch); Lab 2.3 (encoder workbench) if time allows |
| **Project** | — (lab-heavy week) |
| **Outcome** | A trained mini-GPT whose parameter count you can derive |
| **Interview** | §2.16; file 04, Q1–Q10 again, aloud |

> **Milestone assessment — Level 2.** Checkpoint §2.15; rebuild causal self-attention from a blank
> file; explain RoPE, GQA and pre-norm aloud; commit the mini-GPT with its training log.

### Week 5 — How LLMs are built

| | |
|---|---|
| **Topics** | From raw data to a deployed model; scaling laws; the Llama-style architecture; memory arithmetic for weights, KV cache and training; context windows and chat templates; logits and decoding |
| **Objectives** | Estimate the memory a model needs for a given context and batch; explain each decoding parameter |
| **Read** | Must-know: §3.1–§3.6. Advanced: mixture of experts in depth (§3.2). Research: multi-head latent attention, hybrid architectures |
| **Further reading** | Hoffmann et al., *Training Compute-Optimal Large Language Models* (§3.18) |
| **Code** | Lab 3.1 (inspect and reproduce a real LLM); Lab 3.2 (decoding playground) |
| **Project** | Lab 3.3 (add a KV cache to the mini-GPT) as this week's project block |
| **Outcome** | A memory estimate checked against a real model; a KV cache with a measured speed-up |
| **Interview** | §3.16; file 04, Q11–Q20 |

### Week 6 — Alignment, hallucination and inference

| | |
|---|---|
| **Topics** | SFT, RLHF and DPO; hallucinations; KV caching, PagedAttention and continuous batching; quantization; serving engines; benchmarks and contamination; open-weight versus proprietary models |
| **Objectives** | Explain why decoding is memory-bound; measure TTFT and TPOT; read a benchmark result critically |
| **Read** | Must-know: §3.7–§3.13. Advanced: RL for reasoning (GRPO), speculative decoding, disaggregated serving |
| **Further reading** | Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (§3.18) |
| **Code** | Lab 3.5 (serve a model and measure TTFT and TPOT); Lab 3.4 (quantize and measure the damage) |
| **Project** | Lab 3.6 (evaluate with confidence intervals and bias checks), committed to your repository |
| **Outcome** | A local OpenAI-compatible server and a latency report with percentiles |
| **Interview** | §3.16; file 04, Q21–Q30 |

> **Milestone assessment — Level 3.** Checkpoint §3.15; rebuild the TTFT/TPOT benchmark from a blank
> file; explain KV caching, quantization and contamination aloud; commit the evaluation of Lab 3.6.

### Week 7 — Prompt engineering

| | |
|---|---|
| **Topics** | Prompts as versioned artifacts; roles and the instruction hierarchy; few-shot prompting; reasoning models; structured outputs; tool calling; templates and chaining; prompt injection; prompt optimization; prompt evaluation |
| **Objectives** | Build a validated structured-extraction call; evaluate two prompts with a paired test |
| **Read** | Must-know: §4.1–§4.8, §4.10. Advanced: constrained decoding internals (§4.5), automatic prompt optimization (§4.9). Research: prompt compression, many-shot learning |
| **Further reading** | Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (§4.15) |
| **Code** | Lab 4.2 (structured-extraction service); Lab 4.5 (prompt regression suite in CI) |
| **Project** | Lab 4.4 (prompt-injection red team), with its results in a README |
| **Outcome** | A prompt regression suite that runs in CI and blocks a worse prompt |
| **Interview** | §4.13; file 05, Q31–Q42 |

> **Milestone assessment — Level 4.** Checkpoint §4.12; rebuild a schema-validated extraction call
> with retry from a blank file; explain the instruction hierarchy and injection defenses aloud; commit
> the regression suite.

### Week 8 — Embeddings and vector databases

| | |
|---|---|
| **Topics** | How embedding models are trained; similarity metrics; embeddings in production; BM25, dense and sparse retrieval; hybrid search; reranking; chunking; metadata filtering; ANN indexes; vector database selection |
| **Objectives** | Benchmark retrieval on your own documents with recall and nDCG; choose an index and a database and defend the choice |
| **Read** | Must-know: §5.1–§5.10, §5.12, §5.13. Advanced: quantized and Matryoshka embeddings, IVF and PQ (§5.11), DiskANN and filtered ANN, fine-tuning embedders. Research: limits of single-vector retrieval |
| **Further reading** | Malkov and Yashunin, the HNSW paper; Reimers and Gurevych, *Sentence-BERT* (both in §5.18) |
| **Code** | Lab 5.1 (a retrieval benchmark for your own documents); Lab 5.3 (chunking your own documents) |
| **Project** | Start P1: collect and license-check the documents; write 30 evaluation questions with their gold passages |
| **Outcome** | A retrieval benchmark with intervals; the P1 corpus and question set |
| **Interview** | §5.16; file 05, Q43–Q52 |

> **Milestone assessment — Level 5.** Checkpoint §5.15; rebuild hybrid search with rank fusion from a
> blank file; explain HNSW, cross-encoders and metadata filtering aloud; commit the retrieval benchmark.

---

## Phase 2 — Building (Weeks 9–21)

### Week 9 — RAG architecture and ingestion

| | |
|---|---|
| **Topics** | Why RAG; the indexing and query pipelines; ingestion; parsing PDF, DOCX, CSV and HTML; normalization and enrichment; chunking for RAG; embedding at scale |
| **Objectives** | Build an ingestion pipeline that handles updates and deletes |
| **Read** | Must-know: §6.1–§6.7 |
| **Further reading** | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (§6.28) |
| **Code** | Lab 6.2 (ingestion with updates, deletes and permissions) |
| **Project** | P1: ingestion and indexing for your corpus |
| **Outcome** | An index you can rebuild with one command |
| **Interview** | §6.26 (architecture questions); file 05, Q53–Q57 |

### Week 10 — Retrieval, generation and evaluation

| | |
|---|---|
| **Topics** | Retrieval strategies; query transformation; metadata filtering and self-querying; reranking and compression; context assembly; grounded generation and citations; RAG evaluation |
| **Objectives** | Measure retrieval and answer quality separately; produce answers with verifiable citations |
| **Read** | Must-know: §6.8–§6.14 |
| **Further reading** | Liu et al., *Lost in the Middle* (§6.28) |
| **Code** | Lab 6.1 (RAG over your own documents, end to end); Lab 6.5 (citations you can verify) |
| **Project** | P1: retrieval, generation with citations, abstention |
| **Outcome** | An end-to-end RAG answer with citations, and its first evaluation numbers |
| **Interview** | §6.26; file 05, Q58–Q65 |

### Week 11 — Advanced RAG and debugging (project-heavy)

| | |
|---|---|
| **Topics** | Parent–child retrieval; long-context RAG and the RAG-versus-long-context decision; choosing a RAG architecture; production failure modes |
| **Objectives** | Debug a failing RAG system by stage; finish and document P1 |
| **Read** | Must-know: §6.15, §6.21, §6.22, §6.23. Advanced: §6.16 multi-hop, §6.17 graph RAG, §6.18 agentic RAG (read closely if you are aiming at agent-heavy roles), §6.19, §6.20 |
| **Further reading** | Es et al., *Ragas* (§6.28) |
| **Code** | Lab 6.6 (debugging drill) |
| **Project** | P1: evaluation report with intervals (the `eval_report.py` of §13.3), README, release |
| **Outcome** | **P1 finished**: a documented RAG system with results and limitations |
| **Interview** | §6.26; system design exercise SD01 in file 08 |

> **Milestone assessment — Level 6.** Checkpoint §6.25; rebuild the query pipeline (retrieve, rerank,
> assemble, generate with citations) from a blank file; explain chunking, reranking and RAG evaluation
> aloud; commit P1 with `portfolio_check.py` passing (§13.3).

### Week 12 — Frameworks and the ecosystem

| | |
|---|---|
| **Topics** | When to use no framework; the OpenAI and Anthropic SDKs; a provider-agnostic layer and LiteLLM; LangChain; LangGraph; Hugging Face libraries; production patterns |
| **Objectives** | Read what a framework sends to the model; build a provider layer with streaming |
| **Read** | Must-know: §7.1–§7.7, §7.11–§7.15. Advanced: §7.8 LlamaIndex, §7.9 Haystack, §7.10 Pydantic AI |
| **Further reading** | The official documentation of the framework you choose (links in §7.20) |
| **Code** | Lab 7.1 (read what your framework sends); Lab 7.2 (a provider layer with streaming) |
| **Project** | Refactor P1 onto the provider layer, so the model is a configuration choice |
| **Outcome** | One code path that runs on a local model and a hosted API |
| **Interview** | §7.18; file 02: one backend design question |

> **Milestone assessment — Level 7.** Checkpoint §7.17; rebuild the provider layer's streaming call
> from a blank file; explain when a framework costs more than it gives; commit the refactor.

### Week 13 — Project week: P2, enterprise knowledge assistant

| | |
|---|---|
| **Topics** | Hybrid search with reranking over a larger corpus, access control, and an ablation |
| **Objectives** | Show with a paired comparison what hybrid search and reranking add on your data |
| **Read** | Must-know: revisit §5.5, §5.6, §6.10, §6.11 as needed |
| **Code** | Lab 5.5 (a multi-tenant retrieval service) as the starting point |
| **Project** | **P2** at its core scope (about 10–12 hours) |
| **Outcome** | **P2 finished**, with an ablation table: BM25, dense, hybrid, hybrid with reranking |
| **Interview** | System design exercise SD02 in file 08 |

### Week 14 — Fine-tuning foundations

| | |
|---|---|
| **Topics** | The customization spectrum; pretraining versus fine-tuning; SFT and instruction tuning; full fine-tuning; PEFT; LoRA in depth; QLoRA; dataset preparation |
| **Objectives** | Decide when fine-tuning beats prompting or RAG; train a LoRA adapter on a CPU-sized model |
| **Read** | Must-know: §8.1–§8.8 |
| **Further reading** | Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*; Dettmers et al., *QLoRA* (§8.21) |
| **Code** | Lab 8.1 (LoRA variants from scratch); Lab 8.3 (templates and loss masks) |
| **Project** | Start P5: choose the task, the baseline (prompting) and the evaluation set |
| **Outcome** | A LoRA layer with a gradient check; a P5 baseline number with its interval |
| **Interview** | §8.19; file 06, Q66–Q71 |

### Week 15 — Training, evaluation and serving of fine-tuned models

| | |
|---|---|
| **Topics** | Synthetic data and distillation; training with TRL; evaluating fine-tuned models, regressions and forgetting; quantizing and serving; RAG versus fine-tuning; the end-to-end walkthrough |
| **Objectives** | Fine-tune, evaluate against the baseline with a paired test, and serve the result |
| **Read** | Must-know: §8.9, §8.10, §8.12, §8.14, §8.15, §8.16. Advanced: §8.11 DPO and GRPO, §8.13 model merging |
| **Further reading** | Rafailov et al., *Direct Preference Optimization* (§8.21) |
| **Code** | Lab 8.2 (a fine-tuned classifier, end to end) |
| **Project** | P5: training run and evaluation |
| **Outcome** | A fine-tuned model that beats (or honestly fails to beat) its baseline, with the evidence |
| **Interview** | §8.19; file 06, Q72–Q77 |

> **Milestone assessment — Level 8.** Checkpoint §8.18; rebuild the loss mask for a chat template from
> a blank file; explain LoRA's memory savings and catastrophic forgetting aloud; commit the evaluation.

### Week 16 — Project week: P5, fine-tuned LLM application

| | |
|---|---|
| **Topics** | Serving a fine-tuned model behind an API; a release decision from evaluation |
| **Objectives** | Ship the fine-tuned model only if the gate says it is better and not worse on any slice |
| **Read** | Revisit §8.12 and §8.14 as needed |
| **Code** | Lab 8.8 (serving several fine-tunes from one base) if time allows |
| **Project** | **P5** at its core scope (about 10–12 hours) |
| **Outcome** | **P5 finished**: model card, evaluation report, served endpoint |
| **Interview** | File 06, Q66–Q77 again, aloud |

### Week 17 — Agents: loop, tools and planning

| | |
|---|---|
| **Topics** | Workflows versus agents; agent architecture; tool design and MCP; the agent loop from scratch; ReAct; planning; reflection |
| **Objectives** | Write an agent loop with timeouts, budgets and structured tool errors |
| **Read** | Must-know: §9.1–§9.7 |
| **Further reading** | Anthropic, *Building Effective Agents*; Yao et al., *ReAct* (both in §9.22) |
| **Code** | Lab 9.1 (a production-grade agent loop); Lab 9.2 (tool design clinic) |
| **Project** | — (lab-heavy week) |
| **Outcome** | An agent loop you can explain step by step, with its failure handling |
| **Interview** | §9.20; file 06, Q78–Q82 |

### Week 18 — Agents: memory, state, LangGraph and people

| | |
|---|---|
| **Topics** | Memory management; state and checkpointing; LangGraph core, persistence and interrupts; human-in-the-loop patterns |
| **Objectives** | Build a durable approval workflow that survives a restart |
| **Read** | Must-know: §9.8–§9.11, §9.13 |
| **Code** | Lab 9.4 (a durable approval workflow) |
| **Project** | Start P3: agentic RAG over your P1 corpus |
| **Outcome** | An approval that pauses, persists and resumes |
| **Interview** | §9.20; file 06, Q83–Q87 |

### Week 19 — Agents: evaluation, recovery and security; P3

| | |
|---|---|
| **Topics** | Agent evaluation; failure recovery; agent security and permissions; practical agents; multi-agent systems |
| **Objectives** | Measure task success and its variance; red-team an agent's tools |
| **Read** | Must-know: §9.14–§9.17. Advanced: §9.12 multi-agent systems (read closely for agent-heavy roles) |
| **Code** | Lab 9.5 (evaluation harness and release gate) |
| **Project** | P3 at its core scope (about 8 hours across weeks 18–19) |
| **Outcome** | **P3 finished**: agentic RAG with a measured comparison against the fixed pipeline of P1 |
| **Interview** | §9.20; system design exercise SD03 in file 08 |

> **Milestone assessment — Level 9.** Checkpoint §9.19; rebuild a tool with a permission check and an
> approval step from a blank file; explain workflows versus agents and agent evaluation aloud; commit P3.

### Week 20 — Multimodal: vision and documents

| | |
|---|---|
| **Topics** | How images become tokens; ViT and CLIP; vision-language models; hosted vision APIs; open VLMs; OCR and document intelligence |
| **Objectives** | Extract typed data from documents with validation; decide between OCR and a VLM per page |
| **Read** | Must-know: §10.1–§10.4 |
| **Further reading** | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (§10.17) |
| **Code** | Lab 10.4 (document ingestion with page routing) |
| **Project** | — (catch-up time for earlier projects) |
| **Outcome** | A document pipeline that routes each page and validates its output |
| **Interview** | §10.15 (vision and documents) |

### Week 21 — Multimodal: speech, embeddings, generation and RAG; capstone start

| | |
|---|---|
| **Topics** | Speech-to-text; text-to-speech; voice pipelines; multimodal embeddings; image generation; multimodal RAG |
| **Objectives** | Measure word error rate; build multimodal retrieval over a slide deck |
| **Read** | Must-know: §10.5, §10.6, §10.8, §10.10–§10.12. Advanced: §10.7 audio beyond words, §10.9 video |
| **Further reading** | Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (§10.17) |
| **Code** | Lab 10.8 (multimodal RAG over a slide deck) |
| **Project** | Read §13.1–§13.2; choose the capstone variant; **P8 milestone M0** begins (the walking skeleton) |
| **Outcome** | A capstone brief in your own repository; the skeleton's repository and CI |
| **Interview** | §10.15; system design exercises SD07 (document processing) and SD08 (voice) in file 08 |

> **Milestone assessment — Level 10.** Checkpoint §10.14; rebuild CLIP zero-shot classification from a
> blank file; explain the modality gap and a voice pipeline's latency budget aloud; commit the capstone
> brief.

---

## Phase 3 — Production (Weeks 22–26)

### Week 22 — Production services

| | |
|---|---|
| **Topics** | The reference architecture; FastAPI services; async and concurrency; streaming; background jobs; caching; rate limiting |
| **Objectives** | Build a streaming, rate-limited service that does not block its event loop |
| **Read** | Must-know: §11.1–§11.6, §11.10. Advanced: §11.7 database design, §11.8 API design, §11.9 scaling, §11.11 model serving and batching |
| **Further reading** | Beyer et al. (eds.), *Site Reliability Engineering* (§11.23) |
| **Code** | Lab 11.1 (the service end to end); Lab 11.2 (find the capacity of one replica) |
| **Project** | Start P7: the gateway's provider adapters and streaming |
| **Outcome** | A measured capacity for one replica, with p50 and p95 latency |
| **Interview** | §11.21; file 07, Q96–Q105; system design exercise SD04 in file 08 |

### Week 23 — Reliability, security, cost and observability

| | |
|---|---|
| **Topics** | Timeouts, retries, circuit breakers and fallbacks; graceful degradation; prompt injection, personal data, tenant isolation and tool permissions; cost; observability |
| **Objectives** | Inject faults and show the service degrades gracefully; attribute cost per request |
| **Read** | Must-know: §11.12, §11.13, §11.16, §11.17, §11.18. Advanced: §11.14 identity, §11.15 secrets management |
| **Further reading** | Nygard, *Release It!* (§11.23) |
| **Code** | Lab 11.3 (fault injection); Lab 11.5 (tenant-isolation test suite) |
| **Project** | Finish P7 at its core scope (about 8 hours across weeks 22–23) |
| **Outcome** | **P7 finished**: a gateway with fallbacks, rate limits and a cost ledger |
| **Interview** | §11.21; file 07, Q106–Q120; system design exercises SD05 and SD06 in file 08 |

> **Milestone assessment — Level 11.** Checkpoint §11.20; rebuild a retry with backoff, jitter and a
> budget from a blank file; explain idempotency, semantic caching and tenant isolation aloud; commit P7.

### Week 24 — LLMOps: measuring and deciding

| | |
|---|---|
| **Topics** | The LLMOps lifecycle; offline versus online evaluation; golden datasets and sample size; metrics; LLM judges; hallucination detection; regression testing and release gates |
| **Objectives** | Size an evaluation set with a power calculation; validate a judge against human labels; build a gate |
| **Read** | Must-know: §12.1–§12.5, §12.8, §12.9. Advanced: §12.6 RAGAS, §12.7 DeepEval (both in the extension) |
| **Further reading** | Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (§12.23) |
| **Code** | Lab 12.1 (a golden set for your own task); Lab 12.3 (a regression suite with a gate) |
| **Project** | **P8 milestone M1**: the first vertical slice and 30–50 evaluation questions |
| **Outcome** | A gate that would block the prompt change of §12.9 |
| **Interview** | §12.21; file 06, Q88–Q95 (evaluation); system design exercise SD09 in file 08 |

### Week 25 — LLMOps: shipping; capstone week

| | |
|---|---|
| **Topics** | CI/CD for LLM applications; GPU versus CPU inference; online evaluation and monitoring; containers and Kubernetes for the service |
| **Objectives** | Make CI block a bad pull request; deploy the capstone with one command |
| **Read** | Must-know: §12.11, §12.16, §12.17. Advanced, read quickly if you already use Docker and Kubernetes: §12.12, §12.13. In the extension: §12.10 tracking, §12.14 AWS, §12.15 Azure |
| **Code** | Lab 12.4 (CI that blocks a bad pull request) |
| **Project** | **Capstone week. P8 milestone M2**: the evaluation set sized for your decisions, and the gate in CI (§13.2) |
| **Outcome** | A deployed capstone slice whose merges are gated by evaluation |
| **Interview** | §12.21; system design exercise SD10, and the exercise in file 08 matching your capstone variant (SD01, SD05 or SD03) |

> **Milestone assessment — Level 12.** Checkpoint §12.20; rebuild the paired release gate from a blank
> file; explain non-inferiority margins, judge bias and CI secrets handling aloud; show a pull request
> that your gate blocked.

### Week 26 — Career launch and interview sprint

| | |
|---|---|
| **Topics** | Portfolio engineering; resume and project descriptions; the project deep dive; staying current |
| **Objectives** | Make every pinned repository pass the audit; write the resume from measured results; rehearse the deep dive |
| **Read** | Must-know: §13.3, §13.4, §13.5. Then §13.6 |
| **Further reading** | Nygard, *Documenting Architecture Decisions* (Chapter 13 References) |
| **Code** | Run `portfolio_check.py` on your repositories and `bullet_lint.py` on your resume bullets |
| **Project** | P8: README, ADRs and the evaluation report for milestones M0–M2 (part of M5) |
| **Outcome** | A resume, a pinned GitHub profile, a dossier and a rehearsed two- and ten-minute walkthrough |
| **Interview** | Three mock deep dives with a peer (§13.5); file 08 system design practice |

> **Final assessment.** Score the capstone with the rubric of §13.2 and get a cold read from someone
> else; answer the Revision Sheets of Chapters 6–13 closed-book; give the ten-minute walkthrough without
> notes.

---

## The Extension (Weeks 27–31)

At 10–12 hours a week, these five weeks finish what the 26 weeks started. Run them alongside job
applications if you are already interviewing; the capstone milestones are the priority.

| Week | Focus | Work |
|---|---|---|
| 27 | Capstone M3: security | Authorization in retrieval and tools, the approval flow, the adversarial test set (§13.2); Lab 11.5 adapted to your capstone |
| 28 | Capstone M4: hardening | Rate limits, caching, timeouts, the fallback model, a load test and a fault-injection run; Lab 11.3 adapted |
| 29 | Capstone M5–M6 | Deployment manifests and a rehearsed rollback; the deep-area study of §13.1 with its measurements |
| 30 | Elective project | P4 (multi-agent workflow automation) or P6 (multimodal document intelligence), chosen by target role (§13.4) |
| 31 | Depth pass | The advanced sections most relevant to your target role: §12.6, §12.7 and §12.10 for applied roles; §8.11, §8.13 and §11.11 for model-side roles; §6.18 and §9.12 for agent-heavy roles |

---

## Project Time Budgets

Each project guide in [Projects](Projects/README.md) defines a **core scope** that fits the hours below,
and optional extensions beyond it. The hours are plans, not measurements.

| Project | Weeks | Core scope (hours) | Depends on |
|---|---|---|---|
| P1 Document Q&A RAG | 8–11 | 10–12 | Chapters 5–6 |
| P2 Enterprise knowledge assistant | 13 | 10–12 | P1, §5.5–5.6, §6.10–6.11 |
| P5 Fine-tuned LLM application | 14–16 | 10–12 | Chapter 8 |
| P3 Agentic RAG | 18–19 | 8 | P1, Chapter 9 |
| P7 AI API gateway | 22–23 | 8 | §7.4, Chapter 11 |
| P8 Enterprise AI assistant (capstone) | 21–26, 27–29 | about 20 in the 26 weeks; 55–70 in all | P1–P3, P7, Chapters 11–13 |
| P4 Multi-agent workflow automation | extension | 10–12 | Chapter 9 |
| P6 Multimodal document intelligence | extension | 10–12 | Chapter 10 |

---

## Adapting the Plan

- **Falling behind.** Cut advanced reading first, then optional labs, then the elective project. Do not
  cut evaluation work (Lab 1.4, §4.10, §6.14, Chapter 12) or the capstone's gate: they are what the later
  weeks and the interviews build on.
- **Ahead of schedule.** Do the depth pass for your target role early, then a second elective project.
- **Strong in one area.** If you already know machine learning, compress weeks 1–2 into one and spend the
  saved week on the capstone. If you already run production services, read Chapter 11's must-know sections
  quickly but do its labs: the LLM-specific parts (token budgets, streaming cancellation, semantic
  caching, prompt injection) are new even to experienced backend engineers.
- **No GPU.** Every week runs on a laptop CPU. Where a GPU would help (some fine-tuning in Chapter 8), the
  chapters give CPU-sized versions and say where a free cloud notebook such as Colab is worth using.
