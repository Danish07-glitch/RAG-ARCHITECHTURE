# Glossary

> **307 terms** used in the course, in alphabetical order. Each entry gives a short meaning and
> the sections that explain it; the section links open the chapter. Chapters 6 to 13 also open with a
> jargon buster of their own terms in their study guides.

Letters: [A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j)
· [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) ·
[U](#u) · [V](#v) · [W](#w) · [Z](#z)

---

## A

| Term | Meaning | See |
|---|---|---|
| **Abstention** | The system declines ("I could not find this") instead of guessing | [§6.13](06_Retrieval_Augmented_Generation.md) |
| **A/B test** | Randomly splitting live users between two versions and comparing an outcome fixed in advance | [§12.2](12_LLMOps_Evaluation_and_Deployment.md), [§12.17](12_LLMOps_Evaluation_and_Deployment.md) |
| **Access-control list (ACL)** | Who may read a document, enforced as a filter at retrieval time | [§6.3](06_Retrieval_Augmented_Generation.md), [§6.10](06_Retrieval_Augmented_Generation.md) |
| **Access filter** | A condition in the retrieval query that keeps out documents the user may not read | [§13.1](13_Capstone_and_Career_Launch.md) |
| **Activation checkpointing** | Keeping fewer intermediate results in memory and recomputing the rest: compute traded for memory | [§8.4](08_Fine_Tuning_and_Customization.md) |
| **Active parameters** | The parameters a mixture-of-experts model actually uses for one token | [§3.2](03_Large_Language_Models.md) |
| **Adam, AdamW** | Optimizers that adapt each weight's step size from running averages of its gradients; AdamW decouples weight decay | [§1.8](01_Math_and_ML_Foundations.md) |
| **Adapter** | The small trained add-on of parameter-efficient fine-tuning, and the file that holds it | [§8.5](08_Fine_Tuning_and_Customization.md), [§8.6](08_Fine_Tuning_and_Customization.md) |
| **ADR** | Architecture Decision Record: one decision, its context, the alternatives and the consequences | [§13.3](13_Capstone_and_Career_Launch.md) |
| **Agent** | A system in which the model decides the next step, usually by calling tools in a loop | [§9.1](09_AI_Agents_and_Agentic_Systems.md) |
| **Agentic RAG** | Retrieval in which the model decides when and what to search, in a loop | [§6.18](06_Retrieval_Augmented_Generation.md) |
| **Agent loop** | Ask the model, run the tool calls it proposes, add the results, repeat until it answers | [§9.4](09_AI_Agents_and_Agentic_Systems.md) |
| **Alias (deployment)** | A movable name, such as `production`, that points to a specific version of a prompt, model or index | [§12.10](12_LLMOps_Evaluation_and_Deployment.md) |
| **ALiBi** | A position method that adds a distance penalty to attention scores instead of position embeddings | [§2.10](02_Deep_Learning_and_NLP.md) |
| **Analyzer** | The tokenization, lowercasing and stemming that a keyword index applies to text | [§5.4](05_Embeddings_and_Vector_Databases.md) |
| **Anisotropy** | Embeddings crowded into a narrow cone, so that even unrelated texts have high cosine similarity | [§1.9](01_Math_and_ML_Foundations.md), [§2.12](02_Deep_Learning_and_NLP.md) |
| **Approximate nearest-neighbor (ANN) search** | Finding vectors close to a query without comparing it with every vector, trading a little recall for speed | [§5.9](05_Embeddings_and_Vector_Databases.md) |
| **At-least-once delivery** | A queue may deliver a job twice, never zero times, so consumers must be idempotent | [§11.5](11_Production_GenAI_Engineering.md) |
| **Attention** | A mechanism in which each token builds its new representation as a weighted mix of other tokens' values | [§2.7](02_Deep_Learning_and_NLP.md) |
| **Audio Spectrogram Transformer (AST)** | A vision transformer applied to patches of a spectrogram, used to tag sounds | [§10.7](10_Multimodal_Generative_AI.md) |
| **Autoregressive generation** | Producing one token at a time, each conditioned on all the tokens before it | [§1.3](01_Math_and_ML_Foundations.md), [§3.9](03_Large_Language_Models.md) |

## B

| Term | Meaning | See |
|---|---|---|
| **Backpropagation** | Computing every weight's gradient by applying the chain rule backwards through the computational graph | [§1.4](01_Math_and_ML_Foundations.md), [§1.7](01_Math_and_ML_Foundations.md) |
| **Barge-in** | The user interrupting the assistant's audio; the system must stop, cancel and record what was heard | [§10.8](10_Multimodal_Generative_AI.md) |
| **Baseline** | What a result is compared with: the old version, a simple method, or no system | [§13.3](13_Capstone_and_Career_Launch.md) |
| **Base model** | A model after pretraining only: it continues text but does not follow instructions reliably | [§3.1](03_Large_Language_Models.md) |
| **Batch API** | A provider interface that processes requests asynchronously within hours, at half the standard price | [§11.5](11_Production_GenAI_Engineering.md) |
| **Batch size** | The number of examples (or sequences) processed together in one training step or decoding step | [§1.8](01_Math_and_ML_Foundations.md), [§11.11](11_Production_GenAI_Engineering.md) |
| **Beam search** | Decoding that keeps the k most probable partial sequences at each step | [§2.6](02_Deep_Learning_and_NLP.md), [§3.6](03_Large_Language_Models.md) |
| **Bi-encoder** | A retriever that embeds query and passage separately, so passages can be indexed in advance | [§5.6](05_Embeddings_and_Vector_Databases.md) |
| **Binary quantization** | Storing one bit per embedding dimension, for very compact first-pass search | [§5.3](05_Embeddings_and_Vector_Databases.md) |
| **Blue-green re-index** | Building a new index beside the live one, testing it, then switching an alias over to it | [§6.7](06_Retrieval_Augmented_Generation.md) |
| **BM25** | The standard keyword ranking function: term frequency with saturation, inverse document frequency and length normalization | [§5.4](05_Embeddings_and_Vector_Databases.md) |
| **Boilerplate** | Text repeated on every page (headers, footers, menus) that is not content | [§6.4](06_Retrieval_Augmented_Generation.md) |
| **Bootstrap** | Estimating uncertainty by recomputing a statistic on many resamples of the data drawn with replacement | [§1.3](01_Math_and_ML_Foundations.md) |
| **BPE (byte-pair encoding)** | A tokenizer that starts from bytes or characters and repeatedly merges the most frequent adjacent pair | [§2.3](02_Deep_Learning_and_NLP.md) |
| **Bradley–Terry model** | A model of pairwise preferences in which the chance that A beats B depends on the difference of their scores | [§3.7](03_Large_Language_Models.md) |
| **Broadcasting** | Array arithmetic that stretches a smaller array across a larger one without copying | [§1.2](01_Math_and_ML_Foundations.md) |
| **Budget (agent)** | A hard cap on model calls, tokens, time or cost per task | [§9.1](09_AI_Agents_and_Agentic_Systems.md) |

## C

| Term | Meaning | See |
|---|---|---|
| **Calibration** | Agreement between a model's stated confidence and how often it is actually right | [§1.5](01_Math_and_ML_Foundations.md) |
| **Capstone** | One final project that combines the skills of the whole course | [§13.1](13_Capstone_and_Career_Launch.md) |
| **Catastrophic forgetting** | Losing earlier abilities while learning a new task | [§2.13](02_Deep_Learning_and_NLP.md), [§8.12](08_Fine_Tuning_and_Customization.md) |
| **Causal mask** | The mask that stops each token from attending to the tokens after it | [§2.7](02_Deep_Learning_and_NLP.md) |
| **Chain-of-thought** | Prompting, or training, a model to write intermediate reasoning before its answer | [§4.4](04_Prompt_Engineering.md) |
| **Chat template** | The exact text format that turns a list of messages into one token sequence for a given model | [§3.4](03_Large_Language_Models.md), [§8.3](08_Fine_Tuning_and_Customization.md) |
| **Checkpoint (agent)** | The saved state of a run after a step, so it can resume after a crash | [§9.9](09_AI_Agents_and_Agentic_Systems.md) |
| **Checkpointer (LangGraph)** | The component that saves a workflow's state after every step, giving memory, resumption and replay | [§7.6](07_Frameworks_and_Ecosystem.md) |
| **Chunk** | A piece of a document small enough to retrieve and put in a prompt | [§5.7](05_Embeddings_and_Vector_Databases.md), [§6.6](06_Retrieval_Augmented_Generation.md) |
| **Chunked prefill** | Splitting a long prompt's prefill across several engine steps so that it does not stall ongoing decodes | [§3.11](03_Large_Language_Models.md) |
| **Circuit breaker** | A guard that stops calling a dependency that keeps failing, then probes it before trusting it again | [§11.12](11_Production_GenAI_Engineering.md) |
| **Classifier-free guidance** | Pushing the prompt-conditioned noise prediction away from the unconditioned one, to follow the prompt more closely | [§10.11](10_Multimodal_Generative_AI.md) |
| **CLIP** | Image and text encoders trained contrastively so that matching pictures and captions land close in one space | [§10.1](10_Multimodal_Generative_AI.md) |
| **Closed book, oracle** | Answering with no passages / with exactly the right passage: the floor and ceiling of a RAG experiment | [§6.2](06_Retrieval_Augmented_Generation.md) |
| **ColPali** | A retriever that embeds page images as many patch vectors with a vision-language model, with no OCR step | [§10.12](10_Multimodal_Generative_AI.md) |
| **Computational graph** | The record of operations that produced a value, used to compute gradients | [§1.4](01_Math_and_ML_Foundations.md) |
| **Connector (VLM)** | The layer that turns image-patch vectors into language-model tokens, and decides how many there are | [§10.1](10_Multimodal_Generative_AI.md) |
| **Constitutional AI** | Alignment in which a model critiques and revises its own outputs against written principles | [§3.7](03_Large_Language_Models.md) |
| **Constrained decoding** | Masking the tokens that would break a grammar or schema at every decoding step | [§3.6](03_Large_Language_Models.md), [§4.5](04_Prompt_Engineering.md) |
| **Contamination** | Test items, or near copies, that the system saw during training or prompting | [§3.12](03_Large_Language_Models.md), [§12.3](12_LLMOps_Evaluation_and_Deployment.md) |
| **Content hash** | A fingerprint of a text: same text, same hash, so unchanged chunks can be skipped | [§6.3](06_Retrieval_Augmented_Generation.md) |
| **Context compression** | Cutting retrieved passages down to the sentences that matter before prompting | [§6.11](06_Retrieval_Augmented_Generation.md) |
| **Context engineering** | Deciding everything that goes into the model's context, not only the instruction | [§4.1](04_Prompt_Engineering.md) |
| **Context window** | The maximum number of tokens a model can attend to in one call, prompt and output together | [§3.4](03_Large_Language_Models.md) |
| **Continuous batching** | A serving engine that adds and removes sequences at every decoding step instead of waiting for a batch to finish | [§3.11](03_Large_Language_Models.md), [§11.11](11_Production_GenAI_Engineering.md) |
| **Contrastive learning** | Training embeddings by pulling matching pairs together and pushing non-matching pairs apart | [§1.9](01_Math_and_ML_Foundations.md), [§5.1](05_Embeddings_and_Vector_Databases.md) |
| **Corrective, self- and adaptive RAG** | Pipelines that check the retrieval or the answer and react: retry, fall back, or skip retrieval | [§6.19](06_Retrieval_Augmented_Generation.md) |
| **Cosine similarity** | The cosine of the angle between two vectors: their dot product after normalization | [§1.2](01_Math_and_ML_Foundations.md) |
| **Cross-attention** | Attention in which queries come from one sequence and keys and values from another | [§2.9](02_Deep_Learning_and_NLP.md) |
| **Cross-encoder** | A model that reads query and passage together and scores their relevance; accurate but too slow to index | [§5.6](05_Embeddings_and_Vector_Databases.md) |
| **Cross-entropy** | The average negative log-probability a model assigns to the true outcomes; the standard training loss | [§1.3](01_Math_and_ML_Foundations.md) |
| **CTC** | Connectionist temporal classification: collapsing per-frame predictions into text, used in OCR and speech models | [§10.4](10_Multimodal_Generative_AI.md), [§10.5](10_Multimodal_Generative_AI.md) |

## D

| Term | Meaning | See |
|---|---|---|
| **Data leakage** | Information from the test set reaching training or model selection, which inflates scores | [§1.5](01_Math_and_ML_Foundations.md) |
| **Data parallelism** | Training or serving copies of a model on several devices, each on different data | [§3.11](03_Large_Language_Models.md), [§8.4](08_Fine_Tuning_and_Customization.md) |
| **DDIM** | A diffusion sampler that reuses a trained network deterministically and can skip steps | [§10.11](10_Multimodal_Generative_AI.md) |
| **DDP, FSDP** | Copying the whole model to every device / sharding parameters, gradients and optimizer state across devices | [§8.4](08_Fine_Tuning_and_Customization.md) |
| **Decode** | Generating output tokens one step at a time after the prompt has been processed | [§3.9](03_Large_Language_Models.md) |
| **Decoder-only model** | A transformer of causal self-attention blocks that predicts the next token; the design of most LLMs | [§2.11](02_Deep_Learning_and_NLP.md) |
| **Deep dive** | An interview conversation that drills into a project you built | [§13.5](13_Capstone_and_Career_Launch.md) |
| **Deprecation, retirement** | A provider's notice that a model will stop working, and the date it does | [§13.6](13_Capstone_and_Career_Launch.md) |
| **Deskewing** | Rotating a tilted scan straight before reading it | [§10.4](10_Multimodal_Generative_AI.md) |
| **Diarization** | Working out who spoke when in a recording | [§10.7](10_Multimodal_Generative_AI.md) |
| **Diffusion model** | A generator that learns to remove noise step by step, and creates samples by denoising pure noise | [§10.11](10_Multimodal_Generative_AI.md) |
| **Digest (container)** | The content hash that identifies a container image exactly | [§12.12](12_LLMOps_Evaluation_and_Deployment.md) |
| **Distillation** | Training a small student model on the outputs of a larger teacher model | [§8.9](08_Fine_Tuning_and_Customization.md) |
| **Distractor** | A retrieved passage that looks relevant but does not contain the answer | [§6.12](06_Retrieval_Augmented_Generation.md) |
| **Dossier** | A one-page summary of a project (numbers, decisions, failures, limits) prepared for interviews | [§13.5](13_Capstone_and_Career_Launch.md) |
| **DPO** | Direct Preference Optimization: learning from preferred and rejected pairs without a separate reward model | [§3.7](03_Large_Language_Models.md), [§8.11](08_Fine_Tuning_and_Customization.md) |
| **Drift** | A change in production inputs, or in scores, relative to the evaluation data | [§12.17](12_LLMOps_Evaluation_and_Deployment.md) |
| **Dropout** | Randomly zeroing activations during training so the network cannot rely on any single unit | [§1.5](01_Math_and_ML_Foundations.md) |
| **Durable execution** | Runs that survive crashes and long waits by replaying from saved state | [§9.9](09_AI_Agents_and_Agentic_Systems.md) |

## E

| Term | Meaning | See |
|---|---|---|
| **Early stopping** | Ending training when validation performance stops improving | [§1.5](01_Math_and_ML_Foundations.md) |
| **Embedding** | A learned vector that represents a token, text, image or sound so that similar things are close | [§1.9](01_Math_and_ML_Foundations.md), [§5.1](05_Embeddings_and_Vector_Databases.md) |
| **Embedding model** | A model that maps a whole text (or image) to one vector for search and comparison | [§5.1](05_Embeddings_and_Vector_Databases.md) |
| **Endpointing** | Deciding that the user has finished speaking, not just paused | [§10.8](10_Multimodal_Generative_AI.md) |
| **Entropy** | The average surprise of a distribution: high when outcomes are spread out, zero when one is certain | [§1.3](01_Math_and_ML_Foundations.md) |
| **Escape hatch** | A way to reach the raw request and response when a framework's abstraction is not enough | [§7.15](07_Frameworks_and_Ecosystem.md) |
| **Event loop** | One thread that juggles many waiting requests; a blocking call freezes all of them | [§11.3](11_Production_GenAI_Engineering.md) |
| **Exact cache** | Reusing a stored answer only for an identical request | [§11.6](11_Production_GenAI_Engineering.md) |
| **Exit check** | The evidence that shows a milestone is really done | [§13.2](13_Capstone_and_Career_Launch.md) |
| **Exposure bias** | The mismatch between training on true previous tokens and generating from the model's own | [§2.6](02_Deep_Learning_and_NLP.md) |

## F

| Term | Meaning | See |
|---|---|---|
| **Fail open, fail closed** | Continuing without a failed component / refusing to proceed when it fails | [§11.13](11_Production_GenAI_Engineering.md) |
| **Faithfulness** | Support of an answer's claims by the sources it was given | [§6.13](06_Retrieval_Augmented_Generation.md), [§12.8](12_LLMOps_Evaluation_and_Deployment.md) |
| **Few-shot prompting** | Putting a few worked examples in the prompt | [§4.3](04_Prompt_Engineering.md) |
| **Fine-tuning** | Continuing to train a pretrained model on data for a specific task or behavior | [§2.13](02_Deep_Learning_and_NLP.md), [§8.1](08_Fine_Tuning_and_Customization.md) |
| **FlashAttention** | An exact attention algorithm that avoids writing the full score matrix to slow memory | [§3.11](03_Large_Language_Models.md) |
| **Flow matching** | Training a generator to predict a velocity that carries noise to data along straight paths | [§10.11](10_Multimodal_Generative_AI.md) |
| **Follow-up ladder** | A chain of interview questions, each asking for evidence the last answer did not give | [§13.5](13_Capstone_and_Career_Launch.md) |
| **Full duplex** | Listening and speaking at the same time | [§10.8](10_Multimodal_Generative_AI.md) |
| **Full fine-tuning** | Training every weight of a model | [§2.13](02_Deep_Learning_and_NLP.md), [§8.4](08_Fine_Tuning_and_Customization.md) |
| **Full jitter** | Waiting a random time between zero and the backoff limit before a retry | [§11.12](11_Production_GenAI_Engineering.md) |
| **Function calling** | See tool calling | [§4.6](04_Prompt_Engineering.md) |

## G

| Term | Meaning | See |
|---|---|---|
| **Golden set** | A versioned, labeled set of test items that every change is evaluated on | [§3.12](03_Large_Language_Models.md), [§12.3](12_LLMOps_Evaluation_and_Deployment.md) |
| **Goodput** | Throughput counted only from requests that met their latency targets | [§3.11](03_Large_Language_Models.md) |
| **Gradient** | The vector of partial derivatives showing how the loss changes with each weight | [§1.4](01_Math_and_ML_Foundations.md) |
| **Gradient accumulation** | Summing gradients over several small batches before one update, to simulate a larger batch | [§1.8](01_Math_and_ML_Foundations.md) |
| **Gradient clipping** | Scaling down gradients whose norm exceeds a limit, to stop unstable updates | [§1.8](01_Math_and_ML_Foundations.md) |
| **Gradient descent** | Repeatedly moving the weights a small step against the gradient of the loss | [§1.7](01_Math_and_ML_Foundations.md) |
| **Greedy decoding** | Always choosing the most probable next token | [§3.6](03_Large_Language_Models.md) |
| **Grounded answer** | An answer whose every claim is supported by the passages provided | [§6.13](06_Retrieval_Augmented_Generation.md) |
| **Grouped-query attention (GQA)** | Attention in which groups of query heads share one key–value head, shrinking the KV cache | [§2.8](02_Deep_Learning_and_NLP.md) |
| **GRPO** | Group relative policy optimization: sample several replies, score them, reinforce those above the group's average | [§3.7](03_Large_Language_Models.md), [§8.11](08_Fine_Tuning_and_Customization.md) |
| **Guardrail metric** | A metric, such as cost or refusal rate, that must not get worse while the primary metric improves | [§12.9](12_LLMOps_Evaluation_and_Deployment.md) |

## H

| Term | Meaning | See |
|---|---|---|
| **Hallucination** | Fluent output that is not supported by the input or by facts | [§3.8](03_Large_Language_Models.md) |
| **HNSW** | Hierarchical navigable small world: a layered graph index for approximate nearest-neighbor search | [§5.10](05_Embeddings_and_Vector_Databases.md) |
| **Human-in-the-loop** | A person approves, edits or rejects an action before it happens | [§9.13](09_AI_Agents_and_Agentic_Systems.md) |
| **Hybrid search** | Running keyword and semantic search and merging the two ranked lists | [§5.5](05_Embeddings_and_Vector_Databases.md), [§6.8](06_Retrieval_Augmented_Generation.md) |
| **HyDE** | Searching with an answer the model imagines, instead of the question itself | [§6.9](06_Retrieval_Augmented_Generation.md) |

## I

| Term | Meaning | See |
|---|---|---|
| **Idempotency key** | An ID sent with an action so that repeating it has no further effect | [§9.9](09_AI_Agents_and_Agentic_Systems.md), [§11.5](11_Production_GenAI_Engineering.md) |
| **Idempotent** | Running it twice leaves the same result as running it once, so retries are safe | [§6.3](06_Retrieval_Augmented_Generation.md) |
| **In-batch negatives** | Using the other pairs in a training batch as the non-matching examples for contrastive learning | [§5.1](05_Embeddings_and_Vector_Databases.md) |
| **In-context learning** | A model performing a task from instructions and examples in its prompt, with no weight updates | [§4.3](04_Prompt_Engineering.md) |
| **Indirect prompt injection** | Instructions hidden in content the system reads (pages, documents, tickets, images) | [§4.8](04_Prompt_Engineering.md), [§9.16](09_AI_Agents_and_Agentic_Systems.md) |
| **Induction head** | An attention pattern that finds an earlier occurrence of the current token and copies what followed it | [§2.8](02_Deep_Learning_and_NLP.md) |
| **InfoNCE** | The contrastive loss that asks each example to pick its true partner from a batch of candidates | [§1.9](01_Math_and_ML_Foundations.md), [§5.1](05_Embeddings_and_Vector_Databases.md) |
| **Ingestion pipeline** | The job that turns raw files into indexed chunks and keeps them in sync with their sources | [§6.3](06_Retrieval_Augmented_Generation.md) |
| **Instruction hierarchy** | The rule that system and developer instructions outrank user messages, which outrank tool outputs | [§4.2](04_Prompt_Engineering.md) |
| **Interrupt (LangGraph)** | Pausing a run, saving its state, and resuming later with a person's decision | [§9.11](09_AI_Agents_and_Agentic_Systems.md) |
| **Inverted file index (IVF)** | An index that clusters vectors and searches only the clusters nearest the query | [§5.11](05_Embeddings_and_Vector_Databases.md) |
| **Inverted index** | A map from each term to the documents that contain it: the core of keyword search | [§5.4](05_Embeddings_and_Vector_Databases.md) |

## J

| Term | Meaning | See |
|---|---|---|
| **Jaccard similarity** | The size of the intersection of two sets divided by the size of their union | [§3.1](03_Large_Language_Models.md) |

## K

| Term | Meaning | See |
|---|---|---|
| **KL divergence** | Kullback–Leibler divergence: how much one probability distribution differs from a reference one | [§1.3](01_Math_and_ML_Foundations.md) |
| **Knowledge graph** | Entities as nodes and relationships as edges, so retrieval can follow links | [§6.17](06_Retrieval_Augmented_Generation.md) |
| **KV cache** | The stored keys and values of past tokens, reused at every decoding step; it limits how many sequences fit on a GPU | [§3.9](03_Large_Language_Models.md), [§11.11](11_Production_GenAI_Engineering.md) |

## L

| Term | Meaning | See |
|---|---|---|
| **Late chunking** | Embedding a whole document first, then pooling token vectors into chunk vectors | [§5.7](05_Embeddings_and_Vector_Databases.md) |
| **Late interaction** | Scoring a query against a passage by matching each query token to its best passage token (ColBERT) | [§5.6](05_Embeddings_and_Vector_Databases.md) |
| **Latent diffusion** | Running diffusion in an autoencoder's compressed latent space and decoding to pixels once at the end | [§10.11](10_Multimodal_Generative_AI.md) |
| **Layer normalization** | Rescaling each token's vector to zero mean and unit variance, with learned scale and shift | [§1.10](01_Math_and_ML_Foundations.md) |
| **Learning rate** | The size of each gradient-descent step | [§1.7](01_Math_and_ML_Foundations.md) |
| **Lethal trifecta** | Private data, untrusted content and a way to send data out: together, data theft is possible | [§4.8](04_Prompt_Engineering.md), [§9.16](09_AI_Agents_and_Agentic_Systems.md) |
| **Linear probe** | A simple classifier trained on a frozen model's embeddings | [§10.1](10_Multimodal_Generative_AI.md) |
| **Little's law** | Requests in flight = arrival rate × time per request | [§11.3](11_Production_GenAI_Engineering.md) |
| **LLM-as-a-judge** | A model that grades outputs, pointwise or by comparing two answers | [§12.5](12_LLMOps_Evaluation_and_Deployment.md) |
| **Load shedding** | Refusing excess requests at once instead of queueing them | [§11.13](11_Production_GenAI_Engineering.md) |
| **Logits** | The raw scores a model outputs for each possible next token, before softmax | [§1.3](01_Math_and_ML_Foundations.md), [§3.5](03_Large_Language_Models.md) |
| **Log-mel spectrogram** | Audio as an image: time against pitch bands, with energies on a log scale | [§10.5](10_Multimodal_Generative_AI.md) |
| **Log-probability** | The logarithm of the probability a model gives a token; useful for confidence and scoring | [§3.5](03_Large_Language_Models.md) |
| **LoRA** | Low-Rank Adaptation: training a small low-rank update beside each frozen weight matrix | [§1.2](01_Math_and_ML_Foundations.md), [§8.6](08_Fine_Tuning_and_Customization.md) |
| **Loss mask** | The choice of which tokens are graded during fine-tuning; usually only the assistant's reply | [§8.3](08_Fine_Tuning_and_Customization.md) |
| **Lost in the middle** | Models use the start and end of a long prompt better than its middle | [§6.12](06_Retrieval_Augmented_Generation.md) |
| **LSTM** | Long short-term memory: a recurrent network whose gated cell state carries information over long sequences | [§2.5](02_Deep_Learning_and_NLP.md) |

## M

| Term | Meaning | See |
|---|---|---|
| **Manifest (model)** | A machine-readable record of how a model was made: base, data, settings and results | [§8.16](08_Fine_Tuning_and_Customization.md) |
| **Matryoshka embeddings** | Embeddings trained so that their first dimensions alone still work, allowing shorter vectors | [§5.3](05_Embeddings_and_Vector_Databases.md) |
| **Maximum-likelihood estimation (MLE)** | Choosing parameters that make the observed data most probable | [§1.3](01_Math_and_ML_Foundations.md) |
| **McNemar test** | A paired test that compares two systems using only the items on which they disagree | [§1.11](01_Math_and_ML_Foundations.md), [§4.10](04_Prompt_Engineering.md) |
| **MCP** | Model Context Protocol: a standard way for applications to connect to tool and data servers | [§4.6](04_Prompt_Engineering.md), [§9.3](09_AI_Agents_and_Agentic_Systems.md) |
| **Mean opinion score (MOS)** | Listeners rating synthetic speech from 1 to 5 | [§10.6](10_Multimodal_Generative_AI.md) |
| **Merging (models)** | Folding an adapter into the weights, or combining several fine-tuned models into one | [§8.13](08_Fine_Tuning_and_Customization.md) |
| **Middleware (LangChain)** | A hook that sees every model and tool call of an agent: logging, limits, redaction | [§7.6](07_Frameworks_and_Ecosystem.md) |
| **MinHash** | A technique that finds near-duplicate documents without comparing every pair | [§3.1](03_Large_Language_Models.md), [§6.5](06_Retrieval_Augmented_Generation.md) |
| **Min-p sampling** | Keeping only tokens whose probability is at least a fraction of the top token's | [§3.6](03_Large_Language_Models.md) |
| **Mixture of experts (MoE)** | A model whose feed-forward layers are many experts, of which a router picks a few per token | [§2.9](02_Deep_Learning_and_NLP.md), [§3.2](03_Large_Language_Models.md) |
| **Modality** | A kind of input or output: text, image, audio, video | [§10.10](10_Multimodal_Generative_AI.md) |
| **Modality gap** | Images and texts occupying separate regions of a shared embedding space | [§10.10](10_Multimodal_Generative_AI.md) |
| **Model card** | A short document describing a model's intended use, evaluation and limits | [§8.14](08_Fine_Tuning_and_Customization.md), [§13.3](13_Capstone_and_Career_Launch.md) |
| **Multi-head attention** | Several attention operations in parallel, each with its own projections, concatenated | [§2.8](02_Deep_Learning_and_NLP.md) |
| **Multi-hop question** | A question that needs two or more passages, where one leads to the next | [§6.16](06_Retrieval_Augmented_Generation.md) |
| **Multimodal RAG** | Retrieval over charts, scans and images as well as text | [§10.12](10_Multimodal_Generative_AI.md) |
| **Multi-query attention (MQA)** | Attention in which all query heads share a single key–value head | [§2.8](02_Deep_Learning_and_NLP.md) |
| **Multi-query retrieval** | Searching with several rephrasings of the question and merging the results | [§6.9](06_Retrieval_Augmented_Generation.md) |
| **Must-pass item** | A test case whose failure blocks a release by itself | [§12.9](12_LLMOps_Evaluation_and_Deployment.md) |

## N

| Term | Meaning | See |
|---|---|---|
| **NDCG** | Normalized discounted cumulative gain: a ranking metric that rewards relevant results near the top | [§5.3](05_Embeddings_and_Vector_Databases.md) |
| **Negative log-likelihood** | Minus the log-probability of the observed data under the model; cross-entropy averaged over tokens | [§1.3](01_Math_and_ML_Foundations.md) |
| **NF4** | A 4-bit number format whose 16 levels sit where normally distributed weights fall | [§8.7](08_Fine_Tuning_and_Customization.md) |
| **NLI (natural language inference)** | Judging whether one text entails, contradicts or does not address another; used to check claims | [§6.13](06_Retrieval_Augmented_Generation.md), [§12.4](12_LLMOps_Evaluation_and_Deployment.md) |
| **Non-inferiority** | "Not worse by more than a margin fixed in advance" | [§12.9](12_LLMOps_Evaluation_and_Deployment.md) |
| **Normalization (text)** | Rewriting text to a standard form (Unicode form, case, numbers) before tokenizing or scoring | [§2.2](02_Deep_Learning_and_NLP.md), [§10.5](10_Multimodal_Generative_AI.md) |
| **Nucleus sampling (top-p)** | Sampling only from the smallest set of tokens whose probabilities add up to p | [§3.6](03_Large_Language_Models.md) |

## O

| Term | Meaning | See |
|---|---|---|
| **OCR** | Optical character recognition: reading text from a picture of it | [§10.4](10_Multimodal_Generative_AI.md) |
| **OIDC (in CI)** | Short-lived cloud credentials for CI jobs, instead of stored keys | [§12.11](12_LLMOps_Evaluation_and_Deployment.md) |
| **OpenAI-compatible server** | Any server (vLLM, Ollama, llama.cpp) that accepts OpenAI's request format | [§7.2](07_Frameworks_and_Ecosystem.md) |
| **Open-weight model** | A model whose weights can be downloaded, under a license that may restrict use | [§3.13](03_Large_Language_Models.md) |
| **Optimizer state** | The running statistics an optimizer keeps per weight: two values for AdamW | [§8.4](08_Fine_Tuning_and_Customization.md) |
| **Overfitting** | Fitting the training data so closely that performance on new data falls | [§1.5](01_Math_and_ML_Foundations.md) |

## P

| Term | Meaning | See |
|---|---|---|
| **Paged attention** | Storing the KV cache in fixed-size blocks, like virtual memory, so that little memory is wasted | [§3.9](03_Large_Language_Models.md) |
| **Paired test** | A comparison of two versions on the same items, item by item | [§1.3](01_Math_and_ML_Foundations.md), [§12.3](12_LLMOps_Evaluation_and_Deployment.md) |
| **Parameter-efficient fine-tuning (PEFT)** | Freezing the model and training a small add-on | [§8.5](08_Fine_Tuning_and_Customization.md) |
| **Parametric knowledge** | What a model memorized in its weights during training | [§6.1](06_Retrieval_Augmented_Generation.md) |
| **Parent–child retrieval** | Retrieving small chunks for precision and returning their larger parent sections for context | [§5.7](05_Embeddings_and_Vector_Databases.md), [§6.15](06_Retrieval_Augmented_Generation.md) |
| **pass@k, pass^k** | Solved in at least one of k tries / solved in all k tries | [§9.14](09_AI_Agents_and_Agentic_Systems.md) |
| **Patch (image)** | A small square of an image, treated as one token by a vision transformer | [§10.1](10_Multimodal_Generative_AI.md) |
| **Peeking** | Checking an A/B test repeatedly and stopping at the first significant result | [§12.17](12_LLMOps_Evaluation_and_Deployment.md) |
| **Perplexity** | The exponential of the average negative log-likelihood per token; lower means the text was less surprising | [§1.3](01_Math_and_ML_Foundations.md), [§3.5](03_Large_Language_Models.md) |
| **Pipeline parallelism** | Splitting a model's layers across devices, which pass activations along like a pipeline | [§3.11](03_Large_Language_Models.md) |
| **Plan-and-execute** | An agent design in which the model writes the whole plan first and code runs it | [§9.6](09_AI_Agents_and_Agentic_Systems.md) |
| **Position bias (judge)** | A judge's preference for the answer in the first (or second) position | [§12.5](12_LLMOps_Evaluation_and_Deployment.md) |
| **Position embedding** | Information added to tokens so that order-blind attention knows where each token is | [§2.10](02_Deep_Learning_and_NLP.md) |
| **Post-training** | Everything after pretraining that makes a base model an assistant: fine-tuning and preference learning | [§3.1](03_Large_Language_Models.md), [§3.7](03_Large_Language_Models.md) |
| **Power (statistical)** | The probability that a test detects a real difference of a given size | [§12.3](12_LLMOps_Evaluation_and_Deployment.md) |
| **Prefill** | Processing the whole prompt in parallel before the first output token | [§2.16](02_Deep_Learning_and_NLP.md), [§3.9](03_Large_Language_Models.md) |
| **Prefix caching** | Reusing the KV cache of a prompt prefix that an earlier request already processed | [§3.9](03_Large_Language_Models.md), [§11.6](11_Production_GenAI_Engineering.md) |
| **Pretraining** | Training a model to predict the next token on a very large corpus | [§3.1](03_Large_Language_Models.md) |
| **Principal** | The verified caller of a request: tenant, user and roles | [§11.14](11_Production_GenAI_Engineering.md) |
| **Problem details** | The standard JSON shape for HTTP errors (RFC 9457) | [§11.13](11_Production_GenAI_Engineering.md) |
| **Product quantization (PQ)** | Compressing vectors by splitting them into pieces and replacing each piece with a code from a small codebook | [§5.11](05_Embeddings_and_Vector_Databases.md) |
| **Prompt cache** | A provider's reuse of an already processed prompt prefix, billed at a discount | [§11.6](11_Production_GenAI_Engineering.md) |
| **Prompt chaining** | Splitting a task into several model calls, each with its own prompt, connected by code | [§4.7](04_Prompt_Engineering.md) |
| **Prompt injection** | Input that tries to override a system's instructions | [§4.8](04_Prompt_Engineering.md) |
| **Prompt registry** | A store of numbered prompt versions, with aliases such as `production` | [§12.10](12_LLMOps_Evaluation_and_Deployment.md) |
| **Prosody** | The pitch, rhythm, emphasis and pauses of speech | [§10.6](10_Multimodal_Generative_AI.md) |

## Q

| Term | Meaning | See |
|---|---|---|
| **QLoRA** | A LoRA adapter trained on top of a frozen 4-bit base model | [§8.7](08_Fine_Tuning_and_Customization.md) |
| **Quantization** | Storing weights (and sometimes activations or the KV cache) in fewer bits | [§3.10](03_Large_Language_Models.md), [§8.14](08_Fine_Tuning_and_Customization.md) |
| **Query rewriting** | Changing the search query before retrieval: rephrasing, expanding or decomposing the question | [§6.9](06_Retrieval_Augmented_Generation.md) |
| **Query routing** | Sending a question to the right index or tool, or to several and merging the results | [§6.20](06_Retrieval_Augmented_Generation.md) |

## R

| Term | Meaning | See |
|---|---|---|
| **RAG** | Retrieval-augmented generation: look the facts up first, then answer from what was found | [§6.1](06_Retrieval_Augmented_Generation.md) |
| **Rank (matrix)** | The number of independent directions a matrix maps onto; LoRA uses low-rank updates | [§1.2](01_Math_and_ML_Foundations.md) |
| **Rate limit** | A cap on how many requests or tokens a caller may send per unit of time | [§11.10](11_Production_GenAI_Engineering.md) |
| **ReAct** | An agent pattern that alternates reasoning, an action and an observation | [§9.5](09_AI_Agents_and_Agentic_Systems.md) |
| **Real-time factor (RTF)** | Processing time divided by audio duration | [§10.5](10_Multimodal_Generative_AI.md) |
| **Recall@k** | The share of questions whose right passage is in the top k results | [§5.3](05_Embeddings_and_Vector_Databases.md), [§6.8](06_Retrieval_Augmented_Generation.md) |
| **Reciprocal rank fusion (RRF)** | Merging ranked lists by summing 1 / (k + rank), ignoring the scales of the scores | [§5.5](05_Embeddings_and_Vector_Databases.md) |
| **Reference model** | The frozen starting point that DPO measures every change against | [§8.11](08_Fine_Tuning_and_Customization.md) |
| **Reflection** | An agent checking and fixing its own work, ideally with outside feedback such as an error message | [§9.7](09_AI_Agents_and_Agentic_Systems.md) |
| **Regression (evaluation)** | An item, slice or metric that got worse after a change | [§12.9](12_LLMOps_Evaluation_and_Deployment.md) |
| **Regularization** | Anything that reduces overfitting, such as weight decay, dropout or more data | [§1.5](01_Math_and_ML_Foundations.md) |
| **Reranker** | A slower model that re-scores the top retrieved candidates, usually a cross-encoder | [§5.6](05_Embeddings_and_Vector_Databases.md), [§6.11](06_Retrieval_Augmented_Generation.md) |
| **Reserve and settle** | Counting the worst-case cost when a call starts and correcting it when the usage arrives | [§11.10](11_Production_GenAI_Engineering.md) |
| **Residual connection** | Adding a layer's input to its output, so information and gradients can skip the layer | [§1.4](01_Math_and_ML_Foundations.md), [§2.9](02_Deep_Learning_and_NLP.md) |
| **Retry budget** | Allowing retries only up to a share of normal traffic | [§11.12](11_Production_GenAI_Engineering.md) |
| **Revision pinning** | Loading a model or dataset at a fixed commit so that it cannot change under you | [§7.11](07_Frameworks_and_Ecosystem.md) |
| **Reward hacking** | Earning the reward without doing the task | [§3.7](03_Large_Language_Models.md), [§8.11](08_Fine_Tuning_and_Customization.md) |
| **Reward model** | A model trained on human preferences to score replies, used for reinforcement learning | [§3.7](03_Large_Language_Models.md) |
| **RLHF** | Reinforcement learning from human feedback: optimizing a model against a reward model trained on preferences | [§3.7](03_Large_Language_Models.md) |
| **RMSNorm** | Layer normalization without mean subtraction: scaling by the root mean square | [§1.10](01_Math_and_ML_Foundations.md) |
| **Roofline model** | A performance model in which a kernel is limited by compute or by memory bandwidth; the ridge point separates them | [§3.11](03_Large_Language_Models.md), [§12.16](12_LLMOps_Evaluation_and_Deployment.md) |
| **RoPE** | Rotary position embedding: rotating queries and keys by angles that depend on position | [§2.10](02_Deep_Learning_and_NLP.md) |
| **Row-level security** | A database feature that hides other tenants' rows from every query | [§11.14](11_Production_GenAI_Engineering.md) |
| **Runnable (LangChain)** | Anything with `invoke`, `batch` and `stream`; chains are runnables joined by the pipe operator | [§7.6](07_Frameworks_and_Ecosystem.md) |

## S

| Term | Meaning | See |
|---|---|---|
| **Safetensors** | A file format for model weights that loads fast and cannot run code | [§3.1](03_Large_Language_Models.md) |
| **Saga** | A multi-step change with a compensating action for each step, to undo the completed ones if a later step fails | [§9.15](09_AI_Agents_and_Agentic_Systems.md) |
| **Scaled dot-product attention** | Attention scores computed as query–key dot products divided by the square root of the key dimension | [§2.7](02_Deep_Learning_and_NLP.md) |
| **Self-attention** | Attention in which queries, keys and values all come from the same sequence | [§2.7](02_Deep_Learning_and_NLP.md) |
| **Self-consistency** | Sampling several reasoning paths and taking the majority answer | [§4.4](04_Prompt_Engineering.md) |
| **Self-querying** | Letting the model turn part of the question into a metadata filter | [§6.10](06_Retrieval_Augmented_Generation.md) |
| **Semantic cache** | Reusing a stored answer for a similar, not identical, question | [§11.6](11_Production_GenAI_Engineering.md) |
| **Semantic (dense) search** | Retrieval by embedding similarity rather than shared words | [§5.1](05_Embeddings_and_Vector_Databases.md), [§6.8](06_Retrieval_Augmented_Generation.md) |
| **Semantic entropy** | Uncertainty measured over the meanings of several sampled answers, used to detect hallucination | [§3.8](03_Large_Language_Models.md) |
| **Server-sent events (SSE)** | A response that stays open and sends events as text lines; the usual way to stream tokens | [§11.4](11_Production_GenAI_Engineering.md) |
| **SFT (supervised fine-tuning)** | Training on example conversations to write the assistant's replies | [§8.3](08_Fine_Tuning_and_Customization.md) |
| **SigLIP** | A CLIP variant that scores each image–caption pair with an independent sigmoid | [§10.1](10_Multimodal_Generative_AI.md) |
| **Slice** | A subset of evaluation items that share a property (a topic, a language, a customer) | [§12.3](12_LLMOps_Evaluation_and_Deployment.md) |
| **Softmax** | The function that turns logits into probabilities that add up to one | [§1.3](01_Math_and_ML_Foundations.md) |
| **Span, trace** | One timed step / all the steps of one request | [§11.18](11_Production_GenAI_Engineering.md) |
| **Speculative decoding** | A small draft model proposes several tokens that the large model verifies in one pass | [§3.11](03_Large_Language_Models.md) |
| **Speech-to-speech model** | One model that listens and speaks, without a text step in between | [§10.8](10_Multimodal_Generative_AI.md) |
| **Standard error** | The typical distance between an estimate and the true value, from sampling alone | [§1.3](01_Math_and_ML_Foundations.md) |
| **Stochastic gradient descent (SGD)** | Gradient descent on random mini-batches instead of the whole dataset | [§1.7](01_Math_and_ML_Foundations.md) |
| **Stop sequence** | A string that ends generation when the model produces it | [§3.6](03_Large_Language_Models.md) |
| **Structured output** | Asking for JSON that must match a schema; constrained decoding enforces the shape | [§4.5](04_Prompt_Engineering.md), [§7.2](07_Frameworks_and_Ecosystem.md) |
| **Supervisor, specialist** | An agent that routes work / an agent with a narrow job and its own tools | [§9.12](09_AI_Agents_and_Agentic_Systems.md) |
| **SwiGLU** | A gated feed-forward layer used in most current LLMs | [§2.9](02_Deep_Learning_and_NLP.md) |
| **Sycophancy** | A model agreeing with the user, or flattering them, instead of being correct | [§3.7](03_Large_Language_Models.md) |
| **System prompt** | Instructions from the application that frame every conversation | [§4.2](04_Prompt_Engineering.md) |

## T

| Term | Meaning | See |
|---|---|---|
| **Target modules** | The weight matrices that receive a LoRA adapter | [§8.6](08_Fine_Tuning_and_Customization.md) |
| **Teacher forcing** | Training a sequence model on the true previous tokens instead of its own predictions | [§2.6](02_Deep_Learning_and_NLP.md) |
| **Temperature** | A divisor on the logits before softmax: low values sharpen the distribution, high values flatten it | [§1.3](01_Math_and_ML_Foundations.md), [§3.6](03_Large_Language_Models.md) |
| **Tensor parallelism** | Splitting each layer's matrices across devices that compute in parallel | [§3.11](03_Large_Language_Models.md) |
| **Test-time compute** | Spending more computation at inference, for example longer reasoning or several samples | [§3.7](03_Large_Language_Models.md) |
| **Text layer** | The characters stored inside a born-digital PDF | [§10.4](10_Multimodal_Generative_AI.md) |
| **Text-to-speech (TTS)** | Producing speech audio from text | [§10.6](10_Multimodal_Generative_AI.md) |
| **TF-IDF** | Weighting a term by its frequency in a document and its rarity across documents | [§5.4](05_Embeddings_and_Vector_Databases.md) |
| **Tiling (images)** | Cutting a large image into encoder-sized tiles, each of which costs tokens | [§10.1](10_Multimodal_Generative_AI.md), [§10.3](10_Multimodal_Generative_AI.md) |
| **Time per output token (TPOT)** | The time between output tokens after the first | [§3.9](03_Large_Language_Models.md) |
| **Time to first token (TTFT)** | The time from sending a request to receiving its first output token | [§3.9](03_Large_Language_Models.md) |
| **Token** | The unit a model reads and writes: a word, a piece of a word, a byte or a punctuation mark | [§2.3](02_Deep_Learning_and_NLP.md) |
| **Token bucket** | A limiter that refills at a fixed rate up to a capacity, allowing short bursts | [§11.10](11_Production_GenAI_Engineering.md) |
| **Tokenizer** | The component that splits text into tokens and maps them to IDs | [§2.3](02_Deep_Learning_and_NLP.md) |
| **Tool calling** | A model producing a structured request to run a function, which your code executes and returns | [§4.6](04_Prompt_Engineering.md), [§9.3](09_AI_Agents_and_Agentic_Systems.md) |
| **Top-k sampling** | Sampling only from the k most probable next tokens | [§3.6](03_Large_Language_Models.md) |
| **Transfer learning** | Reusing what a model learned on one task as the starting point for another | [§1.9](01_Math_and_ML_Foundations.md), [§2.13](02_Deep_Learning_and_NLP.md) |
| **Transformer** | The architecture of attention and feed-forward blocks with residual connections behind all current LLMs | [§2.9](02_Deep_Learning_and_NLP.md) |

## U

| Term | Meaning | See |
|---|---|---|
| **Underfitting** | A model too simple, or trained too little, to fit even the training data | [§1.5](01_Math_and_ML_Foundations.md) |

## V

| Term | Meaning | See |
|---|---|---|
| **VAD (voice activity detection)** | Detecting whether someone is speaking right now | [§10.7](10_Multimodal_Generative_AI.md) |
| **Validation set** | Data held out from training to choose settings and stop training | [§1.5](01_Math_and_ML_Foundations.md) |
| **Vector database** | A database that stores vectors with metadata and serves approximate nearest-neighbor search | [§5.12](05_Embeddings_and_Vector_Databases.md) |
| **Vertical slice** | A thin piece of functionality that goes through every layer of the system | [§13.2](13_Capstone_and_Career_Launch.md) |
| **Vision-language model (VLM)** | An image encoder, a connector and a language model that answers in text about images | [§10.1](10_Multimodal_Generative_AI.md) |
| **Vision Transformer (ViT)** | A transformer encoder over image patches | [§10.1](10_Multimodal_Generative_AI.md) |
| **Vocoder** | The model that turns a spectrogram into a waveform | [§10.6](10_Multimodal_Generative_AI.md) |

## W

| Term | Meaning | See |
|---|---|---|
| **Walking skeleton** | The thinnest vertical slice that is deployed end to end | [§13.2](13_Capstone_and_Career_Launch.md) |
| **Weight decay** | Shrinking weights a little at every step, a form of regularization | [§1.5](01_Math_and_ML_Foundations.md) |
| **Weight tying** | Sharing the token-embedding matrix with the output layer | [§2.9](02_Deep_Learning_and_NLP.md) |
| **Wilson interval** | A confidence interval for a proportion that behaves well near 0 and 1 and with small samples | [§1.11](01_Math_and_ML_Foundations.md) |
| **Wire format** | The exact JSON shape of a request and response on the network | [§7.2](07_Frameworks_and_Ecosystem.md) |
| **Word error rate (WER)** | Substitutions, deletions and insertions needed to match the reference transcript, per reference word | [§10.5](10_Multimodal_Generative_AI.md) |
| **Workflow** | A system in which your code decides the steps and the model fills them in | [§9.1](09_AI_Agents_and_Agentic_Systems.md) |
| **Workload identity** | A cloud identity for a running service, so that it needs no stored password | [§11.15](11_Production_GenAI_Engineering.md) |

## Z

| Term | Meaning | See |
|---|---|---|
| **Zero-shot classification** | Classifying with class names written as captions or instructions, without labeled training examples | [§10.1](10_Multimodal_Generative_AI.md) |
| **Zero-shot prompting** | Asking for a task with instructions only, without examples | [§4.3](04_Prompt_Engineering.md) |
