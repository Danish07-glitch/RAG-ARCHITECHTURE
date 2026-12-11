# Resources

> **Appendix** · 242 resources (documentation, courses, books, tools, standards and datasets), sorted by
> what they are for · The 361 research papers are in [Papers.md](Papers.md) · Every entry is cited in at
> least one chapter's References section, and the Chapters column links to the chapters that cite it
>
> These links point to living pages. Documentation moves, products are renamed and prices change, so when
> a link breaks, search the publisher's site for the title. Prices and limits quoted in the chapters were
> correct when written; check the page itself before relying on one.

> **In plain words.** You do not need to read everything here. Each chapter already tells you what to read
> next; this page collects those links in one place and sorts them by purpose, so that you can find the
> official documentation for a tool, a course for a topic or the specification behind an API when you need
> it.

---

## How to Use These Resources

**Documentation first.** For any tool, the official documentation is the reference: it is current,
complete and written by the people who maintain the tool. Read a blog post or a video to get started, then
switch to the documentation as soon as you are writing code.

**Follow the course.** Each table has a Chapters column. Read a resource while you are working on the
chapter that cites it, when you have a problem it solves, rather than in a block beforehand.

**Read with a question.** Open a page to answer a specific question (how does this library stream tokens,
what does this status code mean) and stop when it is answered. Skim the table of contents once so that you
know what else is there.

**Keep your own short list.** Bookmark the documentation of the stack you actually use, usually one model
provider, one framework, one vector store and one serving engine, and the release notes in [Staying
Current](#staying-current).

### Start Here

Twelve resources that repay the time early on, in course order. Each also appears in its section below.

| Resource | Why start with it | Chapters |
|---|---|---|
| [PyTorch autograd tutorial](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) | How PyTorch computes gradients; read it next to micrograd | [1](../01_Math_and_ML_Foundations.md) |
| Andrej Karpathy, [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) (video course) | Builds backpropagation, then a small GPT, from scratch in code | [1](../01_Math_and_ML_Foundations.md) |
| Stanford CS224N, [*Natural Language Processing with Deep Learning*](https://web.stanford.edu/class/cs224n/) | University lectures on word vectors, recurrent networks and transformers | [2](../02_Deep_Learning_and_NLP.md) |
| Hugging Face [*LLM Course*](https://huggingface.co/learn/llm-course) | Hands-on use of the Transformers, Datasets and Tokenizers libraries the labs rely on | [2](../02_Deep_Learning_and_NLP.md) |
| Stanford CS336, [*Language Modeling from Scratch*](https://stanford-cs336.github.io/spring2025/) | Builds a language model end to end: tokenizer, transformer, training, scaling and inference | [3](../03_Large_Language_Models.md) |
| [vLLM documentation](https://docs.vllm.ai/) | Open-source serving engine with PagedAttention, continuous batching and an OpenAI-compatible server | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md) |
| OWASP GenAI Security Project, [*Top 10 for LLM Applications*](https://genai.owasp.org/llm-top-10/) | A shared checklist of risks for LLM applications, from prompt injection to excessive agency | [4](../04_Prompt_Engineering.md), [11](../11_Production_GenAI_Engineering.md) |
| Anthropic, [*Building Effective Agents*](https://www.anthropic.com/engineering/building-effective-agents) (2024) | When a fixed workflow is enough and when an agent is worth its cost, with the common patterns | [4](../04_Prompt_Engineering.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Anthropic, [*Messages API*](https://platform.claude.com/docs/en/api/messages) and feature guides (tool use, structured outputs, prompt caching, streaming) | The reference for every Claude call in the course, with a guide for each feature | [7](../07_Frameworks_and_Ecosystem.md) |
| [OpenAI API reference, Chat Completions and Responses](https://platform.openai.com/docs/api-reference) | The Chat Completions and Responses APIs; many serving engines copy this interface | [7](../07_Frameworks_and_Ecosystem.md) |
| [LangGraph documentation (Python)](https://docs.langchain.com/oss/python/langgraph/overview) | Graph orchestration with state, persistence and human approval; Chapter 9 builds on it | [7](../07_Frameworks_and_Ecosystem.md) |
| [LlamaIndex documentation](https://developers.llamaindex.ai/python/framework/) | A data-centred framework for ingestion, indexing and retrieval pipelines | [7](../07_Frameworks_and_Ecosystem.md) |

### Contents

1. [Courses, Books and Lectures](#courses-books-and-lectures)
2. [Model Provider Documentation](#model-provider-documentation)
3. [Frameworks and Libraries](#frameworks-and-libraries)
4. [Serving and Inference Engines](#serving-and-inference-engines)
5. [Vector Databases and Search](#vector-databases-and-search)
6. [Agents and Protocols](#agents-and-protocols)
7. [Multimodal Tools](#multimodal-tools)
8. [Evaluation, Benchmarks and Leaderboards](#evaluation-benchmarks-and-leaderboards)
9. [Observability](#observability)
10. [Security and Privacy](#security-and-privacy)
11. [Backend Engineering and Reliability](#backend-engineering-and-reliability)
12. [Deployment: Containers, Kubernetes and Cloud](#deployment-containers-kubernetes-and-cloud)
13. [CI/CD, Repositories and Documentation](#cicd-repositories-and-documentation)
14. [Standards and Specifications](#standards-and-specifications)
15. [Essays and Engineering Blogs](#essays-and-engineering-blogs)
16. [Models and Datasets Used in the Labs](#models-and-datasets-used-in-the-labs)
17. [Staying Current](#staying-current)

The research papers are listed separately, by chapter, in [Papers.md](Papers.md). The
[Glossary](../Glossary.md) explains the terms these pages use.

---

## Courses, Books and Lectures

### University courses and video lectures

Structured courses with lectures and assignments. Pick one per level rather than several at once.

| Resource | Chapters |
|---|---|
| 3Blue1Brown, [*Essence of Linear Algebra*](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) (visual intuition) | [1](../01_Math_and_ML_Foundations.md) |
| MIT 18.06 [*Linear Algebra*](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) (Gilbert Strang), MIT OpenCourseWare | [1](../01_Math_and_ML_Foundations.md) |
| Stanford CS229 [*Machine Learning*](https://cs229.stanford.edu/) | [1](../01_Math_and_ML_Foundations.md) |
| Andrej Karpathy, [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) (video course) | [1](../01_Math_and_ML_Foundations.md) |
| [Stanford CS231n notes on backpropagation](https://cs231n.github.io/optimization-2/) | [1](../01_Math_and_ML_Foundations.md) |
| Stanford CS224N, [*Natural Language Processing with Deep Learning*](https://web.stanford.edu/class/cs224n/) | [2](../02_Deep_Learning_and_NLP.md) |
| Andrej Karpathy, [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) (video) | [2](../02_Deep_Learning_and_NLP.md) |
| Hugging Face [*LLM Course*](https://huggingface.co/learn/llm-course) | [2](../02_Deep_Learning_and_NLP.md) |
| Stanford CS336, [*Language Modeling from Scratch*](https://stanford-cs336.github.io/spring2025/) | [3](../03_Large_Language_Models.md) |

### Books and long guides

Free books and book-length guides. Read the chapter that matches the course section you are on.

| Resource | Chapters |
|---|---|
| Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/) (free PDF) | [1](../01_Math_and_ML_Foundations.md) |
| Goodfellow, Bengio and Courville, [*Deep Learning*](https://www.deeplearningbook.org/) | [1](../01_Math_and_ML_Foundations.md) |
| Zhang et al., [*Dive into Deep Learning*](https://d2l.ai/) (interactive, with PyTorch code) | [1](../01_Math_and_ML_Foundations.md) |
| [Seeing Theory, a visual introduction to probability and statistics (Brown University)](https://seeing-theory.brown.edu/) | [1](../01_Math_and_ML_Foundations.md) |
| Sebastian Raschka, [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch), code repository | [3](../03_Large_Language_Models.md) |
| Hugging Face, [*The Ultra-Scale Playbook: Training LLMs on GPU Clusters*](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (2025) | [3](../03_Large_Language_Models.md) |
| Google DeepMind, [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/) (rooflines, sharding and inference) | [3](../03_Large_Language_Models.md) |
| Leskovec, Rajaraman and Ullman, [*Mining of Massive Datasets*](http://www.mmds.org/), Chapter 3 (MinHash and LSH) | [3](../03_Large_Language_Models.md) |
| Beyer, Jones, Petoff and Murphy (eds.), [*Site Reliability Engineering*](https://sre.google/sre-book/handling-overload/) (O'Reilly, 2016), chapters *Handling Overload* and *Addressing Cascading Failures* | [11](../11_Production_GenAI_Engineering.md) |
| Beyer et al. (eds.), [*The Site Reliability Workbook*](https://sre.google/workbook/alerting-on-slos/) (O'Reilly, 2018), chapter *Alerting on SLOs* | [11](../11_Production_GenAI_Engineering.md) |
| Nygard, *Release It! Design and Deploy Production-Ready Software* (2nd ed., Pragmatic Bookshelf, 2018) | [11](../11_Production_GenAI_Engineering.md) |

### Build it yourself

Small, readable implementations and annotated walkthroughs. Type them out rather than reading them.

| Resource | Chapters |
|---|---|
| Andrej Karpathy, [*micrograd*](https://github.com/karpathy/micrograd) | [1](../01_Math_and_ML_Foundations.md) |
| Andrej Karpathy, [*nanoGPT*](https://github.com/karpathy/nanoGPT) | [2](../02_Deep_Learning_and_NLP.md) |
| Andrej Karpathy, [*minbpe*](https://github.com/karpathy/minbpe) (minimal BPE implementations) | [2](../02_Deep_Learning_and_NLP.md) |
| Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) | [2](../02_Deep_Learning_and_NLP.md) |
| Harvard NLP, [*The Annotated Transformer*](https://nlp.seas.harvard.edu/annotated-transformer/) | [2](../02_Deep_Learning_and_NLP.md) |

---

## Model Provider Documentation

### Anthropic (Claude)

The Claude API reference and feature guides used in Chapters 4, 6, 7, 10 and 11, and the engineering
articles behind Chapter 9.

| Resource | Chapters |
|---|---|
| [Anthropic token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting) | [2](../02_Deep_Learning_and_NLP.md), [10](../10_Multimodal_Generative_AI.md) |
| Anthropic, [*Structured outputs*](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) (Claude API documentation) | [4](../04_Prompt_Engineering.md), [10](../10_Multimodal_Generative_AI.md) |
| Anthropic, [*Building Effective Agents*](https://www.anthropic.com/engineering/building-effective-agents) (2024) | [4](../04_Prompt_Engineering.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Anthropic, [*Introducing Contextual Retrieval*](https://www.anthropic.com/news/contextual-retrieval) (2024) | [5](../05_Embeddings_and_Vector_Databases.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Anthropic, [*Citations*](https://platform.claude.com/docs/en/build-with-claude/citations) (API documentation) | [6](../06_Retrieval_Augmented_Generation.md) |
| Anthropic, [*Search results*](https://platform.claude.com/docs/en/build-with-claude/search-results) (API documentation) | [6](../06_Retrieval_Augmented_Generation.md) |
| Anthropic, [*Pricing*](https://platform.claude.com/docs/en/about-claude/pricing) (Claude model and prompt-caching prices) | [6](../06_Retrieval_Augmented_Generation.md), [7](../07_Frameworks_and_Ecosystem.md), [11](../11_Production_GenAI_Engineering.md) |
| [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) | [7](../07_Frameworks_and_Ecosystem.md) |
| Anthropic, [*Messages API*](https://platform.claude.com/docs/en/api/messages) and feature guides (tool use, structured outputs, prompt caching, streaming) | [7](../07_Frameworks_and_Ecosystem.md) |
| Anthropic, [*Writing Effective Tools for Agents — with Agents*](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025b) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Anthropic, [*How We Built Our Multi-Agent Research System*](https://www.anthropic.com/engineering/multi-agent-research-system) (2025a) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Anthropic, [*Vision*](https://platform.claude.com/docs/en/build-with-claude/vision) (Claude API documentation) | [10](../10_Multimodal_Generative_AI.md) |
| Anthropic, [*PDF support*](https://platform.claude.com/docs/en/build-with-claude/pdf-support) (Claude API documentation) | [10](../10_Multimodal_Generative_AI.md) |
| Anthropic, [*Prompt caching*](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | [11](../11_Production_GenAI_Engineering.md) |
| Anthropic, [*Errors*](https://platform.claude.com/docs/en/api/errors) and [*Rate limits*](https://platform.claude.com/docs/en/api/rate-limits) | [11](../11_Production_GenAI_Engineering.md) |
| Anthropic, [*Batch processing*](https://platform.claude.com/docs/en/build-with-claude/batch-processing) | [11](../11_Production_GenAI_Engineering.md) |

### OpenAI

The OpenAI API reference and guides, the SDK, and the tokenizer library.

| Resource | Chapters |
|---|---|
| [OpenAI `tiktoken`](https://github.com/openai/tiktoken) | [2](../02_Deep_Learning_and_NLP.md) |
| OpenAI, [*Responses API reference*](https://platform.openai.com/docs/api-reference/responses) | [3](../03_Large_Language_Models.md) |
| OpenAI, [*Prompt engineering*](https://platform.openai.com/docs/guides/prompt-engineering) guide | [4](../04_Prompt_Engineering.md) |
| OpenAI, [*Structured Outputs*](https://platform.openai.com/docs/guides/structured-outputs) guide | [4](../04_Prompt_Engineering.md) |
| OpenAI, [*Model Spec*](https://model-spec.openai.com/) (instruction hierarchy and behaviour) | [4](../04_Prompt_Engineering.md) |
| OpenAI, [*text-embedding-3-small*](https://developers.openai.com/api/docs/models/text-embedding-3-small) model page (price at the time of writing) | [6](../06_Retrieval_Augmented_Generation.md) |
| [OpenAI Python SDK](https://github.com/openai/openai-python) | [7](../07_Frameworks_and_Ecosystem.md) |
| [OpenAI API reference, Chat Completions and Responses](https://platform.openai.com/docs/api-reference) | [7](../07_Frameworks_and_Ecosystem.md) |
| OpenAI, [*Prompt caching*](https://platform.openai.com/docs/guides/prompt-caching) | [11](../11_Production_GenAI_Engineering.md) |
| OpenAI, [*Batch API*](https://platform.openai.com/docs/guides/batch) | [11](../11_Production_GenAI_Engineering.md) |

### Hugging Face

Documentation for the libraries used in almost every lab: Transformers, Datasets, the Hub, Tokenizers,
safetensors, TRL, PEFT and bitsandbytes.

| Resource | Chapters |
|---|---|
| Hugging Face [*Tokenizers*](https://huggingface.co/docs/tokenizers) documentation | [2](../02_Deep_Learning_and_NLP.md) |
| Hugging Face Transformers, [*Generation strategies*](https://huggingface.co/docs/transformers/generation_strategies) | [3](../03_Large_Language_Models.md) |
| Hugging Face, [*safetensors*](https://huggingface.co/docs/safetensors) documentation | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md) |
| [Hugging Face TRL documentation](https://huggingface.co/docs/trl/index) | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Shakir, Aarsen and Lee, [*Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval*](https://huggingface.co/blog/embedding-quantization) (Hugging Face blog, 2024) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [Transformers documentation](https://huggingface.co/docs/transformers/index) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Datasets documentation](https://huggingface.co/docs/datasets/index) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Hugging Face Hub, revisions and downloading files](https://huggingface.co/docs/huggingface_hub/guides/download) | [7](../07_Frameworks_and_Ecosystem.md) |
| [PEFT documentation](https://huggingface.co/docs/peft/index) | [8](../08_Fine_Tuning_and_Customization.md) |
| PEFT, [*Model merging*](https://huggingface.co/docs/peft/developer_guides/model_merging) | [8](../08_Fine_Tuning_and_Customization.md) |
| [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/index) | [8](../08_Fine_Tuning_and_Customization.md) |

### Open-weight models and licences

What "open" means for a model, and the licence terms that come with popular open weights.

| Resource | Chapters |
|---|---|
| Meta, [*Llama 3 model card*](https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md) (training compute) | [3](../03_Large_Language_Models.md) |
| Open Source Initiative, [*The Open Source AI Definition 1.0*](https://opensource.org/ai/open-source-ai-definition) (2024) | [3](../03_Large_Language_Models.md) |
| Meta, [*Llama 3 Community License*](https://github.com/meta-llama/llama3/blob/main/LICENSE) | [3](../03_Large_Language_Models.md) |
| Google, [*Gemma Terms of Use*](https://ai.google.dev/gemma/terms) | [3](../03_Large_Language_Models.md) |

---

## Frameworks and Libraries

### Application frameworks

Orchestration frameworks and provider abstraction layers (Chapter 7). Learn one well; read the others'
overviews to know what they offer.

| Resource | Chapters |
|---|---|
| [LiteLLM documentation](https://docs.litellm.ai/) | [7](../07_Frameworks_and_Ecosystem.md) |
| [LiteLLM repository](https://github.com/BerriAI/litellm) | [7](../07_Frameworks_and_Ecosystem.md) |
| [LangChain documentation (Python)](https://docs.langchain.com/oss/python/langchain/overview) | [7](../07_Frameworks_and_Ecosystem.md) |
| [LangGraph documentation (Python)](https://docs.langchain.com/oss/python/langgraph/overview) | [7](../07_Frameworks_and_Ecosystem.md) |
| [LangChain repository](https://github.com/langchain-ai/langchain) | [7](../07_Frameworks_and_Ecosystem.md) |
| [LangGraph repository](https://github.com/langchain-ai/langgraph) | [7](../07_Frameworks_and_Ecosystem.md) |
| [LlamaIndex documentation](https://developers.llamaindex.ai/python/framework/) | [7](../07_Frameworks_and_Ecosystem.md) |
| [LlamaIndex repository](https://github.com/run-llama/llama_index) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Haystack documentation](https://docs.haystack.deepset.ai/docs/intro) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Haystack repository](https://github.com/deepset-ai/haystack) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Pydantic AI documentation](https://ai.pydantic.dev/) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Pydantic AI repository](https://github.com/pydantic/pydantic-ai) | [7](../07_Frameworks_and_Ecosystem.md) |
| LangChain, [*LangGraph: Persistence*](https://docs.langchain.com/oss/python/langgraph/persistence) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| LangChain, [*LangGraph: Interrupts*](https://docs.langchain.com/oss/python/langgraph/interrupts) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| LangChain, [*Human-in-the-Loop Middleware*](https://docs.langchain.com/oss/python/langchain/human-in-the-loop) | [9](../09_AI_Agents_and_Agentic_Systems.md) |

### Structured output and constrained decoding

Libraries that make a model's output match a schema or a grammar (Chapter 4).

| Resource | Chapters |
|---|---|
| [Outlines](https://github.com/dottxt-ai/outlines) | [4](../04_Prompt_Engineering.md) |
| llama.cpp, [*GBNF grammars*](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) | [4](../04_Prompt_Engineering.md) |
| [Instructor](https://python.useinstructor.com/) | [4](../04_Prompt_Engineering.md) |
| [Outlines documentation (constrained generation)](https://dottxt-ai.github.io/outlines/) | [6](../06_Retrieval_Augmented_Generation.md), [7](../07_Frameworks_and_Ecosystem.md) |

### PyTorch and fine-tuning libraries

PyTorch itself and the training libraries used in Chapter 8.

| Resource | Chapters |
|---|---|
| [PyTorch autograd tutorial](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) | [1](../01_Math_and_ML_Foundations.md) |
| [PyTorch `scaled_dot_product_attention`](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | [2](../02_Deep_Learning_and_NLP.md) |
| PyTorch, [*FSDP2: `fully_shard`*](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) | [8](../08_Fine_Tuning_and_Customization.md) |
| [Unsloth](https://github.com/unslothai/unsloth) | [8](../08_Fine_Tuning_and_Customization.md) |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | [8](../08_Fine_Tuning_and_Customization.md) |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | [8](../08_Fine_Tuning_and_Customization.md) |
| [torchtune](https://github.com/pytorch/torchtune) | [8](../08_Fine_Tuning_and_Customization.md) |

### Embeddings

The library used to train and run the embedding and reranking models of Chapter 5.

| Resource | Chapters |
|---|---|
| [Sentence Transformers documentation (training, losses, sparse encoders, cross-encoders)](https://sbert.net/) | [5](../05_Embeddings_and_Vector_Databases.md), [7](../07_Frameworks_and_Ecosystem.md) |

---

## Serving and Inference Engines

Engines that run open-weight models, most with an OpenAI-compatible API (Chapters 3, 7, 8 and 12).

| Resource | Chapters |
|---|---|
| [vLLM documentation](https://docs.vllm.ai/) | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md) |
| [SGLang](https://github.com/sgl-project/sglang) | [3](../03_Large_Language_Models.md) |
| [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | [3](../03_Large_Language_Models.md) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| [Ollama](https://github.com/ollama/ollama) | [3](../03_Large_Language_Models.md) |
| [vLLM, OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Ollama, OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility) | [7](../07_Frameworks_and_Ecosystem.md) |
| [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) | [7](../07_Frameworks_and_Ecosystem.md) |
| vLLM, [*LoRA Adapters*](https://docs.vllm.ai/en/latest/features/lora.html) | [8](../08_Fine_Tuning_and_Customization.md) |
| vLLM documentation, [*Using Kubernetes*](https://docs.vllm.ai/en/latest/deployment/k8s.html) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| vLLM documentation, [*Metrics*](https://docs.vllm.ai/en/latest/design/metrics.html) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

---

## Vector Databases and Search

Documentation for the vector stores compared in Chapter 5 and operated in Chapter 6.

| Resource | Chapters |
|---|---|
| [pgvector](https://github.com/pgvector/pgvector) | [5](../05_Embeddings_and_Vector_Databases.md), [11](../11_Production_GenAI_Engineering.md) |
| [FAISS wiki](https://github.com/facebookresearch/faiss/wiki) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [Qdrant](https://qdrant.tech/documentation/) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [Pinecone](https://docs.pinecone.io/) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [Weaviate](https://docs.weaviate.io/weaviate) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [Chroma](https://docs.trychroma.com/) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [Qdrant documentation, collection aliases](https://qdrant.tech/documentation/concepts/collections/) | [6](../06_Retrieval_Augmented_Generation.md) |

---

## Agents and Protocols

Tool and agent protocols, and durable execution for long-running agents (Chapter 9).

| Resource | Chapters |
|---|---|
| [Model Context Protocol](https://modelcontextprotocol.io/) | [4](../04_Prompt_Engineering.md) |
| Model Context Protocol, [*Specification*](https://modelcontextprotocol.io/specification) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Model Context Protocol, [*Python SDK*](https://github.com/modelcontextprotocol/python-sdk) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Temporal, [*Documentation*](https://docs.temporal.io/) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| [Agent2Agent (A2A) Protocol](https://a2a-protocol.org/) | [9](../09_AI_Agents_and_Agentic_Systems.md) |

---

## Multimodal Tools

Libraries and references for the documents, audio and video of Chapter 10.

| Resource | Chapters |
|---|---|
| [RapidOCR](https://github.com/RapidAI/RapidOCR) | [10](../10_Multimodal_Generative_AI.md) |
| [PyMuPDF documentation](https://pymupdf.readthedocs.io/) | [10](../10_Multimodal_Generative_AI.md) |
| [OpenAI, Whisper's English text normalizer](https://github.com/openai/whisper/blob/main/whisper/normalizers/english.py) | [10](../10_Multimodal_Generative_AI.md) |
| Google Research, [*AudioSet*](https://research.google.com/audioset/) | [10](../10_Multimodal_Generative_AI.md) |
| [Silero VAD](https://github.com/snakers4/silero-vad) | [10](../10_Multimodal_Generative_AI.md) |
| [WebRTC](https://webrtc.org/) | [10](../10_Multimodal_Generative_AI.md) |
| [PySceneDetect documentation](https://www.scenedetect.com/) | [10](../10_Multimodal_Generative_AI.md) |

---

## Evaluation, Benchmarks and Leaderboards

### Evaluation frameworks

Tools for running evaluations of models and of your own applications (Chapters 3, 4, 6 and 12).

| Resource | Chapters |
|---|---|
| EleutherAI, [*lm-evaluation-harness*](https://github.com/EleutherAI/lm-evaluation-harness) | [3](../03_Large_Language_Models.md) |
| Hugging Face, [*lighteval*](https://github.com/huggingface/lighteval) | [3](../03_Large_Language_Models.md) |
| UK AI Security Institute, [*Inspect*](https://inspect.aisi.org.uk/) | [3](../03_Large_Language_Models.md), [4](../04_Prompt_Engineering.md) |
| [promptfoo](https://www.promptfoo.dev/) | [4](../04_Prompt_Engineering.md) |
| [DeepEval](https://github.com/confident-ai/deepeval) | [4](../04_Prompt_Engineering.md) |
| [RAGAS documentation](https://docs.ragas.io/en/stable/) | [6](../06_Retrieval_Augmented_Generation.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| [DeepEval documentation](https://deepeval.com/docs/getting-started) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Benchmarks and leaderboards

Public scoreboards. Read how each one is built before trusting its ranking (Chapter 3).

| Resource | Chapters |
|---|---|
| OpenAI, [*Introducing SWE-bench Verified*](https://openai.com/index/introducing-swe-bench-verified/) (2024) | [3](../03_Large_Language_Models.md) |
| [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) | [3](../03_Large_Language_Models.md) |
| [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [ANN-Benchmarks results](https://ann-benchmarks.com/) | [5](../05_Embeddings_and_Vector_Databases.md) |

---

## Observability

Tracing and monitoring for LLM applications (Chapters 7 and 11).

| Resource | Chapters |
|---|---|
| [OpenTelemetry semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/) | [7](../07_Frameworks_and_Ecosystem.md), [11](../11_Production_GenAI_Engineering.md) |
| [LangSmith documentation](https://docs.langchain.com/langsmith/home) | [7](../07_Frameworks_and_Ecosystem.md), [11](../11_Production_GenAI_Engineering.md) |
| [Pydantic Logfire documentation](https://logfire.pydantic.dev/docs/) | [7](../07_Frameworks_and_Ecosystem.md) |
| [Langfuse documentation](https://langfuse.com/docs) | [11](../11_Production_GenAI_Engineering.md) |
| [Arize Phoenix documentation](https://arize.com/docs/phoenix) | [11](../11_Production_GenAI_Engineering.md) |

---

## Security and Privacy

Threat lists, red-teaming tools, injection classifiers, PII detection and identity (Chapters 4, 9 and 11).
Simon Willison's essays are the clearest introduction to prompt injection.

| Resource | Chapters |
|---|---|
| OWASP GenAI Security Project, [*Top 10 for LLM Applications*](https://genai.owasp.org/llm-top-10/) | [4](../04_Prompt_Engineering.md), [11](../11_Production_GenAI_Engineering.md) |
| Willison, [*Prompt injection attacks against GPT-3*](https://simonwillison.net/2022/Sep/12/prompt-injection/) (2022) | [4](../04_Prompt_Engineering.md) |
| Willison, [*The Dual LLM pattern for building AI assistants that can resist prompt injection*](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/) (2023) | [4](../04_Prompt_Engineering.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Willison, [*The lethal trifecta for AI agents*](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) (2025) | [4](../04_Prompt_Engineering.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Meta, [*Llama Prompt Guard 2*](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) model card | [4](../04_Prompt_Engineering.md) |
| NVIDIA, [garak](https://github.com/NVIDIA/garak) (LLM vulnerability scanner) | [4](../04_Prompt_Engineering.md) |
| Microsoft, [PyRIT](https://github.com/Azure/PyRIT) (risk identification toolkit) | [4](../04_Prompt_Engineering.md) |
| OWASP, [*LLM06:2025 Excessive Agency*](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/) | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Microsoft identity platform documentation, [*Access tokens*](https://learn.microsoft.com/en-us/entra/identity-platform/access-tokens) | [11](../11_Production_GenAI_Engineering.md) |
| Microsoft identity platform documentation, [*Add app roles to your application and receive them in the token*](https://learn.microsoft.com/en-us/entra/identity-platform/howto-add-app-roles-in-apps) | [11](../11_Production_GenAI_Engineering.md) |
| [Microsoft Presidio](https://microsoft.github.io/presidio/) | [11](../11_Production_GenAI_Engineering.md) |
| MDN Web Docs, [*Content Security Policy (CSP)*](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CSP) | [11](../11_Production_GenAI_Engineering.md) |

---

## Backend Engineering and Reliability

The service-building references of Chapter 11: async web frameworks, queues, databases and patterns for
failure.

| Resource | Chapters |
|---|---|
| FastAPI documentation, [*Concurrency and async / await*](https://fastapi.tiangolo.com/async/) | [11](../11_Production_GenAI_Engineering.md) |
| FastAPI documentation, [*Lifespan Events*](https://fastapi.tiangolo.com/advanced/events/) | [11](../11_Production_GenAI_Engineering.md) |
| Starlette documentation, [*Middleware*](https://starlette.dev/middleware/) (pure ASGI middleware) | [11](../11_Production_GenAI_Engineering.md) |
| Redis documentation, [*Redis Streams*](https://redis.io/docs/latest/develop/data-types/streams/) | [11](../11_Production_GenAI_Engineering.md) |
| Celery documentation, [*Configuration and defaults*](https://docs.celeryq.dev/en/stable/userguide/configuration.html) | [11](../11_Production_GenAI_Engineering.md) |
| PostgreSQL documentation, [*Row Security Policies*](https://www.postgresql.org/docs/current/ddl-rowsecurity.html) | [11](../11_Production_GenAI_Engineering.md) |
| Brooker, [*Exponential Backoff And Jitter*](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) (AWS Architecture Blog, 2015) | [11](../11_Production_GenAI_Engineering.md) |
| Fowler, [*CircuitBreaker*](https://martinfowler.com/bliki/CircuitBreaker.html) (2014) | [11](../11_Production_GenAI_Engineering.md) |

---

## Deployment: Containers, Kubernetes and Cloud

### Containers and Kubernetes

Packaging and running model services (Chapter 12).

| Resource | Chapters |
|---|---|
| [Kubernetes Gateway API Inference Extension](https://gateway-api-inference-extension.sigs.k8s.io/) | [11](../11_Production_GenAI_Engineering.md) |
| [KEDA, Kubernetes event-driven autoscaling](https://keda.sh/) | [11](../11_Production_GenAI_Engineering.md) |
| uv documentation, [*Using uv in Docker*](https://docs.astral.sh/uv/guides/integration/docker/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| uv documentation, [*Using uv with PyTorch*](https://docs.astral.sh/uv/guides/integration/pytorch/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| FastAPI documentation, [*FastAPI in Containers - Docker*](https://fastapi.tiangolo.com/deployment/docker/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Kubernetes documentation, [*Pod Lifecycle*](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/) (termination) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Kubernetes documentation, [*Liveness, Readiness, and Startup Probes*](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Kubernetes documentation, [*Horizontal Pod Autoscaling*](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| KEP-3960, [*Pod lifecycle sleep action*](https://www.kubernetes.dev/resources/keps/3960/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Kubernetes blog, [*Kubernetes v1.34: DRA has graduated to GA*](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/) (2025) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| NVIDIA, [*GPU Feature Discovery*](https://github.com/NVIDIA/k8s-device-plugin/blob/main/docs/gpu-feature-discovery/README.md) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| [Kubernetes JSON schemas (as used by kubeconform)](https://github.com/yannh/kubernetes-json-schema) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| NVIDIA product pages: [H100](https://www.nvidia.com/en-us/data-center/h100/), [H200](https://www.nvidia.com/en-us/data-center/h200/), [L4](https://www.nvidia.com/en-us/data-center/l4/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Cloud platforms

Managed model APIs and serving on the main clouds (Chapter 12).

| Resource | Chapters |
|---|---|
| Claude documentation, [*Claude in Amazon Bedrock*](https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Claude documentation, [*Claude on Amazon Bedrock (InvokeModel and Converse)*](https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Claude documentation, [*Claude in Microsoft Foundry*](https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| AWS documentation, [*AWS App Runner availability change*](https://docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| AWS documentation, [*OpenAI-compatible API on SageMaker AI real-time endpoints*](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Microsoft Learn, [*Azure OpenAI API version lifecycle*](https://learn.microsoft.com/azure/foundry/openai/api-version-lifecycle) (the v1 API) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Microsoft Learn, [*Using serverless GPUs in Azure Container Apps*](https://learn.microsoft.com/en-us/azure/container-apps/gpu-serverless-overview) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

---

## CI/CD, Repositories and Documentation

### Versioning and continuous integration

Prompt versioning, and workflow security, required checks and deployment environments in GitHub Actions
(Chapter 12).

| Resource | Chapters |
|---|---|
| MLflow documentation, [*Prompt Registry*](https://mlflow.org/docs/latest/genai/prompt-registry/) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| GitHub Docs, [*Security hardening for GitHub Actions*](https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| GitHub Docs, [*Workflow dependency lockfiles*](https://docs.github.com/en/actions/concepts/security/workflow-dependency-lockfiles) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| GitHub Docs, [*Events that trigger workflows*](https://docs.github.com/en/actions/writing-workflows/choosing-when-your-workflow-runs/events-that-trigger-workflows) (forks, `pull_request_target`, `merge_group`) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| GitHub Docs, [*Using conditions to control job execution*](https://docs.github.com/en/actions/writing-workflows/choosing-when-your-workflow-runs/using-conditions-to-control-job-execution) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| GitHub Docs, [*Troubleshooting required status checks*](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| GitHub Docs, [*Managing environments for deployment*](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| [actionlint](https://github.com/rhysd/actionlint) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| [check-jsonschema](https://github.com/python-jsonschema/check-jsonschema) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Repository hygiene and project documentation

Keeping secrets and large files out of a repository, and presenting a portfolio (Chapter 13).

| Resource | Chapters |
|---|---|
| Nygard, [*Documenting Architecture Decisions*](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) (2011) | [13](../13_Capstone_and_Career_Launch.md) |
| GitHub Docs, [*Managing your profile README*](https://docs.github.com/en/account-and-profile/setting-up-and-managing-your-github-profile/customizing-your-profile/managing-your-profile-readme) | [13](../13_Capstone_and_Career_Launch.md) |
| GitHub Docs, [*Pinning items to your profile*](https://docs.github.com/en/account-and-profile/setting-up-and-managing-your-github-profile/customizing-your-profile/pinning-items-to-your-profile) | [13](../13_Capstone_and_Career_Launch.md) |
| GitHub Docs, [*About large files on GitHub*](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) | [13](../13_Capstone_and_Career_Launch.md) |
| GitHub Docs, [*About push protection*](https://docs.github.com/en/code-security/secret-scanning/introduction/about-push-protection) | [13](../13_Capstone_and_Career_Launch.md) |
| GitHub Docs, [*Removing sensitive data from a repository*](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) | [13](../13_Capstone_and_Career_Launch.md) |
| [pre-commit, a framework for multi-language Git hooks](https://pre-commit.com/) | [13](../13_Capstone_and_Career_Launch.md) |
| [Gitleaks, a secret scanner for Git repositories](https://github.com/gitleaks/gitleaks) | [13](../13_Capstone_and_Career_Launch.md) |
| Hugging Face, [*Spaces overview*](https://huggingface.co/docs/hub/spaces-overview) (hardware and lifecycle of hosted demos) | [13](../13_Capstone_and_Career_Launch.md) |

---

## Standards and Specifications

The specifications behind HTTP APIs, streaming, tracing and content provenance. Read the sections a
chapter cites, not the whole document.

| Resource | Chapters |
|---|---|
| Unicode Standard Annex #15, [*Unicode Normalization Forms*](https://unicode.org/reports/tr15/) | [2](../02_Deep_Learning_and_NLP.md) |
| W3C, [*Speech Synthesis Markup Language (SSML) Version 1.1*](https://www.w3.org/TR/speech-synthesis11/) | [10](../10_Multimodal_Generative_AI.md) |
| C2PA, [*Content Credentials*](https://c2pa.org/) (Coalition for Content Provenance and Authenticity) | [10](../10_Multimodal_Generative_AI.md) |
| WHATWG HTML Living Standard, [*Server-sent events*](https://html.spec.whatwg.org/multipage/server-sent-events.html) | [11](../11_Production_GenAI_Engineering.md) |
| Fette and Melnikov, RFC 6455, [*The WebSocket Protocol*](https://www.rfc-editor.org/rfc/rfc6455) (2011) | [11](../11_Production_GenAI_Engineering.md) |
| Fielding, Nottingham and Reschke (eds.), RFC 9110, [*HTTP Semantics*](https://www.rfc-editor.org/rfc/rfc9110) (2022), for status codes and `Retry-After` | [11](../11_Production_GenAI_Engineering.md) |
| Nottingham, Wilde and Dalal, RFC 9457, [*Problem Details for HTTP APIs*](https://www.rfc-editor.org/rfc/rfc9457) (2023) | [11](../11_Production_GenAI_Engineering.md) |
| Jena and Dalal, [*The Idempotency-Key HTTP Header Field*](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) (IETF HTTPAPI working group draft) | [11](../11_Production_GenAI_Engineering.md) |
| Dalal and Wilde, RFC 9745, [*The Deprecation HTTP Response Header Field*](https://www.rfc-editor.org/rfc/rfc9745) (2025) | [11](../11_Production_GenAI_Engineering.md) |
| Wilde, RFC 8594, [*The Sunset HTTP Header Field*](https://www.rfc-editor.org/rfc/rfc8594) (2019) | [11](../11_Production_GenAI_Engineering.md) |
| Polli, Martinez Ruiz and Miller, [*RateLimit header fields for HTTP*](https://datatracker.ietf.org/doc/draft-ietf-httpapi-ratelimit-headers/) (IETF HTTPAPI working group draft) | [11](../11_Production_GenAI_Engineering.md) |
| Sheffer, Hardt and Jones, RFC 8725, [*JSON Web Token Best Current Practices*](https://www.rfc-editor.org/rfc/rfc8725) (2020) | [11](../11_Production_GenAI_Engineering.md) |
| W3C, [*Trace Context*](https://www.w3.org/TR/trace-context/) | [11](../11_Production_GenAI_Engineering.md) |

---

## Essays and Engineering Blogs

Longer arguments worth reading in full.

| Resource | Chapters |
|---|---|
| Rich Sutton, [*The Bitter Lesson*](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) (2019) | [2](../02_Deep_Learning_and_NLP.md) |
| Lilian Weng, [*Extrinsic Hallucinations in LLMs*](https://lilianweng.github.io/posts/2024-07-07-hallucination/) (2024) | [3](../03_Large_Language_Models.md) |
| He and Thinking Machines Lab, [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025) | [3](../03_Large_Language_Models.md) |

---

## Models and Datasets Used in the Labs

### Models

Model cards for the checkpoints the labs download. A model card gives the licence, training data and
intended use.

| Resource | Chapters |
|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | [5](../05_Embeddings_and_Vector_Databases.md), [10](../10_Multimodal_Generative_AI.md) |
| [static-retrieval-mrl-en-v1](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [granite-embedding-30m-sparse](https://huggingface.co/ibm-granite/granite-embedding-30m-sparse) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [ms-marco-MiniLM-L6-v2 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | [5](../05_Embeddings_and_Vector_Databases.md) |
| [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | [10](../10_Multimodal_Generative_AI.md) |
| [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | [10](../10_Multimodal_Generative_AI.md) |
| Whisper [tiny](https://huggingface.co/openai/whisper-tiny) and [base](https://huggingface.co/openai/whisper-base) | [10](../10_Multimodal_Generative_AI.md) |
| [MMS-TTS English](https://huggingface.co/facebook/mms-tts-eng) | [10](../10_Multimodal_Generative_AI.md) |
| [AST fine-tuned on AudioSet](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | [10](../10_Multimodal_Generative_AI.md) |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | [10](../10_Multimodal_Generative_AI.md) |
| Vectara, [*Hallucination Evaluation Model (HHEM)*](https://huggingface.co/vectara/hallucination_evaluation_model) | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Datasets

Datasets and sample databases used in the labs and the capstone, with their licence pages.

| Resource | Chapters |
|---|---|
| Krizhevsky, [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/cifar.html) (CIFAR-10, 2009) | [10](../10_Multimodal_Generative_AI.md) |
| Panayotov et al., [*Librispeech: An ASR Corpus Based on Public Domain Audio Books*](https://www.openslr.org/12) (2015) | [10](../10_Multimodal_Generative_AI.md) |
| [The 73-clip LibriSpeech sample used in §10.5–§10.7](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) | [10](../10_Multimodal_Generative_AI.md) |
| scikit-learn, [*load_digits*](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) (8 × 8 handwritten digits) | [10](../10_Multimodal_Generative_AI.md) |
| Spider text-to-SQL [dataset and licence](https://yale-lily.github.io/spider) | [13](../13_Capstone_and_Career_Launch.md) |
| [BIRD, a larger text-to-SQL benchmark (12,751 question-SQL pairs over 95 databases; CC BY-SA 4.0)](https://bird-bench.github.io/) | [13](../13_Capstone_and_Career_Launch.md) |
| [The Chinook sample database (MIT licence)](https://github.com/lerocha/chinook-database) | [13](../13_Capstone_and_Career_Launch.md) |
| [GOV.UK terms and conditions, for the Open Government Licence v3.0 that covers most of its content](https://www.gov.uk/help/terms-conditions) | [13](../13_Capstone_and_Career_Launch.md) |

---

## Staying Current

Release notes, changelogs and paper feeds. Check these weekly; §13.6 describes a routine that turns what
you read into decisions.

| Resource | Chapters |
|---|---|
| [Claude Platform release notes](https://platform.claude.com/docs/en/release-notes/overview) | [13](../13_Capstone_and_Career_Launch.md) |
| [Claude model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | [13](../13_Capstone_and_Career_Launch.md) |
| [OpenAI API changelog](https://developers.openai.com/api/docs/changelog) | [13](../13_Capstone_and_Career_Launch.md) |
| [vLLM releases](https://github.com/vllm-project/vllm/releases) | [13](../13_Capstone_and_Career_Launch.md) |
| [Hugging Face Transformers releases](https://github.com/huggingface/transformers/releases) | [13](../13_Capstone_and_Career_Launch.md) |
| [arXiv, recent submissions in Computation and Language](https://arxiv.org/list/cs.CL/recent) | [13](../13_Capstone_and_Career_Launch.md) |
| [Hugging Face Daily Papers](https://huggingface.co/papers) | [13](../13_Capstone_and_Career_Launch.md) |
| [Arena, how the rankings are produced](https://arena.ai/how-it-works) | [13](../13_Capstone_and_Career_Launch.md) |
| [Anthropic Engineering blog](https://www.anthropic.com/engineering) | [13](../13_Capstone_and_Career_Launch.md) |

---

> **Key takeaways**
> - Official documentation is the reference; tutorials and videos are a way in.
> - Read each resource with the chapter that cites it, to answer a question you have.
> - One course per level is enough: finish it rather than starting three.
> - Bookmark your own stack's documentation and release notes, and check the release notes weekly.
> - When a link breaks, search the publisher's site for the title.
