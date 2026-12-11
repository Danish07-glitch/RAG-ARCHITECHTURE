# Research Papers

> **Appendix** · 361 papers cited in the course, grouped by chapter and topic · Each paper appears once,
> under the first chapter that cites it, and the Chapters column lists every chapter that does (55 papers
> are cited by more than one) · Companion to [Resources](README.md)
>
> Links go to the arXiv abstract page where a preprint exists, otherwise to the publisher (DOI, ACL
> Anthology or the conference proceedings). The year is the one given in the chapter's reference list,
> usually that of the first preprint.

> **In plain words.** Papers are where the methods in this course were first described and tested. You do
> not need to read them all, or any of them in full. Read the short list below first, and read the others
> when a chapter relies on one and you want to know exactly what was shown, on what data and with what
> limits.

---

## How to Read a Paper

Read in passes, as S. Keshav's three-pass method suggests, and stop after any pass that has told you
enough.

- **First pass (ten minutes).** Title, abstract, introduction, section headings, figures and conclusion.
  Decide what the paper claims and whether it matters to you.
- **Second pass (about an hour).** The method and the experiments. Note the baseline, the datasets, the
  metric, the size of the improvement and what it cost. Skip proofs.
- **Third pass (only for papers you will build on).** Re-derive the central equation, or run the released
  code on a small case, as the course's labs do.

For every paper, answer six questions: what problem, what idea, what evidence, compared with what, at what
cost, and what are the limits. Treat a preprint as unreviewed until a later version or an independent
replication supports it, and remember that benchmark scores age quickly (§3.12 and §12.3 discuss
contamination and saturation).

### Twenty-Five to Read First

In course order. Together they cover the ideas the rest of the literature builds on.

| Paper | Year | Why it matters | Chapters |
|---|---|---|---|
| Mikolov et al., [*Efficient Estimation of Word Representations in Vector Space*](https://arxiv.org/abs/1301.3781) | 2013 | Word vectors whose directions carry meaning: the start of embeddings | [2](../02_Deep_Learning_and_NLP.md) |
| Bahdanau, Cho and Bengio, [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473) | 2014 | Introduced attention: the decoder looks back at every input word instead of one fixed vector | [2](../02_Deep_Learning_and_NLP.md) |
| Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) | 2017 | The transformer: attention without recurrence, the architecture of every model in this course | [2](../02_Deep_Learning_and_NLP.md) |
| Devlin et al., [*BERT*](https://arxiv.org/abs/1810.04805) | 2018 | Encoder pretraining by masked-word prediction; the ancestor of most embedding and reranking models | [2](../02_Deep_Learning_and_NLP.md) |
| Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (GPT-3) | 2020 | A large enough model learns a task from examples in the prompt: in-context learning | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md), [4](../04_Prompt_Engineering.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) | 2020 | Loss falls as a power law in parameters, data and compute | [3](../03_Large_Language_Models.md) |
| Hoffmann et al., [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (Chinchilla) | 2022 | For a fixed compute budget, train a smaller model on more tokens than earlier practice did | [3](../03_Large_Language_Models.md) |
| Ouyang et al., [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155) (InstructGPT) | 2022 | The supervised fine-tuning plus RLHF recipe that turned base models into assistants | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Rafailov et al., [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290) | 2023 | Preference tuning without a reward model or a reinforcement-learning loop | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Dao et al., [*FlashAttention*](https://arxiv.org/abs/2205.14135) | 2022 | Exact attention computed in tiles held in fast on-chip memory, cutting memory traffic | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (vLLM) | 2023 | The KV cache stored in pages, like virtual memory; the core idea of vLLM | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Wei et al., [*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*](https://arxiv.org/abs/2201.11903) | 2022 | Asking for intermediate steps improves multi-step reasoning in large models | [4](../04_Prompt_Engineering.md) |
| Greshake et al., [*Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*](https://arxiv.org/abs/2302.12173) | 2023 | Indirect prompt injection: instructions hidden in retrieved content can take over an application | [4](../04_Prompt_Engineering.md), [6](../06_Retrieval_Augmented_Generation.md), [9](../09_AI_Agents_and_Agentic_Systems.md), [11](../11_Production_GenAI_Engineering.md) |
| Malkov and Yashunin, [*Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*](https://arxiv.org/abs/1603.09320) (HNSW) | 2018 | The graph index behind most vector databases | [5](../05_Embeddings_and_Vector_Databases.md) |
| Karpukhin et al., [*Dense Passage Retrieval for Open-Domain Question Answering*](https://arxiv.org/abs/2004.04906) | 2020 | Dense retrieval with two encoders trained on question-passage pairs, compared against BM25 | [5](../05_Embeddings_and_Vector_Databases.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) | 2020 | Named the pattern: a retriever and a generator, with documents as memory the model can read | [6](../06_Retrieval_Augmented_Generation.md) |
| Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://arxiv.org/abs/2307.03172) | 2023 | Models use information at the start and end of a long context better than in the middle | [3](../03_Large_Language_Models.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) | 2021 | Fine-tune by training small low-rank matrices beside frozen weights | [8](../08_Fine_Tuning_and_Customization.md) |
| Dettmers et al., [*QLoRA: Efficient Finetuning of Quantized LLMs*](https://arxiv.org/abs/2305.14314) (NF4) | 2023 | LoRA on a 4-bit (NF4) base model, so a 65-billion-parameter model fine-tunes on one 48 GB GPU | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Shao et al., [*DeepSeekMath*](https://arxiv.org/abs/2402.03300) (introduces GRPO) | 2024 | Reinforcement learning that compares a group of sampled answers with each other instead of training a value model | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Yao et al., [*ReAct: Synergizing Reasoning and Acting in Language Models*](https://arxiv.org/abs/2210.03629) | 2022 | Interleaving reasoning with tool actions: the pattern behind the agent loop | [6](../06_Retrieval_Augmented_Generation.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Zheng et al., [*Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*](https://arxiv.org/abs/2306.05685) | 2023 | How well strong models agree with people as judges, and their position, verbosity and self-preference biases | [4](../04_Prompt_Engineering.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) (CLIP) | 2021 | Images and text in one embedding space, learned from 400 million image-text pairs | [10](../10_Multimodal_Generative_AI.md) |
| Radford et al., [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://arxiv.org/abs/2212.04356) (Whisper) | 2022 | Speech recognition trained on 680,000 hours of weakly labelled audio | [10](../10_Multimodal_Generative_AI.md) |
| Rombach et al., [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752) | 2021 | Diffusion in a compressed latent space: the basis of Stable Diffusion | [10](../10_Multimodal_Generative_AI.md) |

### Contents

| Chapter | Papers listed |
|---|---|
| [Chapter 1 — Mathematical and Machine Learning Foundations](#chapter-1--mathematical-and-machine-learning-foundations) | 8 |
| [Chapter 2 — Deep Learning and NLP](#chapter-2--deep-learning-and-nlp) | 46 |
| [Chapter 3 — Large Language Models](#chapter-3--large-language-models) | 90 |
| [Chapter 4 — Prompt Engineering](#chapter-4--prompt-engineering) | 35 |
| [Chapter 5 — Embeddings and Vector Databases](#chapter-5--embeddings-and-vector-databases) | 35 |
| [Chapter 6 — Retrieval-Augmented Generation](#chapter-6--retrieval-augmented-generation) | 40 |
| [Chapter 8 — Fine-Tuning and Model Customization](#chapter-8--fine-tuning-and-model-customization) | 28 |
| [Chapter 9 — AI Agents and Agentic Systems](#chapter-9--ai-agents-and-agentic-systems) | 20 |
| [Chapter 10 — Multimodal Generative AI](#chapter-10--multimodal-generative-ai) | 35 |
| [Chapter 11 — Production-Grade GenAI Engineering](#chapter-11--production-grade-genai-engineering) | 5 |
| [Chapter 12 — LLMOps, Evaluation & Deployment](#chapter-12--llmops-evaluation--deployment) | 16 |
| [Chapter 13 — Capstone & Career Launch](#chapter-13--capstone--career-launch) | 3 |

---

## Chapter 1 — Mathematical and Machine Learning Foundations

| Paper | Year | Chapters |
|---|---|---|
| Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) | 2014 | [1](../01_Math_and_ML_Foundations.md) |
| Loshchilov and Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (AdamW) | 2017 | [1](../01_Math_and_ML_Foundations.md) |
| He et al., [*Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852) (He initialization) | 2015 | [1](../01_Math_and_ML_Foundations.md) |
| Hendrycks and Gimpel, [*Gaussian Error Linear Units (GELUs)*](https://arxiv.org/abs/1606.08415) | 2016 | [1](../01_Math_and_ML_Foundations.md) |
| Ba, Kiros and Hinton, [*Layer Normalization*](https://arxiv.org/abs/1607.06450) | 2016 | [1](../01_Math_and_ML_Foundations.md) |
| Micikevicius et al., [*Mixed Precision Training*](https://arxiv.org/abs/1710.03740) | 2017 | [1](../01_Math_and_ML_Foundations.md) |
| van den Oord, Li and Vinyals, [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748) (InfoNCE) | 2018 | [1](../01_Math_and_ML_Foundations.md), [5](../05_Embeddings_and_Vector_Databases.md), [10](../10_Multimodal_Generative_AI.md) |
| Miller, [*Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*](https://arxiv.org/abs/2411.00640) | 2024 | [1](../01_Math_and_ML_Foundations.md) |

---

## Chapter 2 — Deep Learning and NLP

### Tokenization

| Paper | Year | Chapters |
|---|---|---|
| Sennrich, Haddow and Birch, [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909) | 2016 | [2](../02_Deep_Learning_and_NLP.md) |
| Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Kudo, [*Subword Regularization*](https://arxiv.org/abs/1804.10959) (Unigram LM) | 2018 | [2](../02_Deep_Learning_and_NLP.md) |
| Kudo and Richardson, [*SentencePiece*](https://arxiv.org/abs/1808.06226) | 2018 | [2](../02_Deep_Learning_and_NLP.md) |
| Petrov et al., [*Language Model Tokenizers Introduce Unfairness Between Languages*](https://arxiv.org/abs/2305.15425) | 2023 | [2](../02_Deep_Learning_and_NLP.md) |
| Land and Bartolo, [*Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models*](https://arxiv.org/abs/2405.05417) | 2024 | [2](../02_Deep_Learning_and_NLP.md) |

### Word embeddings

| Paper | Year | Chapters |
|---|---|---|
| Mikolov et al., [*Efficient Estimation of Word Representations in Vector Space*](https://arxiv.org/abs/1301.3781) | 2013 | [2](../02_Deep_Learning_and_NLP.md) |
| Mikolov et al., [*Distributed Representations of Words and Phrases and their Compositionality*](https://arxiv.org/abs/1310.4546) | 2013 | [2](../02_Deep_Learning_and_NLP.md) |
| Pennington, Socher and Manning, [*GloVe*](https://aclanthology.org/D14-1162/) | 2014 | [2](../02_Deep_Learning_and_NLP.md) |
| Bojanowski et al., [*Enriching Word Vectors with Subword Information*](https://arxiv.org/abs/1607.04606) (FastText) | 2017 | [2](../02_Deep_Learning_and_NLP.md) |
| Bolukbasi et al., [*Man is to Computer Programmer as Woman is to Homemaker?*](https://arxiv.org/abs/1607.06520) | 2016 | [2](../02_Deep_Learning_and_NLP.md) |
| Caliskan, Bryson and Narayanan, [*Semantics derived automatically from language corpora contain human-like biases*](https://arxiv.org/abs/1608.07187) | 2017 | [2](../02_Deep_Learning_and_NLP.md) |
| Nissim, van Noord and van der Goot, [*Fair is Better than Sensational*](https://arxiv.org/abs/1905.09866) | 2020 | [2](../02_Deep_Learning_and_NLP.md) |

### Recurrent networks and attention

| Paper | Year | Chapters |
|---|---|---|
| Hochreiter and Schmidhuber, [*Long Short-Term Memory*](https://doi.org/10.1162/neco.1997.9.8.1735) | 1997 | [2](../02_Deep_Learning_and_NLP.md) |
| Cho et al., [*Learning Phrase Representations using RNN Encoder–Decoder*](https://arxiv.org/abs/1406.1078) (GRU) | 2014 | [2](../02_Deep_Learning_and_NLP.md) |
| Sutskever, Vinyals and Le, [*Sequence to Sequence Learning with Neural Networks*](https://arxiv.org/abs/1409.3215) | 2014 | [2](../02_Deep_Learning_and_NLP.md) |
| Bahdanau, Cho and Bengio, [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473) | 2014 | [2](../02_Deep_Learning_and_NLP.md) |
| Luong, Pham and Manning, [*Effective Approaches to Attention-based Neural Machine Translation*](https://arxiv.org/abs/1508.04025) | 2015 | [2](../02_Deep_Learning_and_NLP.md) |
| Jozefowicz, Zaremba and Sutskever, [*An Empirical Exploration of Recurrent Network Architectures*](https://proceedings.mlr.press/v37/jozefowicz15.html) | 2015 | [2](../02_Deep_Learning_and_NLP.md) |

### Transformers

| Paper | Year | Chapters |
|---|---|---|
| Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) | 2017 | [2](../02_Deep_Learning_and_NLP.md) |
| Xiong et al., [*On Layer Normalization in the Transformer Architecture*](https://arxiv.org/abs/2002.04745) | 2020 | [2](../02_Deep_Learning_and_NLP.md) |
| Shazeer, [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150) (MQA) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Ainslie et al., [*GQA: Training Generalized Multi-Query Transformer Models*](https://arxiv.org/abs/2305.13245) | 2023 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Shazeer, [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202) | 2020 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Jiang et al., [*Mixtral of Experts*](https://arxiv.org/abs/2401.04088) | 2024 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Press and Wolf, [*Using the Output Embedding to Improve Language Models*](https://arxiv.org/abs/1608.05859) (weight tying) | 2017 | [2](../02_Deep_Learning_and_NLP.md) |
| Dao et al., [*FlashAttention*](https://arxiv.org/abs/2205.14135) | 2022 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Su et al., [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864) | 2021 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Press, Smith and Lewis, [*Train Short, Test Long*](https://arxiv.org/abs/2108.12409) (ALiBi) | 2021 | [2](../02_Deep_Learning_and_NLP.md) |
| Chen et al., [*Extending Context Window of Large Language Models via Positional Interpolation*](https://arxiv.org/abs/2306.15595) | 2023 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Peng et al., [*YaRN: Efficient Context Window Extension of Large Language Models*](https://arxiv.org/abs/2309.00071) | 2023 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md) |
| Gu and Dao, [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752) | 2023 | [2](../02_Deep_Learning_and_NLP.md) |
| Haviv et al., [*Transformer Language Models without Positional Encodings Still Learn Positional Information*](https://arxiv.org/abs/2203.16634) | 2022 | [2](../02_Deep_Learning_and_NLP.md) |

### Model families and transfer learning

| Paper | Year | Chapters |
|---|---|---|
| Devlin et al., [*BERT*](https://arxiv.org/abs/1810.04805) | 2018 | [2](../02_Deep_Learning_and_NLP.md) |
| Liu et al., [*RoBERTa*](https://arxiv.org/abs/1907.11692) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Clark et al., [*ELECTRA*](https://arxiv.org/abs/2003.10555) | 2020 | [2](../02_Deep_Learning_and_NLP.md) |
| Raffel et al., [*Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*](https://arxiv.org/abs/1910.10683) (T5) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Lewis et al., [*BART*](https://arxiv.org/abs/1910.13461) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (GPT-3) | 2020 | [2](../02_Deep_Learning_and_NLP.md), [3](../03_Large_Language_Models.md), [4](../04_Prompt_Engineering.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Turc et al., [*Well-Read Students Learn Better*](https://arxiv.org/abs/1908.08962) (the compact BERT models) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Reimers and Gurevych, [*Sentence-BERT*](https://arxiv.org/abs/1908.10084) | 2019 | [2](../02_Deep_Learning_and_NLP.md), [5](../05_Embeddings_and_Vector_Databases.md) |
| Ethayarajh, [*How Contextual are Contextualized Word Representations?*](https://arxiv.org/abs/1909.00512) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Tenney, Das and Pavlick, [*BERT Rediscovers the Classical NLP Pipeline*](https://arxiv.org/abs/1905.05950) | 2019 | [2](../02_Deep_Learning_and_NLP.md) |
| Elhage et al., [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html) | 2021 | [2](../02_Deep_Learning_and_NLP.md) |
| Olsson et al., [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) | 2022 | [2](../02_Deep_Learning_and_NLP.md) |
| Geva et al., [*Transformer Feed-Forward Layers Are Key-Value Memories*](https://arxiv.org/abs/2012.14913) | 2021 | [2](../02_Deep_Learning_and_NLP.md) |

---

## Chapter 3 — Large Language Models

### Data, pretraining and scaling

| Paper | Year | Chapters |
|---|---|---|
| Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) | 2020 | [3](../03_Large_Language_Models.md) |
| Hoffmann et al., [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (Chinchilla) | 2022 | [3](../03_Large_Language_Models.md) |
| Penedo et al., [*The FineWeb Datasets*](https://arxiv.org/abs/2406.17557) | 2024 | [3](../03_Large_Language_Models.md) |
| Lee et al., [*Deduplicating Training Data Makes Language Models Better*](https://arxiv.org/abs/2107.06499) | 2022 | [3](../03_Large_Language_Models.md) |
| Wenzek et al., [*CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data*](https://arxiv.org/abs/1911.00359) | 2019 | [3](../03_Large_Language_Models.md) |
| Hu et al., [*MiniCPM*](https://arxiv.org/abs/2404.06395) (warmup–stable–decay schedule) | 2024 | [3](../03_Large_Language_Models.md) |
| Allal et al., [*SmolLM2: When Smol Goes Big*](https://arxiv.org/abs/2502.02737) | 2025 | [3](../03_Large_Language_Models.md) |

### Architecture

| Paper | Year | Chapters |
|---|---|---|
| Touvron et al., [*LLaMA: Open and Efficient Foundation Language Models*](https://arxiv.org/abs/2302.13971) | 2023 | [3](../03_Large_Language_Models.md) |
| Grattafiori et al., [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783) | 2024 | [3](../03_Large_Language_Models.md) |
| Zhang and Sennrich, [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467) | 2019 | [3](../03_Large_Language_Models.md) |
| Jiang et al., [*Mistral 7B*](https://arxiv.org/abs/2310.06825) | 2023 | [3](../03_Large_Language_Models.md) |
| DeepSeek-AI, [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434) (multi-head latent attention) | 2024 | [3](../03_Large_Language_Models.md) |
| DeepSeek-AI, [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437) | 2024 | [3](../03_Large_Language_Models.md) |
| Qwen Team, [*Qwen3 Technical Report*](https://arxiv.org/abs/2505.09388) | 2025 | [3](../03_Large_Language_Models.md) |
| OpenAI, [*gpt-oss-120b and gpt-oss-20b Model Card*](https://arxiv.org/abs/2508.10925) | 2025 | [3](../03_Large_Language_Models.md) |

### Context and long context

| Paper | Year | Chapters |
|---|---|---|
| Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://arxiv.org/abs/2307.03172) | 2023 | [3](../03_Large_Language_Models.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Hsieh et al., [*RULER: What's the Real Context Size of Your Long-Context Language Models?*](https://arxiv.org/abs/2404.06654) | 2024 | [3](../03_Large_Language_Models.md), [6](../06_Retrieval_Augmented_Generation.md) |

### Probabilities and decoding

| Paper | Year | Chapters |
|---|---|---|
| Fan, Lewis and Dauphin, [*Hierarchical Neural Story Generation*](https://arxiv.org/abs/1805.04833) (top-k) | 2018 | [3](../03_Large_Language_Models.md) |
| Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (nucleus sampling) | 2020 | [3](../03_Large_Language_Models.md) |
| Nguyen et al., [*Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs*](https://arxiv.org/abs/2407.01082) | 2024 | [3](../03_Large_Language_Models.md) |
| Keskar et al., [*CTRL: A Conditional Transformer Language Model*](https://arxiv.org/abs/1909.05858) (repetition penalty) | 2019 | [3](../03_Large_Language_Models.md) |
| OpenAI, [*GPT-4 Technical Report*](https://arxiv.org/abs/2303.08774) (calibration after post-training) | 2023 | [3](../03_Large_Language_Models.md) |

### Post-training and alignment

| Paper | Year | Chapters |
|---|---|---|
| Askell et al., [*A General Language Assistant as a Laboratory for Alignment*](https://arxiv.org/abs/2112.00861) | 2021 | [3](../03_Large_Language_Models.md) |
| Christiano et al., [*Deep Reinforcement Learning from Human Preferences*](https://arxiv.org/abs/1706.03741) | 2017 | [3](../03_Large_Language_Models.md) |
| Stiennon et al., [*Learning to Summarize from Human Feedback*](https://arxiv.org/abs/2009.01325) | 2020 | [3](../03_Large_Language_Models.md) |
| Ouyang et al., [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155) (InstructGPT) | 2022 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347) | 2017 | [3](../03_Large_Language_Models.md) |
| Zhou et al., [*LIMA: Less Is More for Alignment*](https://arxiv.org/abs/2305.11206) | 2023 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Rafailov et al., [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290) | 2023 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Azar et al., [*A General Theoretical Paradigm to Understand Learning from Human Preferences*](https://arxiv.org/abs/2310.12036) (IPO) | 2023 | [3](../03_Large_Language_Models.md) |
| Ethayarajh et al., [*KTO: Model Alignment as Prospect Theoretic Optimization*](https://arxiv.org/abs/2402.01306) | 2024 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Hong et al., [*ORPO: Monolithic Preference Optimization without Reference Model*](https://arxiv.org/abs/2403.07691) | 2024 | [3](../03_Large_Language_Models.md) |
| Meng et al., [*SimPO: Simple Preference Optimization with a Reference-Free Reward*](https://arxiv.org/abs/2405.14734) | 2024 | [3](../03_Large_Language_Models.md) |
| Bai et al., [*Constitutional AI: Harmlessness from AI Feedback*](https://arxiv.org/abs/2212.08073) | 2022 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Shao et al., [*DeepSeekMath*](https://arxiv.org/abs/2402.03300) (introduces GRPO) | 2024 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| DeepSeek-AI, [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948) | 2025 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Sharma et al., [*Towards Understanding Sycophancy in Language Models*](https://arxiv.org/abs/2310.13548) | 2023 | [3](../03_Large_Language_Models.md) |
| Qi et al., [*Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!*](https://arxiv.org/abs/2310.03693) | 2023 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |

### Hallucination

| Paper | Year | Chapters |
|---|---|---|
| Ji et al., [*Survey of Hallucination in Natural Language Generation*](https://arxiv.org/abs/2202.03629) | 2023 | [3](../03_Large_Language_Models.md) |
| Huang et al., [*A Survey on Hallucination in Large Language Models*](https://arxiv.org/abs/2311.05232) | 2023 | [3](../03_Large_Language_Models.md) |
| Kandpal et al., [*Large Language Models Struggle to Learn Long-Tail Knowledge*](https://arxiv.org/abs/2211.08411) | 2023 | [3](../03_Large_Language_Models.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Kalai et al., [*Why Language Models Hallucinate*](https://arxiv.org/abs/2509.04664) | 2025 | [3](../03_Large_Language_Models.md) |
| Zhang et al., [*How Language Model Hallucinations Can Snowball*](https://arxiv.org/abs/2305.13534) | 2023 | [3](../03_Large_Language_Models.md) |
| Manakul, Liusie and Gales, [*SelfCheckGPT*](https://arxiv.org/abs/2303.08896) | 2023 | [3](../03_Large_Language_Models.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Farquhar et al., [*Detecting Hallucinations in Large Language Models Using Semantic Entropy*](https://www.nature.com/articles/s41586-024-07421-0) (Nature) | 2024 | [3](../03_Large_Language_Models.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Dhuliawala et al., [*Chain-of-Verification Reduces Hallucination in Large Language Models*](https://arxiv.org/abs/2309.11495) | 2023 | [3](../03_Large_Language_Models.md), [6](../06_Retrieval_Augmented_Generation.md) |

### Inference, caching and serving

| Paper | Year | Chapters |
|---|---|---|
| Pope et al., [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102) | 2022 | [3](../03_Large_Language_Models.md) |
| Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (vLLM) | 2023 | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Yu et al., [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI) | 2022 | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md) |
| Dao, [*FlashAttention-2*](https://arxiv.org/abs/2307.08691) | 2023 | [3](../03_Large_Language_Models.md) |
| Shah et al., [*FlashAttention-3*](https://arxiv.org/abs/2407.08608) | 2024 | [3](../03_Large_Language_Models.md) |
| Zheng et al., [*SGLang: Efficient Execution of Structured Language Model Programs*](https://arxiv.org/abs/2312.07104) (RadixAttention) | 2023 | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md) |
| Leviathan, Kalman and Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) | 2023 | [3](../03_Large_Language_Models.md) |
| Chen et al., [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) | 2023 | [3](../03_Large_Language_Models.md) |
| Cai et al., [*Medusa*](https://arxiv.org/abs/2401.10774) | 2024 | [3](../03_Large_Language_Models.md) |
| Li et al., [*EAGLE*](https://arxiv.org/abs/2401.15077) | 2024 | [3](../03_Large_Language_Models.md) |
| Agrawal et al., [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310) (chunked prefill) | 2024 | [3](../03_Large_Language_Models.md) |
| Zhong et al., [*DistServe*](https://arxiv.org/abs/2401.09670) (disaggregated prefill and decode) | 2024 | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md) |
| Patel et al., [*Splitwise*](https://arxiv.org/abs/2311.18677) | 2024 | [3](../03_Large_Language_Models.md), [11](../11_Production_GenAI_Engineering.md) |
| Xiao et al., [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453) (StreamingLLM) | 2023 | [3](../03_Large_Language_Models.md) |
| Zhang et al., [*H2O: Heavy-Hitter Oracle for Efficient Generative Inference*](https://arxiv.org/abs/2306.14048) | 2023 | [3](../03_Large_Language_Models.md) |

### Quantization

| Paper | Year | Chapters |
|---|---|---|
| Dettmers et al., [*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*](https://arxiv.org/abs/2208.07339) | 2022 | [3](../03_Large_Language_Models.md) |
| Xiao et al., [*SmoothQuant*](https://arxiv.org/abs/2211.10438) | 2023 | [3](../03_Large_Language_Models.md) |
| Frantar et al., [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323) | 2023 | [3](../03_Large_Language_Models.md) |
| Lin et al., [*AWQ: Activation-aware Weight Quantization*](https://arxiv.org/abs/2306.00978) | 2024 | [3](../03_Large_Language_Models.md) |
| Dettmers et al., [*QLoRA: Efficient Finetuning of Quantized LLMs*](https://arxiv.org/abs/2305.14314) (NF4) | 2023 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Micikevicius et al., [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433) | 2022 | [3](../03_Large_Language_Models.md) |
| Rouhani et al., [*Microscaling Data Formats for Deep Learning*](https://arxiv.org/abs/2310.10537) (MX formats) | 2023 | [3](../03_Large_Language_Models.md) |

### Benchmarks and evaluation

| Paper | Year | Chapters |
|---|---|---|
| Hendrycks et al., [*Measuring Massive Multitask Language Understanding*](https://arxiv.org/abs/2009.03300) (MMLU) | 2021 | [3](../03_Large_Language_Models.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Wang et al., [*MMLU-Pro*](https://arxiv.org/abs/2406.01574) | 2024 | [3](../03_Large_Language_Models.md) |
| Gema et al., [*Are We Done with MMLU?*](https://arxiv.org/abs/2406.04127) | 2024 | [3](../03_Large_Language_Models.md) |
| Rein et al., [*GPQA: A Graduate-Level Google-Proof Q&A Benchmark*](https://arxiv.org/abs/2311.12022) | 2023 | [3](../03_Large_Language_Models.md) |
| Phan et al., [*Humanity's Last Exam*](https://arxiv.org/abs/2501.14249) | 2025 | [3](../03_Large_Language_Models.md) |
| Cobbe et al., [*Training Verifiers to Solve Math Word Problems*](https://arxiv.org/abs/2110.14168) (GSM8K) | 2021 | [3](../03_Large_Language_Models.md), [4](../04_Prompt_Engineering.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Hendrycks et al., [*Measuring Mathematical Problem Solving with the MATH Dataset*](https://arxiv.org/abs/2103.03874) | 2021 | [3](../03_Large_Language_Models.md) |
| Chen et al., [*Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374) (HumanEval) | 2021 | [3](../03_Large_Language_Models.md) |
| Jain et al., [*LiveCodeBench*](https://arxiv.org/abs/2403.07974) | 2024 | [3](../03_Large_Language_Models.md) |
| Jimenez et al., [*SWE-bench: Can Language Models Resolve Real-World GitHub Issues?*](https://arxiv.org/abs/2310.06770) | 2024 | [3](../03_Large_Language_Models.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Zhou et al., [*Instruction-Following Evaluation for Large Language Models*](https://arxiv.org/abs/2311.07911) (IFEval) | 2023 | [3](../03_Large_Language_Models.md) |
| Yao et al., [*τ-bench*](https://arxiv.org/abs/2406.12045) | 2024 | [3](../03_Large_Language_Models.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Chiang et al., [*Chatbot Arena*](https://arxiv.org/abs/2403.04132) | 2024 | [3](../03_Large_Language_Models.md) |
| Singh et al., [*The Leaderboard Illusion*](https://arxiv.org/abs/2504.20879) | 2025 | [3](../03_Large_Language_Models.md) |
| Zheng et al., [*Large Language Models Are Not Robust Multiple Choice Selectors*](https://arxiv.org/abs/2309.03882) | 2024 | [3](../03_Large_Language_Models.md) |
| Zhao et al., [*Calibrate Before Use: Improving Few-Shot Performance of Language Models*](https://arxiv.org/abs/2102.09690) | 2021 | [3](../03_Large_Language_Models.md), [4](../04_Prompt_Engineering.md) |
| Gu et al., [*OLMES: A Standard for Language Model Evaluations*](https://arxiv.org/abs/2406.08446) (cloze vs multiple-choice formulations) | 2024 | [3](../03_Large_Language_Models.md) |
| Srivastava et al., [*Beyond the Imitation Game*](https://arxiv.org/abs/2206.04615) (BIG-bench) | 2022 | [3](../03_Large_Language_Models.md) |
| Shi et al., [*Detecting Pretraining Data from Large Language Models*](https://arxiv.org/abs/2310.16789) (Min-K% Prob) | 2024 | [3](../03_Large_Language_Models.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Zhang et al., [*A Careful Examination of Large Language Model Performance on Grade School Arithmetic*](https://arxiv.org/abs/2405.00332) (GSM1k) | 2024 | [3](../03_Large_Language_Models.md) |
| Liang et al., [*Holistic Evaluation of Language Models*](https://arxiv.org/abs/2211.09110) (HELM) | 2022 | [3](../03_Large_Language_Models.md) |

### Open models and licensing

| Paper | Year | Chapters |
|---|---|---|
| Groeneveld et al., [*OLMo: Accelerating the Science of Language Models*](https://arxiv.org/abs/2402.00838) | 2024 | [3](../03_Large_Language_Models.md) |

---

## Chapter 4 — Prompt Engineering

### In-context learning and few-shot prompting

| Paper | Year | Chapters |
|---|---|---|
| Min et al., [*Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?*](https://arxiv.org/abs/2202.12837) | 2022 | [4](../04_Prompt_Engineering.md) |
| Wei et al., [*Larger Language Models Do In-Context Learning Differently*](https://arxiv.org/abs/2303.03846) | 2023 | [4](../04_Prompt_Engineering.md) |
| Zhou et al., [*Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering*](https://arxiv.org/abs/2309.17249) | 2024 | [4](../04_Prompt_Engineering.md) |
| Lu et al., [*Fantastically Ordered Prompts and Where to Find Them*](https://arxiv.org/abs/2104.08786) | 2022 | [4](../04_Prompt_Engineering.md) |
| Liu et al., [*What Makes Good In-Context Examples for GPT-3?*](https://arxiv.org/abs/2101.06804) | 2022 | [4](../04_Prompt_Engineering.md) |
| Agarwal et al., [*Many-Shot In-Context Learning*](https://arxiv.org/abs/2404.11018) | 2024 | [4](../04_Prompt_Engineering.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Li and Roth, [*Learning Question Classifiers*](https://aclanthology.org/C02-1150/) (TREC question types) | 2002 | [4](../04_Prompt_Engineering.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Sclar et al., [*Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design*](https://arxiv.org/abs/2310.11324) | 2024 | [4](../04_Prompt_Engineering.md) |

### Roles, personas and the instruction hierarchy

| Paper | Year | Chapters |
|---|---|---|
| Wallace et al., [*The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions*](https://arxiv.org/abs/2404.13208) | 2024 | [4](../04_Prompt_Engineering.md) |
| Zheng et al., [*When "A Helpful Assistant" Is Not Really Helpful: Personas in System Prompts Do Not Improve Performances of Large Language Models*](https://arxiv.org/abs/2311.10054) | 2024 | [4](../04_Prompt_Engineering.md) |

### Reasoning

| Paper | Year | Chapters |
|---|---|---|
| Wei et al., [*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*](https://arxiv.org/abs/2201.11903) | 2022 | [4](../04_Prompt_Engineering.md) |
| Kojima et al., [*Large Language Models are Zero-Shot Reasoners*](https://arxiv.org/abs/2205.11916) | 2022 | [4](../04_Prompt_Engineering.md) |
| Wang et al., [*Self-Consistency Improves Chain of Thought Reasoning in Language Models*](https://arxiv.org/abs/2203.11171) | 2023 | [4](../04_Prompt_Engineering.md) |
| Zhou et al., [*Least-to-Most Prompting Enables Complex Reasoning in Large Language Models*](https://arxiv.org/abs/2205.10625) | 2023 | [4](../04_Prompt_Engineering.md) |
| Yao et al., [*Tree of Thoughts: Deliberate Problem Solving with Large Language Models*](https://arxiv.org/abs/2305.10601) | 2023 | [4](../04_Prompt_Engineering.md) |
| Merrill and Sabharwal, [*The Expressive Power of Transformers with Chain of Thought*](https://arxiv.org/abs/2310.07923) | 2024 | [4](../04_Prompt_Engineering.md) |
| Sprague et al., [*To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning*](https://arxiv.org/abs/2409.12183) | 2024 | [4](../04_Prompt_Engineering.md) |
| Turpin et al., [*Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting*](https://arxiv.org/abs/2305.04388) | 2023 | [4](../04_Prompt_Engineering.md) |

### Structured outputs and constrained decoding

| Paper | Year | Chapters |
|---|---|---|
| Willard and Louf, [*Efficient Guided Generation for Large Language Models*](https://arxiv.org/abs/2307.09702) (Outlines) | 2023 | [4](../04_Prompt_Engineering.md), [7](../07_Frameworks_and_Ecosystem.md) |
| Dong et al., [*XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models*](https://arxiv.org/abs/2411.15100) | 2024 | [4](../04_Prompt_Engineering.md) |
| Tam et al., [*Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models*](https://arxiv.org/abs/2408.02442) | 2024 | [4](../04_Prompt_Engineering.md) |

### Prompt injection and jailbreaks

| Paper | Year | Chapters |
|---|---|---|
| Greshake et al., [*Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*](https://arxiv.org/abs/2302.12173) | 2023 | [4](../04_Prompt_Engineering.md), [6](../06_Retrieval_Augmented_Generation.md), [9](../09_AI_Agents_and_Agentic_Systems.md), [11](../11_Production_GenAI_Engineering.md) |
| Hines et al., [*Defending Against Indirect Prompt Injection Attacks With Spotlighting*](https://arxiv.org/abs/2403.14720) | 2024 | [4](../04_Prompt_Engineering.md) |
| Debenedetti et al., [*Defeating Prompt Injections by Design*](https://arxiv.org/abs/2503.18813) (CaMeL) | 2025 | [4](../04_Prompt_Engineering.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Beurer-Kellner et al., [*Design Patterns for Securing LLM Agents against Prompt Injections*](https://arxiv.org/abs/2506.08837) | 2025 | [4](../04_Prompt_Engineering.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Anil et al., [*Many-shot Jailbreaking*](https://www.anthropic.com/research/many-shot-jailbreaking) | 2024 | [4](../04_Prompt_Engineering.md) |
| Zou et al., [*Universal and Transferable Adversarial Attacks on Aligned Language Models*](https://arxiv.org/abs/2307.15043) | 2023 | [4](../04_Prompt_Engineering.md) |

### Prompt optimization

| Paper | Year | Chapters |
|---|---|---|
| Zhou et al., [*Large Language Models Are Human-Level Prompt Engineers*](https://arxiv.org/abs/2211.01910) (APE) | 2023 | [4](../04_Prompt_Engineering.md) |
| Yang et al., [*Large Language Models as Optimizers*](https://arxiv.org/abs/2309.03409) (OPRO) | 2024 | [4](../04_Prompt_Engineering.md) |
| Khattab et al., [*DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines*](https://arxiv.org/abs/2310.03714) | 2024 | [4](../04_Prompt_Engineering.md) |
| Opsahl-Ong et al., [*Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs*](https://arxiv.org/abs/2406.11695) (MIPROv2) | 2024 | [4](../04_Prompt_Engineering.md) |
| Yuksekgonul et al., [*Optimizing generative AI by backpropagating language model feedback*](https://arxiv.org/abs/2406.07496) (TextGrad; Nature), preprint | 2025 | [4](../04_Prompt_Engineering.md) |
| Agrawal et al., [*GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*](https://arxiv.org/abs/2507.19457) | 2025 | [4](../04_Prompt_Engineering.md) |
| Jiang et al., [*LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models*](https://arxiv.org/abs/2310.05736) | 2023 | [4](../04_Prompt_Engineering.md), [6](../06_Retrieval_Augmented_Generation.md) |

### Evaluation

| Paper | Year | Chapters |
|---|---|---|
| Zheng et al., [*Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*](https://arxiv.org/abs/2306.05685) | 2023 | [4](../04_Prompt_Engineering.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |

---

## Chapter 5 — Embeddings and Vector Databases

### Embedding models and training

| Paper | Year | Chapters |
|---|---|---|
| Henderson et al., [*Efficient Natural Language Response Suggestion for Smart Reply*](https://arxiv.org/abs/1705.00652) (in-batch negatives) | 2017 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Karpukhin et al., [*Dense Passage Retrieval for Open-Domain Question Answering*](https://arxiv.org/abs/2004.04906) | 2020 | [5](../05_Embeddings_and_Vector_Databases.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Gao et al., [*Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup*](https://arxiv.org/abs/2101.06983) (GradCache) | 2021 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Wang et al., [*Text Embeddings by Weakly-Supervised Contrastive Pre-training*](https://arxiv.org/abs/2212.03533) (E5) | 2022 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Li et al., [*Towards General Text Embeddings with Multi-stage Contrastive Learning*](https://arxiv.org/abs/2308.03281) (GTE) | 2023 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Xiao et al., [*C-Pack: Packed Resources For General Chinese Embeddings*](https://arxiv.org/abs/2309.07597) (BGE) | 2023 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Wang et al., [*Improving Text Embeddings with Large Language Models*](https://arxiv.org/abs/2401.00368) (E5-Mistral) | 2024 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Zhang et al., [*Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models*](https://arxiv.org/abs/2506.05176) | 2025 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Kusupati et al., [*Matryoshka Representation Learning*](https://arxiv.org/abs/2205.13147) | 2022 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Bonifacio et al., [*InPars: Data Augmentation for Information Retrieval using Large Language Models*](https://arxiv.org/abs/2202.05144) | 2022 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Dai et al., [*Promptagator: Few-shot Dense Retrieval From 8 Examples*](https://arxiv.org/abs/2209.11755) | 2022 | [5](../05_Embeddings_and_Vector_Databases.md) |

### Benchmarks and evaluation

| Paper | Year | Chapters |
|---|---|---|
| Muennighoff et al., [*MTEB: Massive Text Embedding Benchmark*](https://arxiv.org/abs/2210.07316) | 2022 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Thakur et al., [*BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*](https://arxiv.org/abs/2104.08663) | 2021 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Wadden et al., [*Fact or Fiction: Verifying Scientific Claims*](https://arxiv.org/abs/2004.14974) (SciFact) | 2020 | [5](../05_Embeddings_and_Vector_Databases.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Weller et al., [*On the Theoretical Limitations of Embedding-Based Retrieval*](https://arxiv.org/abs/2508.21038) (LIMIT) | 2025 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Aumüller et al., [*ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms*](https://arxiv.org/abs/1807.05614) | 2020 | [5](../05_Embeddings_and_Vector_Databases.md) |

### Lexical, sparse and hybrid retrieval

| Paper | Year | Chapters |
|---|---|---|
| Robertson and Zaragoza, [*The Probabilistic Relevance Framework: BM25 and Beyond*](https://doi.org/10.1561/1500000019) | 2009 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Lv and Zhai, [*Lower-Bounding Term Frequency Normalization*](https://doi.org/10.1145/2063576.2063584) (BM25+) | 2011 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Formal et al., [*SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking*](https://arxiv.org/abs/2107.05720) | 2021 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Cormack, Clarke and Büttcher, [*Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*](https://doi.org/10.1145/1571941.1572114) | 2009 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Carbonell and Goldstein, [*The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries*](https://doi.org/10.1145/290941.291025) | 1998 | [5](../05_Embeddings_and_Vector_Databases.md) |

### Reranking and late interaction

| Paper | Year | Chapters |
|---|---|---|
| Nogueira and Cho, [*Passage Re-ranking with BERT*](https://arxiv.org/abs/1901.04085) | 2019 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Khattab and Zaharia, [*ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT*](https://arxiv.org/abs/2004.12832) | 2020 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Santhanam et al., [*ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction*](https://arxiv.org/abs/2112.01488) | 2022 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Sun et al., [*Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents*](https://arxiv.org/abs/2304.09542) (RankGPT) | 2023 | [5](../05_Embeddings_and_Vector_Databases.md), [6](../06_Retrieval_Augmented_Generation.md) |

### Chunking and context

| Paper | Year | Chapters |
|---|---|---|
| Günther et al., [*Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models*](https://arxiv.org/abs/2409.04701) | 2024 | [5](../05_Embeddings_and_Vector_Databases.md), [6](../06_Retrieval_Augmented_Generation.md) |
| Qu et al., [*Is Semantic Chunking Worth the Computational Cost?*](https://arxiv.org/abs/2410.13070) | 2024 | [5](../05_Embeddings_and_Vector_Databases.md) |

### Vector indexes

| Paper | Year | Chapters |
|---|---|---|
| Malkov and Yashunin, [*Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*](https://arxiv.org/abs/1603.09320) (HNSW) | 2018 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Jégou, Douze and Schmid, [*Product Quantization for Nearest Neighbor Search*](https://doi.org/10.1109/TPAMI.2010.57) | 2011 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Ge et al., [*Optimized Product Quantization for Approximate Nearest Neighbor Search*](https://doi.org/10.1109/CVPR.2013.379) (OPQ) | 2013 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Subramanya et al., [*DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node*](https://papers.nips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html) | 2019 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Chen et al., [*SPANN: Highly-efficient Billion-scale Approximate Nearest Neighbor Search*](https://arxiv.org/abs/2111.08566) | 2021 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Patel et al., [*ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data*](https://arxiv.org/abs/2403.04871) | 2024 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Bachrach et al., [*Speeding Up the Xbox Recommender System Using a Euclidean Transformation for Inner-Product Spaces*](https://doi.org/10.1145/2645710.2645741) | 2014 | [5](../05_Embeddings_and_Vector_Databases.md) |
| Douze et al., [*The Faiss Library*](https://arxiv.org/abs/2401.08281) | 2024 | [5](../05_Embeddings_and_Vector_Databases.md) |

---

## Chapter 6 — Retrieval-Augmented Generation

### Origins of retrieval-augmented generation

| Paper | Year | Chapters |
|---|---|---|
| Chen et al., [*Reading Wikipedia to Answer Open-Domain Questions*](https://arxiv.org/abs/1704.00051) (DrQA) | 2017 | [6](../06_Retrieval_Augmented_Generation.md) |
| Guu et al., [*REALM: Retrieval-Augmented Language Model Pre-Training*](https://arxiv.org/abs/2002.08909) | 2020 | [6](../06_Retrieval_Augmented_Generation.md) |
| Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) | 2020 | [6](../06_Retrieval_Augmented_Generation.md) |
| Izacard and Grave, [*Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering*](https://arxiv.org/abs/2007.01282) (Fusion-in-Decoder) | 2021 | [6](../06_Retrieval_Augmented_Generation.md) |
| Borgeaud et al., [*Improving Language Models by Retrieving from Trillions of Tokens*](https://arxiv.org/abs/2112.04426) (RETRO) | 2022 | [6](../06_Retrieval_Augmented_Generation.md) |

### What models know, and when they ignore the evidence

| Paper | Year | Chapters |
|---|---|---|
| Ovadia et al., [*Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs*](https://arxiv.org/abs/2312.05934) | 2023 | [6](../06_Retrieval_Augmented_Generation.md), [8](../08_Fine_Tuning_and_Customization.md) |
| Longpre et al., [*Entity-Based Knowledge Conflicts in Question Answering*](https://arxiv.org/abs/2109.05052) | 2021 | [6](../06_Retrieval_Augmented_Generation.md) |
| Xie et al., [*Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts*](https://arxiv.org/abs/2305.13300) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Mallen et al., [*When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories*](https://arxiv.org/abs/2212.10511) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |

### Datasets used in this chapter

| Paper | Year | Chapters |
|---|---|---|
| Rajpurkar et al., [*Know What You Don't Know: Unanswerable Questions for SQuAD*](https://arxiv.org/abs/1806.03822) (SQuAD 2.0) | 2018 | [6](../06_Retrieval_Augmented_Generation.md) |
| Yang et al., [*HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*](https://arxiv.org/abs/1809.09600) | 2018 | [6](../06_Retrieval_Augmented_Generation.md) |
| Reddy et al., [*CoQA: A Conversational Question Answering Challenge*](https://arxiv.org/abs/1808.07042) | 2019 | [6](../06_Retrieval_Augmented_Generation.md) |

### Ingestion, chunking and enrichment

| Paper | Year | Chapters |
|---|---|---|
| Auer et al., [*Docling Technical Report*](https://arxiv.org/abs/2408.09869) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Chen et al., [*Dense X Retrieval: What Retrieval Granularity Should We Use?*](https://arxiv.org/abs/2312.06648) (propositions) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |
| Nogueira et al., [*Document Expansion by Query Prediction*](https://arxiv.org/abs/1904.08375) (doc2query) | 2019 | [6](../06_Retrieval_Augmented_Generation.md) |

### Query transformation, reranking and compression

| Paper | Year | Chapters |
|---|---|---|
| Gao et al., [*Precise Zero-Shot Dense Retrieval without Relevance Labels*](https://arxiv.org/abs/2212.10496) (HyDE) | 2022 | [6](../06_Retrieval_Augmented_Generation.md) |
| Wang et al., [*Query2doc: Query Expansion with Large Language Models*](https://arxiv.org/abs/2303.07678) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |
| Rackauckas, [*RAG-Fusion: a New Take on Retrieval-Augmented Generation*](https://arxiv.org/abs/2402.03367) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Zheng et al., [*Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models*](https://arxiv.org/abs/2310.06117) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |
| Xu et al., [*RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation*](https://arxiv.org/abs/2310.04408) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |

### Evaluation

| Paper | Year | Chapters |
|---|---|---|
| Es et al., [*Ragas: Automated Evaluation of Retrieval Augmented Generation*](https://arxiv.org/abs/2309.15217) | 2023 | [6](../06_Retrieval_Augmented_Generation.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Saad-Falcon et al., [*ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems*](https://arxiv.org/abs/2311.09476) | 2023 | [6](../06_Retrieval_Augmented_Generation.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Architectures

| Paper | Year | Chapters |
|---|---|---|
| Sarthi et al., [*RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval*](https://arxiv.org/abs/2401.18059) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Xiong et al., [*Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval*](https://arxiv.org/abs/2009.12756) | 2020 | [6](../06_Retrieval_Augmented_Generation.md) |
| Press et al., [*Measuring and Narrowing the Compositionality Gap in Language Models*](https://arxiv.org/abs/2210.03350) (Self-Ask) | 2022 | [6](../06_Retrieval_Augmented_Generation.md) |
| Trivedi et al., [*Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions*](https://arxiv.org/abs/2212.10509) (IRCoT) | 2022 | [6](../06_Retrieval_Augmented_Generation.md) |
| Edge et al., [*From Local to Global: A Graph RAG Approach to Query-Focused Summarization*](https://arxiv.org/abs/2404.16130) (GraphRAG) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Guo et al., [*LightRAG: Simple and Fast Retrieval-Augmented Generation*](https://arxiv.org/abs/2410.05779) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Gutiérrez et al., [*HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models*](https://arxiv.org/abs/2405.14831) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Yao et al., [*ReAct: Synergizing Reasoning and Acting in Language Models*](https://arxiv.org/abs/2210.03629) | 2022 | [6](../06_Retrieval_Augmented_Generation.md), [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Jin et al., [*Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*](https://arxiv.org/abs/2503.09516) | 2025 | [6](../06_Retrieval_Augmented_Generation.md) |
| Jeong et al., [*Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*](https://arxiv.org/abs/2403.14403) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Jiang et al., [*Active Retrieval Augmented Generation*](https://arxiv.org/abs/2305.06983) (FLARE) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |
| Yan et al., [*Corrective Retrieval Augmented Generation*](https://arxiv.org/abs/2401.15884) (CRAG) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Asai et al., [*Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*](https://arxiv.org/abs/2310.11511) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |

### Long context and RAG

| Paper | Year | Chapters |
|---|---|---|
| Li et al., [*Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach*](https://arxiv.org/abs/2407.16833) (Self-Route) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Xu et al., [*Retrieval meets Long Context Large Language Models*](https://arxiv.org/abs/2310.03025) | 2023 | [6](../06_Retrieval_Augmented_Generation.md) |
| Jin et al., [*Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG*](https://arxiv.org/abs/2410.05983) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Jiang et al., [*LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs*](https://arxiv.org/abs/2406.15319) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |
| Chan et al., [*Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks*](https://arxiv.org/abs/2412.15605) | 2024 | [6](../06_Retrieval_Augmented_Generation.md) |

---

## Chapter 8 — Fine-Tuning and Model Customization

### When to fine-tune, and what it can teach

| Paper | Year | Chapters |
|---|---|---|
| Gekhman et al., [*Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?*](https://arxiv.org/abs/2405.05904) | 2024 | [8](../08_Fine_Tuning_and_Customization.md), [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Zhang et al., [*RAFT: Adapting Language Model to Domain Specific RAG*](https://arxiv.org/abs/2403.10131) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |
| Bertsch et al., [*In-Context Learning with Long-Context Models: An In-Depth Exploration*](https://arxiv.org/abs/2405.00200) | 2025 | [8](../08_Fine_Tuning_and_Customization.md) |

### Instruction tuning, forgetting and safety

| Paper | Year | Chapters |
|---|---|---|
| Biderman et al., [*LoRA Learns Less and Forgets Less*](https://arxiv.org/abs/2405.09673) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |

### Full fine-tuning at scale

| Paper | Year | Chapters |
|---|---|---|
| Rajbhandari et al., [*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*](https://arxiv.org/abs/1910.02054) | 2020 | [8](../08_Fine_Tuning_and_Customization.md) |
| Zhao et al., [*PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*](https://arxiv.org/abs/2304.11277) | 2023 | [8](../08_Fine_Tuning_and_Customization.md) |
| Shoeybi et al., [*Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*](https://arxiv.org/abs/1909.08053) | 2019 | [8](../08_Fine_Tuning_and_Customization.md), [11](../11_Production_GenAI_Engineering.md) |

### Parameter-efficient fine-tuning

| Paper | Year | Chapters |
|---|---|---|
| Houlsby et al., [*Parameter-Efficient Transfer Learning for NLP*](https://arxiv.org/abs/1902.00751) (adapters) | 2019 | [8](../08_Fine_Tuning_and_Customization.md) |
| Li and Liang, [*Prefix-Tuning: Optimizing Continuous Prompts for Generation*](https://arxiv.org/abs/2101.00190) | 2021 | [8](../08_Fine_Tuning_and_Customization.md) |
| Lester et al., [*The Power of Scale for Parameter-Efficient Prompt Tuning*](https://arxiv.org/abs/2104.08691) | 2021 | [8](../08_Fine_Tuning_and_Customization.md) |
| Liu et al., [*Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning*](https://arxiv.org/abs/2205.05638) (IA³) | 2022 | [8](../08_Fine_Tuning_and_Customization.md) |
| Aghajanyan et al., [*Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*](https://arxiv.org/abs/2012.13255) | 2021 | [8](../08_Fine_Tuning_and_Customization.md) |
| Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) | 2021 | [8](../08_Fine_Tuning_and_Customization.md) |
| Kalajdzievski, [*A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA*](https://arxiv.org/abs/2312.03732) (rsLoRA) | 2023 | [8](../08_Fine_Tuning_and_Customization.md) |
| Liu et al., [*DoRA: Weight-Decomposed Low-Rank Adaptation*](https://arxiv.org/abs/2402.09353) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |
| Meng et al., [*PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models*](https://arxiv.org/abs/2404.02948) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |

### Data, synthetic data and distillation

| Paper | Year | Chapters |
|---|---|---|
| Wang et al., [*Self-Instruct: Aligning Language Models with Self-Generated Instructions*](https://arxiv.org/abs/2212.10560) | 2023 | [8](../08_Fine_Tuning_and_Customization.md) |
| Hsieh et al., [*Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes*](https://arxiv.org/abs/2305.02301) | 2023 | [8](../08_Fine_Tuning_and_Customization.md) |
| Shumailov et al., [*AI Models Collapse When Trained on Recursively Generated Data*](https://www.nature.com/articles/s41586-024-07566-y) (Nature) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |

### Preference optimization and reinforcement learning

| Paper | Year | Chapters |
|---|---|---|
| Tajwar et al., [*Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data*](https://arxiv.org/abs/2404.14367) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |
| Park et al., [*Disentangling Length from Quality in Direct Preference Optimization*](https://arxiv.org/abs/2403.19159) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |
| Yu et al., [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*](https://arxiv.org/abs/2503.14476) | 2025 | [8](../08_Fine_Tuning_and_Customization.md) |

### Model merging

| Paper | Year | Chapters |
|---|---|---|
| Ilharco et al., [*Editing Models with Task Arithmetic*](https://arxiv.org/abs/2212.04089) | 2023 | [8](../08_Fine_Tuning_and_Customization.md) |
| Yadav et al., [*TIES-Merging: Resolving Interference When Merging Models*](https://arxiv.org/abs/2306.01708) | 2023 | [8](../08_Fine_Tuning_and_Customization.md) |
| Yu et al., [*Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*](https://arxiv.org/abs/2311.03099) (DARE) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |
| Goddard et al., [*Arcee's MergeKit: A Toolkit for Merging Large Language Models*](https://arxiv.org/abs/2403.13257) | 2024 | [8](../08_Fine_Tuning_and_Customization.md) |

### Serving fine-tuned models

| Paper | Year | Chapters |
|---|---|---|
| Sheng et al., [*S-LoRA: Serving Thousands of Concurrent LoRA Adapters*](https://arxiv.org/abs/2311.03285) | 2024 | [8](../08_Fine_Tuning_and_Customization.md), [11](../11_Production_GenAI_Engineering.md) |

### Datasets used in this chapter

| Paper | Year | Chapters |
|---|---|---|
| Socher et al., [*Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank*](https://aclanthology.org/D13-1170/) (SST-2) | 2013 | [8](../08_Fine_Tuning_and_Customization.md) |

---

## Chapter 9 — AI Agents and Agentic Systems

### Agents and workflows

| Paper | Year | Chapters |
|---|---|---|
| Sumers et al., [*Cognitive Architectures for Language Agents*](https://arxiv.org/abs/2309.02427) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Schick et al., [*Toolformer: Language Models Can Teach Themselves to Use Tools*](https://arxiv.org/abs/2302.04761) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Patil et al., [*Gorilla: Large Language Model Connected with Massive APIs*](https://arxiv.org/abs/2305.15334) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |

### Reasoning, planning and self-correction

| Paper | Year | Chapters |
|---|---|---|
| Wang et al., [*Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models*](https://arxiv.org/abs/2305.04091) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Xu et al., [*ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models*](https://arxiv.org/abs/2305.18323) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Kim et al., [*An LLM Compiler for Parallel Function Calling*](https://arxiv.org/abs/2312.04511) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Madaan et al., [*Self-Refine: Iterative Refinement with Self-Feedback*](https://arxiv.org/abs/2303.17651) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Shinn et al., [*Reflexion: Language Agents with Verbal Reinforcement Learning*](https://arxiv.org/abs/2303.11366) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Huang et al., [*Large Language Models Cannot Self-Correct Reasoning Yet*](https://arxiv.org/abs/2310.01798) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |

### Memory

| Paper | Year | Chapters |
|---|---|---|
| Packer et al., [*MemGPT: Towards LLMs as Operating Systems*](https://arxiv.org/abs/2310.08560) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Park et al., [*Generative Agents: Interactive Simulacra of Human Behavior*](https://arxiv.org/abs/2304.03442) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |

### State, durability and human approval

| Paper | Year | Chapters |
|---|---|---|
| Garcia-Molina and Salem, [*Sagas*](https://doi.org/10.1145/38713.38742) (SIGMOD) | 1987 | [9](../09_AI_Agents_and_Agentic_Systems.md) |

### Multi-agent systems

| Paper | Year | Chapters |
|---|---|---|
| Wu et al., [*AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation*](https://arxiv.org/abs/2308.08155) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Li et al., [*CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society*](https://arxiv.org/abs/2303.17760) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Hong et al., [*MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework*](https://arxiv.org/abs/2308.00352) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Cemri et al., [*Why Do Multi-Agent LLM Systems Fail?*](https://arxiv.org/abs/2503.13657) | 2025 | [9](../09_AI_Agents_and_Agentic_Systems.md) |

### Evaluation and benchmarks

| Paper | Year | Chapters |
|---|---|---|
| Zhou et al., [*WebArena: A Realistic Web Environment for Building Autonomous Agents*](https://arxiv.org/abs/2307.13854) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Liu et al., [*AgentBench: Evaluating LLMs as Agents*](https://arxiv.org/abs/2308.03688) | 2023 | [9](../09_AI_Agents_and_Agentic_Systems.md) |
| Kapoor et al., [*AI Agents That Matter*](https://arxiv.org/abs/2407.01502) | 2024 | [9](../09_AI_Agents_and_Agentic_Systems.md) |

### Security

| Paper | Year | Chapters |
|---|---|---|
| Debenedetti et al., [*AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*](https://arxiv.org/abs/2406.13352) | 2024 | [9](../09_AI_Agents_and_Agentic_Systems.md) |

---

## Chapter 10 — Multimodal Generative AI

### Vision encoders and shared embedding spaces

| Paper | Year | Chapters |
|---|---|---|
| Dosovitskiy et al., [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929) (ViT) | 2020 | [10](../10_Multimodal_Generative_AI.md) |
| Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) (CLIP) | 2021 | [10](../10_Multimodal_Generative_AI.md) |
| Zhai et al., [*Sigmoid Loss for Language Image Pre-Training*](https://arxiv.org/abs/2303.15343) (SigLIP) | 2023 | [10](../10_Multimodal_Generative_AI.md) |
| Liang et al., [*Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*](https://arxiv.org/abs/2203.02053) | 2022 | [10](../10_Multimodal_Generative_AI.md) |

### Vision-language models

| Paper | Year | Chapters |
|---|---|---|
| Alayrac et al., [*Flamingo: a Visual Language Model for Few-Shot Learning*](https://arxiv.org/abs/2204.14198) | 2022 | [10](../10_Multimodal_Generative_AI.md) |
| Li et al., [*BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*](https://arxiv.org/abs/2301.12597) | 2023 | [10](../10_Multimodal_Generative_AI.md) |
| Liu et al., [*Visual Instruction Tuning*](https://arxiv.org/abs/2304.08485) (LLaVA) | 2023 | [10](../10_Multimodal_Generative_AI.md) |
| Laurençon et al., [*Building and better understanding vision-language models: insights and future directions*](https://arxiv.org/abs/2408.12637) (Idefics3) | 2024 | [10](../10_Multimodal_Generative_AI.md) |
| Marafioti et al., [*SmolVLM: Redefining small and efficient multimodal models*](https://arxiv.org/abs/2504.05299) | 2025 | [10](../10_Multimodal_Generative_AI.md) |

### OCR and document intelligence

| Paper | Year | Chapters |
|---|---|---|
| Shi et al., [*An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition*](https://arxiv.org/abs/1507.05717) (CRNN) | 2015 | [10](../10_Multimodal_Generative_AI.md) |
| Liao et al., [*Real-time Scene Text Detection with Differentiable Binarization*](https://arxiv.org/abs/1911.08947) (DBNet) | 2019 | [10](../10_Multimodal_Generative_AI.md) |
| Du et al., [*PP-OCR: A Practical Ultra Lightweight OCR System*](https://arxiv.org/abs/2009.09941) | 2020 | [10](../10_Multimodal_Generative_AI.md) |
| Xu et al., [*LayoutLM: Pre-training of Text and Layout for Document Image Understanding*](https://arxiv.org/abs/1912.13318) | 2019 | [10](../10_Multimodal_Generative_AI.md) |
| Kim et al., [*OCR-free Document Understanding Transformer*](https://arxiv.org/abs/2111.15664) (Donut) | 2021 | [10](../10_Multimodal_Generative_AI.md) |
| Blecher et al., [*Nougat: Neural Optical Understanding for Academic Documents*](https://arxiv.org/abs/2308.13418) | 2023 | [10](../10_Multimodal_Generative_AI.md) |

### Speech recognition and synthesis

| Paper | Year | Chapters |
|---|---|---|
| Baevski et al., [*wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*](https://arxiv.org/abs/2006.11477) | 2020 | [10](../10_Multimodal_Generative_AI.md) |
| Radford et al., [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://arxiv.org/abs/2212.04356) (Whisper) | 2022 | [10](../10_Multimodal_Generative_AI.md) |
| Shen et al., [*Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions*](https://arxiv.org/abs/1712.05884) (Tacotron 2) | 2017 | [10](../10_Multimodal_Generative_AI.md) |
| Kong et al., [*HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis*](https://arxiv.org/abs/2010.05646) | 2020 | [10](../10_Multimodal_Generative_AI.md) |
| Kim et al., [*Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech*](https://arxiv.org/abs/2106.06103) (VITS) | 2021 | [10](../10_Multimodal_Generative_AI.md) |
| Pratap et al., [*Scaling Speech Technology to 1,000+ Languages*](https://arxiv.org/abs/2305.13516) (MMS) | 2023 | [10](../10_Multimodal_Generative_AI.md) |

### Audio understanding and voice pipelines

| Paper | Year | Chapters |
|---|---|---|
| Bredin et al., [*pyannote.audio: neural building blocks for speaker diarization*](https://arxiv.org/abs/1911.01255) | 2019 | [10](../10_Multimodal_Generative_AI.md) |
| Gong et al., [*AST: Audio Spectrogram Transformer*](https://arxiv.org/abs/2104.01778) | 2021 | [10](../10_Multimodal_Generative_AI.md) |
| Elizalde et al., [*CLAP: Learning Audio Concepts From Natural Language Supervision*](https://arxiv.org/abs/2206.04769) | 2022 | [10](../10_Multimodal_Generative_AI.md) |
| Chu et al., [*Qwen-Audio: Advancing Universal Audio Understanding via Unified Large-Scale Audio-Language Models*](https://arxiv.org/abs/2311.07919) | 2023 | [10](../10_Multimodal_Generative_AI.md) |
| Défossez et al., [*Moshi: a speech-text foundation model for real-time dialogue*](https://arxiv.org/abs/2410.00037) | 2024 | [10](../10_Multimodal_Generative_AI.md) |

### Image generation

| Paper | Year | Chapters |
|---|---|---|
| Ho et al., [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) (DDPM) | 2020 | [10](../10_Multimodal_Generative_AI.md) |
| Song et al., [*Denoising Diffusion Implicit Models*](https://arxiv.org/abs/2010.02502) (DDIM) | 2020 | [10](../10_Multimodal_Generative_AI.md) |
| Rombach et al., [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752) | 2021 | [10](../10_Multimodal_Generative_AI.md) |
| Ho and Salimans, [*Classifier-Free Diffusion Guidance*](https://arxiv.org/abs/2207.12598) | 2022 | [10](../10_Multimodal_Generative_AI.md) |
| Peebles and Xie, [*Scalable Diffusion Models with Transformers*](https://arxiv.org/abs/2212.09748) (DiT) | 2022 | [10](../10_Multimodal_Generative_AI.md) |
| Lipman et al., [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747) | 2022 | [10](../10_Multimodal_Generative_AI.md) |
| Liu et al., [*Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*](https://arxiv.org/abs/2209.03003) | 2022 | [10](../10_Multimodal_Generative_AI.md) |
| Esser et al., [*Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*](https://arxiv.org/abs/2403.03206) (Stable Diffusion 3) | 2024 | [10](../10_Multimodal_Generative_AI.md) |

### Multimodal RAG

| Paper | Year | Chapters |
|---|---|---|
| Faysse et al., [*ColPali: Efficient Document Retrieval with Vision Language Models*](https://arxiv.org/abs/2407.01449) | 2024 | [10](../10_Multimodal_Generative_AI.md) |

---

## Chapter 11 — Production-Grade GenAI Engineering

### Service design, concurrency and streaming

| Paper | Year | Chapters |
|---|---|---|
| Little, [*A Proof for the Queuing Formula: L = λW*](https://doi.org/10.1287/opre.9.3.383) (Operations Research) | 1961 | [11](../11_Production_GenAI_Engineering.md) |

### Jobs, data and caching

| Paper | Year | Chapters |
|---|---|---|
| Zhang, Baldridge and He, [*PAWS: Paraphrase Adversaries from Word Scrambling*](https://arxiv.org/abs/1904.01130) | 2019 | [11](../11_Production_GenAI_Engineering.md) |

### Serving, batching and scaling

| Paper | Year | Chapters |
|---|---|---|
| Agrawal et al., [*SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*](https://arxiv.org/abs/2308.16369) | 2023 | [11](../11_Production_GenAI_Engineering.md) |
| Mirrokni, Thorup and Zadimoghaddam, [*Consistent Hashing with Bounded Loads*](https://arxiv.org/abs/1608.01350) | 2016 | [11](../11_Production_GenAI_Engineering.md) |

### Reliability

| Paper | Year | Chapters |
|---|---|---|
| Dean and Barroso, [*The Tail at Scale*](https://doi.org/10.1145/2408776.2408794) (Communications of the ACM) | 2013 | [11](../11_Production_GenAI_Engineering.md) |

---

## Chapter 12 — LLMOps, Evaluation & Deployment

### Evaluation sets, contamination and statistics

| Paper | Year | Chapters |
|---|---|---|
| McNemar, [*Note on the Sampling Error of the Difference between Correlated Proportions or Percentages*](https://doi.org/10.1007/BF02295996) (Psychometrika) | 1947 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Holm, [*A Simple Sequentially Rejective Multiple Test Procedure*](https://www.jstor.org/stable/4615733) (Scandinavian Journal of Statistics) | 1979 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### LLM judges and evaluation frameworks

| Paper | Year | Chapters |
|---|---|---|
| Wang et al., [*Large Language Models are not Fair Evaluators*](https://arxiv.org/abs/2305.17926) | 2023 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Panickssery, Bowman and Feng, [*LLM Evaluators Recognize and Favor Their Own Generations*](https://arxiv.org/abs/2404.13076) | 2024 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Liu et al., [*G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment*](https://arxiv.org/abs/2303.16634) (EMNLP) | 2023 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Hallucination detection

| Paper | Year | Chapters |
|---|---|---|
| Niu et al., [*RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models*](https://arxiv.org/abs/2401.00396) (ACL) | 2024 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Laban et al., [*SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization*](https://arxiv.org/abs/2111.09525) (TACL) | 2022 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Tang, Laban and Durrett, [*MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents*](https://arxiv.org/abs/2404.10774) (EMNLP) | 2024 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Ravi et al., [*Lynx: An Open Source Hallucination Evaluation Model*](https://arxiv.org/abs/2407.08488) | 2024 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Min et al., [*FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation*](https://arxiv.org/abs/2305.14251) (EMNLP) | 2023 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Hardware and performance

| Paper | Year | Chapters |
|---|---|---|
| Williams, Waterman and Patterson, [*Roofline: An Insightful Visual Performance Model for Multicore Architectures*](https://doi.org/10.1145/1498765.1498785) (Communications of the ACM) | 2009 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

### Online evaluation and experimentation

| Paper | Year | Chapters |
|---|---|---|
| Lopez-Paz and Oquab, [*Revisiting Classifier Two-Sample Tests*](https://arxiv.org/abs/1610.06545) (ICLR) | 2017 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Rabanser, Günnemann and Lipton, [*Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift*](https://arxiv.org/abs/1810.11953) (NeurIPS) | 2019 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Pocock, [*Group sequential methods in the design and analysis of clinical trials*](https://doi.org/10.1093/biomet/64.2.191) (Biometrika) | 1977 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| O'Brien and Fleming, [*A Multiple Testing Procedure for Clinical Trials*](https://doi.org/10.2307/2530245) (Biometrics) | 1979 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |
| Johari et al., [*Always Valid Inference: Bringing Sequential Analysis to A/B Testing*](https://arxiv.org/abs/1512.04922) (Operations Research, 2022) | 2015 | [12](../12_LLMOps_Evaluation_and_Deployment.md) |

---

## Chapter 13 — Capstone & Career Launch

### Capstone data

| Paper | Year | Chapters |
|---|---|---|
| Yu et al., [*Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*](https://arxiv.org/abs/1809.08887) (EMNLP) | 2018 | [13](../13_Capstone_and_Career_Launch.md) |

### Documenting a project

| Paper | Year | Chapters |
|---|---|---|
| Mitchell et al., [*Model Cards for Model Reporting*](https://arxiv.org/abs/1810.03993) (FAT*) | 2019 | [13](../13_Capstone_and_Career_Launch.md) |
| Gebru et al., [*Datasheets for Datasets*](https://arxiv.org/abs/1803.09010) (CACM 2021) | 2018 | [13](../13_Capstone_and_Career_Launch.md) |

---

> **Key takeaways**
> - Start with the twenty-five papers above; read the rest when a chapter depends on one.
> - Read in passes and stop when you know enough: most papers need only the first.
> - For each paper, ask what was compared, on what data, at what cost and with what limits.
> - A preprint is unreviewed, and a benchmark score is a snapshot: look for replications and updates.
