# Generative AI Engineering

### From Software Engineer to Production GenAI Engineer: A 26-Week Course

> **Edition:** December 2026 · **Primary language:** Python 3.11+ · **Pace:** 10–12 hours/week for 26 weeks
> **Target roles:** Generative AI Engineer · Applied AI Engineer · AI Backend Engineer · LLM Engineer

---

## Why This Course Exists

Plenty of material teaches you how to call an LLM API and wire up a basic retrieval chatbot. That is
roughly where most candidates for GenAI roles stop. The engineers who get hired into serious GenAI
teams can do considerably more:

- **Explain the machine.** Why does a transformer need positional information? What does the
  KV cache store, and how big is it for a given model? Why is decoding memory-bound while prefill
  is compute-bound? What exactly does temperature do to a probability distribution?
- **Design systems, not demos.** Ingestion pipelines that survive malformed PDFs, hybrid retrieval
  with reranking, tenant isolation, streaming APIs, queues, caches, rate limits, fallbacks,
  observability and cost controls.
- **Measure quality.** Golden datasets, retrieval metrics, faithfulness, LLM-as-a-judge with known
  biases, regression gates in CI — and the judgment to know when a metric is lying.
- **Make trade-offs out loud.** RAG vs fine-tuning vs long context. Agent vs workflow. pgvector vs a
  dedicated vector database. Proprietary vs open-weight. Interviewers at strong product companies
  probe exactly these decisions.

This course is built around those four abilities. It emphasizes **GenAI engineering, production
architecture, system design and interview readiness**. Frameworks such as LangChain and LlamaIndex
appear where they earn their place, and the course is explicit about when *not* to use them.

## Who It Is For

You are a working software engineer with roughly three years of full-stack experience: Python with
Django/Flask/FastAPI, a JavaScript framework, PostgreSQL/MySQL, Redis/RabbitMQ/Celery, Docker,
some Kubernetes, AWS/Azure fundamentals, perhaps Databricks — and you have already built a basic
LLM feature or two. The course never re-teaches Python syntax, REST fundamentals or frontend basics.
It spends your time on what is new: the mathematics and architecture of models, retrieval, agents,
evaluation, and running all of it in production.

No expensive hardware is assumed. Almost everything runs on a laptop CPU (local models through
Ollama or llama.cpp, small Hugging Face models, local embedding models). Where a GPU is genuinely
required — fine-tuning, image generation — the labs are sized for a free or low-cost cloud notebook
GPU such as a Google Colab T4.

---

## Course Map

```mermaid
flowchart LR
    subgraph F["Foundations (Weeks 1–8)"]
        L1["L1 Math & ML"] --> L2["L2 Deep Learning & NLP"] --> L3["L3 LLM Internals"]
        L3 --> L4["L4 Prompt Engineering"] --> L5["L5 Embeddings & Vector DBs"]
    end
    subgraph B["Building (Weeks 9–21)"]
        L6["L6 RAG"] --> L7["L7 Frameworks"] --> L8["L8 Fine-Tuning"]
        L8 --> L9["L9 Agents"] --> L10["L10 Multimodal"]
    end
    subgraph P["Production (Weeks 22–26)"]
        L11["L11 Production Engineering"] --> L12["L12 LLMOps & Deployment"] --> C["Capstone & Interviews"]
    end
    L5 --> L6
    L10 --> L11
```
*Figure 0.1 — The twelve levels grouped into three phases. Each phase ends with portfolio projects.*

The three phases build on each other deliberately:

1. **Foundations (Levels 1–5)** give you the vocabulary and mental models: vectors and gradients,
   attention and transformers, how an LLM turns logits into tokens, how to steer it with prompts and
   structured outputs, and how embeddings and approximate-nearest-neighbour indexes work.
2. **Building (Levels 6–10)** is where you construct real systems: retrieval-augmented generation
   from basic to agentic, the framework ecosystem, fine-tuning with LoRA/QLoRA, agents with LangGraph,
   and multimodal pipelines.
3. **Production (Levels 11–12)** turns prototypes into services: FastAPI backends with streaming,
   queues, caching, security, cost control and observability, then evaluation, CI/CD and deployment
   to Kubernetes, AWS and Azure.

Eight portfolio projects run alongside the levels. The interview preparation track runs through the
whole course and intensifies in the final weeks.

---

## Repository Structure

```text
.
├── README.md                              ← you are here
├── 00_Course_Roadmap.md                   ← week-by-week 26-week plan with milestones
├── 01_Math_and_ML_Foundations.md          ← Level 1
├── 02_Deep_Learning_and_NLP.md            ← Level 2
├── 03_Large_Language_Models.md            ← Level 3
├── 04_Prompt_Engineering.md               ← Level 4
├── 05_Embeddings_and_Vector_Databases.md  ← Level 5
├── 06_Retrieval_Augmented_Generation.md   ← Level 6 (the largest chapter)
├── 07_Frameworks_and_Ecosystem.md         ← Level 7
├── 08_Fine_Tuning_and_Customization.md    ← Level 8
├── 09_AI_Agents_and_Agentic_Systems.md    ← Level 9
├── 10_Multimodal_Generative_AI.md         ← Level 10
├── 11_Production_GenAI_Engineering.md     ← Level 11
├── 12_LLMOps_Evaluation_and_Deployment.md ← Level 12
├── 13_Capstone_and_Career_Launch.md       ← capstone brief, portfolio, resume
├── Glossary.md                            ← terminology reference
├── Projects/                              ← 8 portfolio projects, each with a full design
├── Interview_Preparation/                 ← coding, system design, 100+ GenAI questions
│   └── System_Design/                     ← 10 complete AI system design exercises
├── Diagrams/                              ← every Mermaid diagram as an editable .mmd file
├── Resources/                             ← curated documentation, courses and papers
├── tools/                                 ← PDF builder, diagram extractor, link/code checkers
├── PROGRESS.md                            ← build tracker and authoring conventions
└── GenAI_Engineering_Course.pdf           ← compiled textbook (clickable TOC, rendered diagrams)
```

---

## How to Use This Course

### The weekly rhythm

Each week in [the roadmap](00_Course_Roadmap.md) follows the same loop. Keeping it consistent
matters more than any single week's content.

| Block | Hours | What you do |
|-------|-------|-------------|
| Read & annotate | 3–4 | Work through the assigned sections. Re-derive the formulas and run every code block. |
| Labs | 3–4 | Complete the chapter's hands-on labs. Change parameters and observe what breaks. |
| Project | 2–3 | Advance the current portfolio project. Commit with meaningful messages. |
| Interview prep | 1–2 | One or two coding problems and five to ten conceptual questions, answered out loud. |

### Reading the chapters

Every level chapter has the same anatomy, so you always know where you are:

1. **Chapter at a Glance**: the learning objectives plus a *priority map* that labels each topic.
2. **Numbered sections**, each following the same arc: theory → why it matters → diagram →
   simple implementation → production-grade implementation → expected output → common mistakes →
   production considerations.
3. **Hands-on labs**, a **knowledge checkpoint** (with hidden answers), **interview questions**,
   **exercises** and **references**.

### Priority labels

Not everything deserves equal time. Each chapter's priority map uses three labels:

| Label | Meaning | How to treat it |
|-------|---------|-----------------|
| **CORE** | Must-know for the job and for interviews | Master it; be able to explain and implement it from memory |
| **ADVANCED** | Expected of strong or senior candidates | Understand deeply; implement once |
| **RESEARCH** | Optional, research-level depth | Read for intuition; return to it later |

Each topic also carries an **interview relevance** rating (High / Medium / Low). These ratings are
editorial judgments from the structure of typical AI engineering interview loops. They are not
statistics about any particular company.

### Callouts

> [!NOTE]
> Deeper insight: the "why" behind a mechanism, or a connection to another chapter.

> [!TIP]
> Production and engineering advice drawn from how real systems are built and operated.

> [!WARNING]
> A common mistake: something that silently produces wrong results or fails under load.

> [!IMPORTANT]
> **Interview focus:** a topic that comes up frequently in technical interviews for these roles.

> [!CAUTION]
> Security-sensitive guidance, such as handling credentials, untrusted input or tool permissions.

---

## Environment Setup

You need a reasonably modern laptop (16 GB RAM recommended, 8 GB workable) and the tools below.
Each project folder pins its own dependencies; the commands here prepare the shared baseline.

### 1. Python and a package manager

```bash
# Python 3.11 or newer. uv is fast and handles virtualenvs and lockfiles.
pip install uv            # or follow https://docs.astral.sh/uv/
uv venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
uv pip install numpy torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only PyTorch
uv pip install transformers sentence-transformers datasets openai anthropic fastapi uvicorn
```

### 2. Local models with Ollama

[Ollama](https://ollama.com) runs open-weight models locally and exposes an OpenAI-compatible
endpoint at `http://localhost:11434/v1`, so most code in this course runs against it unchanged.

```bash
ollama pull qwen3:4b          # a capable small model; pick a smaller tag on 8 GB machines
ollama pull nomic-embed-text  # a local embedding model
```

### 3. Infrastructure with Docker

```bash
# PostgreSQL with pgvector, Qdrant and Redis cover nearly every lab and project.
docker run -d --name pg -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg17
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
docker run -d --name redis -p 6379:6379 redis:7
```

### 4. API keys (optional but recommended)

The labs work with local models, but production patterns are easiest to learn against hosted APIs.
Keep keys in environment variables or a `.env` file excluded from version control. Never put
them in code.

```bash
export OPENAI_API_KEY=...       # https://platform.openai.com
export ANTHROPIC_API_KEY=...    # https://platform.claude.com — or run `ant auth login`
```

A disciplined learner spends very little on APIs across the whole course, because the labs default
to small models and local inference. Set a monthly budget limit in each provider's console anyway.

> [!TIP]
> Model names change frequently. Every code sample reads model IDs from configuration
> (`settings.llm_model`, environment variables) rather than hard-coding them. When a model is
> retired, you change one line of configuration. Check the provider's model page for current IDs.

### 5. A GPU when you need one

Only Level 8 (fine-tuning) and the image-generation part of Level 10 need a GPU. A free Colab T4
(16 GB) handles QLoRA fine-tuning of 0.5B–3B parameter models. Remember that the T4 does not
support bfloat16, so those labs use float16.

---

## Building the PDF Textbook

The Markdown files are the source of truth. The PDF is compiled from them with rendered Mermaid
diagrams, syntax-highlighted code, a clickable table of contents and PDF bookmarks.

```bash
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r tools/requirements.txt
python tools/build_pdf.py              # writes GenAI_Engineering_Course.pdf
python tools/extract_diagrams.py       # refreshes Diagrams/*.mmd from the chapters
python tools/check_code_blocks.py      # syntax-checks every Python code block
python tools/check_links.py            # validates external links
```

The builder uses Playwright to drive an installed Chromium-based browser (Microsoft Edge or Google
Chrome), so no separate browser download is needed.

---

## A Note on Currency

Library versions, API shapes and model names in this edition were checked against official
documentation in December 2026. Highlights of what changed recently, and what the course therefore
teaches:

- OpenAI's **Responses API** is the primary interface (`client.responses.create`/`parse`).
- Anthropic's current Claude models use **adaptive thinking with an `effort` control**, and they
  reject the classic `temperature`/`top_p`/`top_k` sampling parameters. Sampling is still taught in
  depth, because you control it directly when serving open-weight models.
- **LangChain 1.x** centres on `create_agent` with middleware. **LangGraph 1.x** is the standard for
  stateful agents, **Pydantic AI** has reached V2, **Transformers** has reached v5 and **TRL** v1,
  and **RAGAS 0.4** introduced a new metrics API.

The ecosystem moves quickly. Pin dependency versions in every project, read changelogs before
upgrading, and treat the course's code as patterns to understand rather than strings to memorize.

---

## Start Here

1. Skim [the roadmap](00_Course_Roadmap.md) to see the whole journey and its milestones.
2. Set up your environment using the steps above.
3. Begin with [Chapter 1: Mathematical and Machine Learning Foundations](01_Math_and_ML_Foundations.md).
4. Keep [the glossary](Glossary.md) open in a side tab.
5. Create your portfolio repository on day one and commit something every week.
