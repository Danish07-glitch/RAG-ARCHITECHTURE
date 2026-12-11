# Portfolio Projects

Eight projects run alongside the chapters, in order of increasing complexity. Each one turns a chapter's
ideas into a small system with the properties a reviewer looks for: tests that run without a network,
results with error bars, documented decisions and an honest list of limitations. Together they build up
to the capstone, P8.

---

## The Projects

| Project | Level | Core scope | Roadmap weeks | Builds on | You ship |
|---|---|---|---|---|---|
| [P1 Document Q&A RAG](P1_Document_QA_RAG.md) | Intermediate | 10–12 h | 8–11 | Chapters 5–6 | Hybrid retrieval, verified citations, abstention, group-level access, an evaluation with intervals |
| [P2 Enterprise Knowledge Assistant](P2_Enterprise_Knowledge_Assistant.md) | Intermediate | 10–12 h | 13 | P1, §5.5–5.6, §6.10–6.11 | Multi-tenant hybrid search with reranking, and an ablation that says what each stage adds |
| [P3 Agentic RAG](P3_Agentic_RAG.md) | Advanced | 8 h | 18–19 | P1, Chapter 9 | An agent that searches iteratively, measured against P1's fixed pipeline |
| [P4 Multi-Agent Workflow Automation](P4_Multi_Agent_Workflow_Automation.md) | Advanced | 10–12 h | extension (30) | Chapter 9 | A workflow of cooperating agents with approvals and a durable state |
| [P5 Fine-Tuned LLM Application](P5_Fine_Tuned_LLM_App.md) | Intermediate | 10–12 h | 14–16 | Chapter 8 | A fine-tuned small model that beats (or honestly fails to beat) its prompting baseline, served behind an API |
| [P6 Multimodal Document Intelligence](P6_Multimodal_Document_Intelligence.md) | Advanced | 10–12 h | extension (30) | Chapter 10 | Typed extraction from scanned and digital documents, with page routing and validation |
| [P7 AI API Gateway](P7_AI_API_Gateway.md) | Advanced | 8 h | 22–23 | §7.4, Chapter 11 | One API over several providers, with fallbacks, rate limits and a cost ledger |
| [P8 Enterprise AI Assistant](P8_Enterprise_AI_Assistant.md) (capstone) | Advanced | about 20 h in the 26 weeks; 55–70 h in all | 21–29 | P1–P3, P7, Chapters 11–13 | An assistant with authentication, authorization, monitoring, evaluation and deployment |

Hours are plans for each project's **core scope**, not measurements; every guide lists extensions
beyond it. P3, P4, P6, P7 and P8 are the advanced projects: each has to make several components work
together under constraints, which is the skill an experienced AI engineer is hired for.

```mermaid
flowchart LR
    P1["P1 Document<br/>Q&A RAG"] --> P2["P2 Knowledge<br/>assistant"]
    P1 --> P3["P3 Agentic<br/>RAG"]
    P3 --> P4["P4 Multi-agent<br/>workflows"]
    P5["P5 Fine-tuned<br/>LLM app"] --> P7["P7 AI API<br/>gateway"]
    P2 --> P8["P8 Enterprise<br/>assistant"]
    P3 --> P8
    P7 --> P8
    P6["P6 Multimodal<br/>documents"] -.-> P8
```
*Figure P.1 — How the projects build on each other. Solid arrows reuse code; the dotted arrow is an
optional capstone extension.*

---

## How Every Guide Is Organized

Every guide has the same seventeen numbered sections, so you always know where to look:

1. Problem statement · 2. Business use case · 3. Functional requirements · 4. Non-functional
requirements · 5. System architecture · 6. Technology stack · 7. Database schema · 8. API design ·
9. Folder structure · 10. Step-by-step implementation · 11. Important code examples · 12. Testing
strategy · 13. Deployment architecture · 14. Performance considerations · 15. Security considerations ·
16. Evaluation metrics · 17. Resume-ready project description

Before them, **Project at a Glance** says what you build in plain words, what the core scope contains and
which chapter sections to re-read. After them come **Extensions**, **Key Takeaways** and **References**.

Four conventions hold across all projects:

- **Code in the guides is tested.** The listings come from a working package whose tests run with fakes (a
  hashing embedder, a scripted model), and the test output shown is from a real run. Code that needs
  infrastructure the guides could not run here (Postgres, a GPU, a cloud account) is labeled as such.
- **Targets come from your measurements.** Non-functional requirements say how to set a target and how to
  check it, never a number copied from someone else's system (§13.1).
- **Results carry error bars.** Every evaluation reports 95% intervals and compares versions with paired
  tests, using `eval_stats.py` from Lab 1.4.
- **Resume descriptions have brackets.** Section 17 gives one-line, one-paragraph and two-minute
  descriptions in the format of §13.4, with brackets where your own measured values go.

---

## Choosing Projects

The roadmap builds P1, P2, P3, P5 and P7 inside the 26 weeks, starts the capstone in week 21, and leaves
P4 and P6 as electives for the extension. If you have less time, or a clear target role, choose by the
work the role centres on (§13.4 discusses the role families; the mapping is editorial judgment):

| If the role centres on… | Prioritize | Because |
|---|---|---|
| Building applications around models | P1, P3, P7, P8 | Retrieval, agents and production integration |
| Applied AI, product and evaluation | P2, P8, plus Chapter 12's labs | Measured improvements and release decisions |
| Model-side work | P5, P7, P8 | Fine-tuning, serving and inference cost |
| Document-heavy domains | P1, P6, P8 | Parsing, extraction and grounded answers |

Whatever you choose, finish fewer projects well rather than many halfway: a reviewer judges a portfolio
by its best repository, and a deep dive (§13.5) goes deep into one project, not wide across many.

---

## A Repository Template

Week 1 of the roadmap creates a template that every project starts from: a `uv` project with a lock
file, `pytest`, a CI workflow that runs the tests, a `.gitignore` that excludes `.env`, `results/` and
virtual environments, and a README with the sections of §13.3. Run `portfolio_check.py` (§13.3) on each
project before you pin it to your profile.
