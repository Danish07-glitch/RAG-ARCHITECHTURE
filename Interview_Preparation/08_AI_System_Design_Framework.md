# Interview Preparation 08 — The AI System Design Framework

> **A method for AI system design interviews, and ten exercises (SD01–SD10)** · Builds on Chapters 6, 9,
> 11 and 12 · Roadmap weeks 11, 13, 19, 25 and 26 · Each exercise is a complete worked answer in
> [System_Design/](System_Design/)
>
> The exercises are representative of the design questions asked in GenAI engineering interviews. None
> is attributed to a company. Estimates are arithmetic on stated assumptions, shown step by step; prices
> are those checked for §11.17 on 7 December 2026 and will change, so recompute them before you rely on
> them.

**How to use this file.** Read the framework once, closely. Then, for each exercise, set a timer for 45
minutes, answer the prompt on paper or a whiteboard using the framework, and only then read the worked
answer. Compare structure first (did you clarify, estimate, evaluate?), then content. Do each exercise
twice: once when its week comes up in the roadmap and once in week 26.

---

## What the Interviewer Is Testing

A system design round asks you to design something too large to finish in the time, on purpose. The
interviewer watches how you make decisions under ambiguity: which questions you ask, which numbers you
compute, what you build first and why, and how you would know it works. For AI systems, three things are
tested on top of ordinary system design:

1. **Whether you treat the model as an unreliable dependency.** It is slow, metered, non-deterministic,
   rate-limited, sometimes wrong and sometimes down. Designs that call it like a database lookup fail.
2. **Whether you can measure quality.** An AI design without an evaluation plan is unfinished: there is
   no way to choose between options or to ship changes safely.
3. **Whether you choose the simplest architecture that meets the requirements.** A workflow before an
   agent, basic RAG before graph RAG, a prompt before fine-tuning, and each addition justified by a
   failure it fixes and priced in latency and cost (§6.22).

### Common interviewer expectations

| Area | A weak answer | A strong answer |
|---|---|---|
| Requirements | Starts drawing boxes at once | Asks about users, tasks, scale, latency, cost, data and risk, then states assumptions |
| Estimates | None, or numbers without units | Requests per second, tokens per request, cost per day, storage, with the arithmetic shown |
| Architecture | Every component at once, or a single "LLM" box | A baseline first, then additions, each tied to a requirement |
| Model layer | "Use the best model" | Model choice per step, routing, caching, fallback, and how the prompt is versioned |
| Evaluation | "We would test it" | A golden set, metrics per failure type, a release gate, online monitoring |
| Operations | Happy path only | Timeouts, retries, rate limits, tenant isolation, injection, cost limits, observability |
| Trade-offs | One option presented as the answer | Two or three options, the deciding factor, and what would change the decision |
| Communication | Long monologue | Checks in with the interviewer, keeps time, summarizes decisions |

---

## The Framework

Seven steps, in this order. In a 45-minute round, spend roughly the time shown; in a 60-minute round, give
the extra time to deep dives.

```mermaid
flowchart LR
    A["1. Clarify<br/>(5 min)"] --> B["2. Estimate<br/>(5 min)"] --> C["3. Baseline<br/>(10 min)"]
    C --> D["4. Deep dives<br/>(15 min)"] --> E["5. Evaluate<br/>(5 min)"] --> F["6. Operate<br/>(3 min)"]
    F --> G["7. Evolve and<br/>summarize (2 min)"]
    E -. "results drive the next change" .-> D
```

*Figure I8.1 — The seven steps of an AI system design answer, with time for a 45-minute round.
Evaluation feeds back into the design: each later change should be justified by a measured failure.*

### 1. Clarify

Ask until you can state the problem in two sentences, then state your assumptions aloud and write them
down. The questions that change AI designs most:

| Question | Why it changes the design |
|---|---|
| Who are the users, and what do they do with the answer? | A support agent who checks the answer tolerates more error than a customer who acts on it |
| What are the inputs and outputs? Text, documents, voice, structured actions? | Decides parsing, modalities, latency budget and whether actions need approval |
| How good must it be, and how is "good" judged? | Sets the evaluation and the release bar; "never wrong about refunds" is a different system from "helpful" |
| How much traffic, and how spiky? | Sets capacity, rate limits, cost and whether self-hosting pays |
| Latency: interactive, near-real-time or batch? | Streaming, model size, caching, queues |
| Where does knowledge live, how fast does it change, who may see what? | RAG versus fine-tuning, ingestion freshness, permission filtering |
| What may the system do on its own? | Tools, approvals, the agent-or-workflow decision |
| Constraints: budget, data residency, compliance, existing stack? | Hosted API or self-hosted, cloud region, logging policy |

### 2. Estimate

Compute a handful of numbers, out loud, with units. They decide architecture: whether a cache matters,
whether a GPU fleet pays, whether a batch job finishes overnight.

| Quantity | Formula | Example |
|---|---|---|
| Average requests per second | daily requests ÷ 86,400 | 2,000,000 a day ≈ 23 per second |
| Peak | average × peak factor (often 2–5) | 23 × 3 ≈ 70 per second |
| Requests in flight | arrival rate × time per request (Little's law) | 70 per second × 8 s = 560 open requests |
| Tokens per day | requests × (input + output tokens) | 2M × 4,000 = 8 billion |
| Cost per request | input tokens × input price + output tokens × output price | 3,500 × \$2/M + 500 × \$10/M = \$0.012 |
| Cost per month | requests per month × cost per request, minus caching and routing savings | 60M × \$0.012 ≈ \$720,000 before optimization |
| Embedding storage | chunks × dimensions × bytes per value | 10M × 768 × 4 B ≈ 31 GB, before index overhead |
| KV cache per token | 2 × layers × KV heads × head dimension × bytes | 128 KiB for Llama 3.1 8B in 16-bit (§11.11) |
| Model weights | parameters × bytes per parameter | 70B × 2 B = 140 GB in 16-bit; about 35 GB in 4-bit |

The prices in the example are Claude Sonnet 5.5's as checked for §11.17 (\$2 per million input tokens,
\$10 per million output tokens). Cost per month at this scale is the number that most often changes a
design: it is why prompt caching, routing to a smaller model and answer caching appear in almost every
exercise. §11.17's cost model applies those levers one after another to a million requests a month and
cuts the bill by 82%.

### 3. Baseline

Draw the simplest design that could meet the requirements, end to end, and say how you would evaluate it.
For a question-answering system, that is basic RAG: hybrid retrieval, a grounded prompt with citations,
one model call. For a task with known steps, a workflow; an agent only where the steps depend on what
earlier steps find (§9.1). Name the request path: authenticate, validate, rate-limit, check the cache,
call the model with timeouts and a fallback, validate the output, record usage (§11.1).

### 4. Deep dives

The interviewer will pick, or let you pick, two or three components to go deep on. Choose the ones where
the requirements are hardest, and for each, explain the mechanism, the failure it prevents, and its cost.
Good candidates in AI designs: ingestion and permissions, retrieval quality, the agent loop and its
limits, durable execution and approvals, the model gateway (routing, caching, fallback), streaming, and
tenant isolation.

### 5. Evaluate

Every exercise needs the same four parts, scaled to the problem:

- **A golden set** built from real or realistic inputs, sliced by the cases that matter, sized for the
  smallest difference you need to detect (§12.3).
- **Metrics per failure type**: retrieval recall, faithfulness, answer correctness, refusal behavior, tool
  choice, task success, latency and cost (§12.4, §6.14, §9.14).
- **A release gate** that compares a candidate with production on the same items, with a paired test and
  per-slice rules (§12.9).
- **Online monitoring**: sampled judged quality, user signals, drift, and cost per successful task
  (§12.17, §11.18).

### 6. Operate

Cover reliability (timeouts, retries in one layer, breakers, fallbacks), security (identity from the
session, tenant isolation, injection, output handling, secrets), cost controls (budgets per tenant and
feature, caching, routing) and observability (one record per model call, traces, alerts on symptoms). A
table of failure modes and mitigations is an efficient way to show this.

### 7. Evolve and summarize

Close with what you would build in which order, what you would measure first, and which assumption, if
wrong, would change the design most. "If the corpus turns out to need multi-document answers, I would add
multi-hop retrieval, measured against this baseline" shows the habit interviewers look for.

---

## Decisions That Recur

| Decision | Options | Deciding factor | See |
|---|---|---|---|
| Where knowledge comes from | Prompt, RAG, fine-tuning, long context | Facts that change or need citing: RAG. Behavior or format: fine-tuning. Small, stable corpus: long context | §6.21, §8.15 |
| Workflow or agent | Fixed steps, a router, a bounded tool loop, a free agent | Whether you can write the steps down for nearly every input | §9.1 |
| Hosted API or self-hosted model | Provider API, cloud platform, own GPUs | Volume, latency, data residency, team skills; self-hosting pays only at steady high volume | §11.11, §12.16 |
| One model or several | Single model, routing, cascade, distilled small model | Cost per successful task measured per request type | §11.17, §8.9 |
| Single agent or multi-agent | One agent with good tools, supervisor with specialists | Independent sub-tasks that need separate contexts | §9.12 |
| Synchronous, streaming or job | Request and response, SSE, background job | How long the work takes and whether a person watches | §11.4, §11.5 |
| Which caches | Exact, semantic, provider prompt cache, prefix cache | Whether a near miss would be a wrong answer; how long and static the prompt prefix is | §11.6 |
| Guardrails inline or offline | Blocking checks, asynchronous sampling | The cost of one bad output against the latency of checking | §11.16, §12.8 |
| Human in the loop | None, review on sample, approval before action | Reversibility, value and blast radius of the action | §9.13 |

---

## Mistakes That Sink Answers

1. **No numbers.** Without request rates and tokens per request, nothing about cost, caching or capacity
   can be decided.
2. **An agent for a workflow.** If the steps are known, a model in control only adds cost and new
   failures (§9.1).
3. **No evaluation plan**, or "we would use an LLM judge" without saying how the judge is validated.
4. **Permissions as an afterthought.** In enterprise designs, filtering by permission before ranking is a
   requirement, not a feature (§6.10).
5. **The happy path only.** No timeouts, retries, rate limits or fallback for a dependency that fails
   routinely (§11.12).
6. **Trusting model output.** Executing it, rendering it unescaped, or letting retrieved text choose
   tools and recipients (§9.16, §11.16).
7. **Overbuilding.** Graph RAG, multi-agent orchestration and fine-tuning in the first diagram, with no
   failure that requires them.

---

## The Exercises

| Exercise | System | Roadmap week | Main chapters | Capstone variant |
|---|---|---|---|---|
| [SD01](System_Design/SD01_Enterprise_RAG_Platform.md) | Enterprise RAG platform with permissions and citations | 11 | 6, 11 | A: policy and guidance assistant |
| [SD02](System_Design/SD02_AI_Powered_Search_Engine.md) | AI-powered search engine | 13 | 5, 6 | |
| [SD03](System_Design/SD03_Multi_Agent_Workflow_Platform.md) | Multi-agent workflow platform, with an analytics workflow | 19 | 9 | C: analytics assistant |
| [SD04](System_Design/SD04_ChatGPT_Like_Application.md) | ChatGPT-like application | 22 | 11 | |
| [SD05](System_Design/SD05_Multi_Tenant_AI_Assistant.md) | Multi-tenant support copilot | 23 | 9, 11 | B: support copilot |
| [SD06](System_Design/SD06_AI_API_Gateway.md) | AI API gateway | 23 | 11 (and P7) | |
| [SD07](System_Design/SD07_Document_Processing_System.md) | Scalable document processing system | 21 | 6, 10 | |
| [SD08](System_Design/SD08_Realtime_Conversational_AI.md) | Real-time conversational AI service (voice) | 21 | 10, 11 | |
| [SD09](System_Design/SD09_LLM_Evaluation_Platform.md) | LLM evaluation platform | 24 | 12 | |
| [SD10](System_Design/SD10_Cost_Efficient_Inference_Service.md) | Cost-efficient multi-model inference service | 25 | 8, 11, 12 | |

In week 25, do the exercise that matches your capstone variant (§13.1) as a rehearsal for describing your
own design; in week 26, do the rest again as timed practice.

Every exercise follows the framework's order: the prompt, clarifying questions with the assumptions used,
requirements, estimates, a baseline architecture, deep dives, evaluation, operations, trade-offs,
follow-up questions with short answers, and what a strong answer includes.
