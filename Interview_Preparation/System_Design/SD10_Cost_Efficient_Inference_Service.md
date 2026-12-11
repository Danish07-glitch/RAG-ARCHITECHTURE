# SD10 — Cost-Efficient Multi-Model Inference Service

> **Difficulty:** Hard · **Time:** 60 minutes · **Chapters:** 3, 8, 11, 12 · **Roadmap:** week 25, again
> in week 26
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026. No GPU
> price is assumed: self-hosting is compared through its break-even price.

## The Prompt

"The company sends 50 million requests a month to one large hosted model and spends about \$450,000 a
month doing it. Design an inference service that uses several models, hosted and self-hosted, and cuts the
cost per task without lowering quality."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| Traffic? | 50 million requests a month from 12 features; 3,000 input tokens (2,000 of them a static prefix) and 300 output on average |
| Today? | Every request on Sonnet 5.5, no prompt caching: \$0.009 a request |
| Mix of work? | 40% classification and extraction, 35% answers over retrieved documents, 20% multi-step work, 5% that can wait hours |
| Quality bar? | Every feature has an evaluation set and a metric; none may fall below its non-inferiority margin |
| Latency? | Interactive targets unchanged |
| Data? | Two features may not send data to outside providers by contract |
| Team? | A platform team of five; GPUs available in the company's cloud region |

## 2. Requirements

**Functional.** Serve hosted models of several sizes and self-hosted open models, including fine-tuned
adapters; route each request by a per-feature policy; cascade from cheaper to stronger models; a lane for
work that can wait; caching; a cost ledger per feature and per route; evaluation evidence behind every
routing decision.

**Non-functional.** Quality held per feature, measured; cost per task visible and attributed; data
restrictions enforced by the router, not by convention; self-hosted capacity used efficiently; interactive
latency unchanged.

## 3. Estimates

The levers, applied one after another to the stated traffic:

| Step | Cost per month | Change | Assumption |
|---|---|---|---|
| Today: Sonnet 5.5, no caching | \$450,000 | — | \$0.009 a request |
| Cache the 2,000-token static prefix | \$284,000 | −37% | 90% cache hits; reads 0.05×, writes 1.25× input price |
| Route the 40% of classification and extraction to Haiku 5.5 | \$176,000 | −38% | Same token counts; quality checked per feature |
| Send the 5% that can wait to the Batch API | \$169,000 | −4% | Half price, applied to the Sonnet share |

That is 62% below today's bill, from two levers mostly, and neither is free: caching needs prompts with
the static part first, and routing needs evaluation per feature. The arithmetic assumes equal token counts
across models; tokenizers differ, so compare measured cost per task (§11.17).

**Self-hosting the routed share.** On Haiku 5.5, the 20 million routed requests cost \$5,680 a month. They
carry about 2,300 output and 23,000 input tokens a second on average. A self-hosted model beats that only
if N always-on GPUs that handle the load cost less: below \$7.78 an hour for one GPU, \$3.89 for two,
\$1.95 for four, before engineering time. Against a small hosted model, self-hosting rarely wins on price
alone; it wins on data control, on a fine-tuned model that is better at the task, or against large-model
prices. For a 7B model such as Qwen2.5-7B, the KV cache takes 57,344 bytes per token, so about 33 requests
of 3,300 tokens fit at once on an L4 and about 300 on an H100 (§12.16's arithmetic).

## 4. Baseline Architecture

```mermaid
flowchart LR
    F["Features"] --> GW["Gateway<br/>(auth, limits, ledger)"]
    GW --> R["Router<br/>(policy per feature,<br/>cascades, data rules)"]
    R --> HL["Hosted<br/>large model"]
    R --> HS["Hosted<br/>small model"]
    R --> SP["Self-hosted pool<br/>base model + adapters<br/>(continuous batching)"]
    R --> BQ["Batch lane<br/>(provider batch APIs,<br/>idle self-hosted GPUs)"]
    R -.-> AC[("Answer cache<br/>(opt-in)")]
    GW -.-> LG[("Cost ledger and<br/>quality per route")]
```

*Figure SD10.1 — A router behind the gateway sends each feature's requests to the cheapest route that
its evaluation supports, with cascades for uncertain cases and a lane for work that can wait.*

## 5. Deep Dives

### Measure, then cut waste

Start from the ledger, not from a model choice: cost per task per feature, with retries, escalations and
follow-up calls included (§11.17). Waste comes first because cutting it changes no answers: retries that
multiply calls, `max_tokens` far above real output lengths, tool definitions a step never uses, duplicate
calls for the same input, and evaluation jobs run at interactive prices. Then the levers that keep answers
the same: put static instructions, tool definitions and examples first and cache them (§11.6); move
waitable work to batch interfaces (§11.5). Track the cached share of input tokens, since a prompt edit
that moves a variable field to the front silently turns hits into writes.

### Routing and cascades

Routing is a per-feature policy backed by evaluation: for each feature, run its evaluation set on the
candidates (a small hosted model, a fine-tuned open model, the large model) and pick the cheapest that
passes non-inferiority (§12.9). Then cascade where tasks vary in difficulty: send requests to the small
model and escalate to the large one when the output fails validation or a check flags it. A cascade's cost
per task includes the escalated requests, which pay twice and wait longer, so the escalation rate belongs
on the dashboard. Learned routers that predict which model a request needs exist, but they need labeled
data per feature; start with static policies and revisit. The router also enforces data rules: the two
restricted features route only to self-hosted models, whatever the cost.

### The self-hosted pool

Cost per token on a GPU is its hourly price divided by the tokens it produces in an hour at the
utilization actually achieved (§12.16), so utilization is the design goal. One base model with many LoRA
adapters serves several features from one pool, the adapter chosen from the authenticated feature, never
from the request (§11.11). Continuous batching keeps batches full; `max_model_len` set to real needs
leaves more KV cache for concurrency; quantized weights read fewer bytes per token and leave more memory,
after re-running the evaluation on the quantized model (§3.10, §8.14). Fill idle capacity at night with
batch work (evaluations, backfills, re-processing), and scale on queue length rather than GPU utilization.
Pin the engine version and model revision together, since either can change outputs.

### Smaller models of your own

When one high-volume task dominates, distil it: fine-tune a small model on a large model's outputs for
that task, and serve it in the pool (§8.9). The fine-tuning cost is paid once, the savings every month,
and the quality is checked on the same evaluation set as the route it replaces.

## 6. Evaluation

Every route change passes the feature's gate: non-inferiority against the current route on its golden set,
with slices (§12.9), and cascades evaluated end to end, escalation included. Then shadow traffic, a
canary, and online quality signals per route, compared with the route it replaced. Report cost per
successful task, not cost per token, beside the feature's quality metric, so a cheaper route that fails
more often is visible as more expensive.

## 7. Operations

| Failure | Mitigation |
|---|---|
| Quality drifts on a cheap route | Sampled online judging per route; return the feature to its previous route |
| Self-hosted pool overloaded | Spill to hosted models, except for restricted features, which queue or degrade |
| GPU capacity unavailable | Reserved capacity for the base load; hosted fallback where data allows |
| Provider price change | Versioned price table; re-run the cost model on the ledger |
| Cache hit rate falls after a prompt change | Alert on the cached share of input tokens; prompt review |
| Engine or model upgrade | Pinned versions; gate before rollout |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Routing | Static policy per feature, backed by evaluation | Learned per-request router | No labels needed; easy to audit; revisit later |
| Cascade | For tasks of varied difficulty | Large model directly | Saves when escalation is rare; costs latency when it is not |
| Self-hosting | For restricted data, fine-tuned wins and steady volume | For everything | Break-even depends on utilization |
| Precision | Quantized where evaluation allows | Full precision everywhere | More concurrency per GPU |
| Answer cache | Opt-in, exact match per feature | Semantic cache by default | A near match can be the wrong answer (§11.6) |

## 9. Follow-up Questions

- *How do you choose the cascade threshold?* (On the evaluation set: plot quality and cost per task for
  each threshold and pick the cheapest that passes non-inferiority.)
- *Would you use spot instances?* (For the batch lane, which can be interrupted and resumed; not for
  interactive traffic.)
- *Reasoning models?* (Thinking tokens are billed as output; set effort or thinking budgets per feature,
  measured like any other lever.)
- *A cheaper route passed the gate, but complaints rose.* (The evaluation set missed a slice; add the
  failures as items and return the route until it passes the larger set.)
- *How do you plan GPU capacity?* (Load-test with your own length distribution; choose the operating point
  from throughput against latency percentiles (§11.11).)

## 10. What a Strong Answer Includes

- A ledger-based estimate of each lever, applied in order.
- Waste and caching before any change of model.
- Routing and cascades backed by per-feature evaluation, with cost per successful task.
- Self-hosting decided by utilization and break-even price, plus data rules.
- Continuous batching, adapters and quantization in the self-hosted pool, each re-evaluated.

**Go deeper:** §3.9–§3.11, §8.9, §8.14, §11.6, §11.11, §11.17, §12.9, §12.16 · [File
07](../07_Production_Troubleshooting_Cost_and_Latency.md), Q104, Q105, Q115–Q117.
