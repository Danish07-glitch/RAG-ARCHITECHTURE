# SD06 — AI API Gateway

> **Difficulty:** Medium · **Time:** 45 minutes · **Chapters:** 11, 12 · **Roadmap:** week 23, again in
> week 26 · **Project:** [P7, AI API Gateway](../../Projects/P7_AI_API_Gateway.md) builds a single-host
> version of this design
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026.

## The Prompt

"Fifty product teams call several model providers directly, each with its own keys and retry logic. Design
an internal gateway that all of them will use instead."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| Traffic? | 30 million requests a day, peaking at three times the average; 60% stream |
| Which backends? | Two hosted providers and one self-hosted model cluster |
| What must teams change? | Only the base URL and the key: the gateway speaks an API their SDKs already use |
| Controls wanted? | Per-team keys, rate limits, monthly budgets, model allow-lists, spend reports |
| Resilience? | A provider incident must not take products down |
| Logging? | Metadata for every call; content only where a team opts in, with retention limits |
| Overhead budget? | Under 20 ms at the 95th percentile, excluding the model's own time |

## 2. Requirements

**Functional.** One OpenAI-compatible endpoint (chat completions, streaming, embeddings) and native
pass-through where needed; per-team keys mapped to policies; aliases ("fast", "smart") mapped to ordered
chains of targets; rate limits and budgets per key; fallback between targets; usage and spend per team,
alias and model; canary routing for new models.

**Non-functional.** Small added latency; availability higher than any single provider's; budgets never
exceeded by more than one request's estimate; provider keys never leave the gateway; horizontally scalable
and stateless apart from shared stores.

## 3. Estimates

- **Traffic.** 30 million ÷ 86,400 ≈ 350 requests per second on average, about 1,040 at peak. At about 8 s
  per request, roughly 8,300 requests are open at peak, mostly waiting on providers: asynchronous replicas
  handle that with modest CPU.
- **Spend under management.** If an average call of 1,500 input and 300 output tokens ran on Sonnet 5.5,
  it would cost \$0.006, and the month about \$5.4 million. Governing that spend, not proxying bytes, is
  the gateway's main job.
- **Ledger.** One row per call at about 300 bytes: 9 GB a day, 810 GB for 90 days. Writes arrive at the
  request rate, about 1,000 a second at peak.

## 4. Baseline Architecture

```mermaid
flowchart LR
    T["Team services<br/>(their own SDKs)"] --> LB["Load balancer"]
    LB --> GW["Gateway replicas<br/>(stateless, async)"]
    GW --> RL[("Redis:<br/>rate limits")]
    GW --> BG[("Postgres:<br/>budgets, ledger")]
    GW --> CF[("Config: keys (hashed),<br/>aliases, prices")]
    GW --> P1["Provider A"]
    GW --> P2["Provider B"]
    GW --> SH["Self-hosted<br/>model cluster"]
    GW -.-> OB[("Metrics, traces,<br/>spend reports")]
```

*Figure SD6.1 — Stateless gateway replicas authenticate each call, check limits and budgets in shared
stores, route the alias to a chain of targets, and record the real cost of whichever target served it.*

The request path, as in P7: hash the key and load its policy (cached in memory); take tokens from the
key's bucket; reserve the worst-case cost against the budget; call the alias's chain with timeouts, one
layer of retries, a circuit breaker per target and fallback; stream the response through; settle the real
cost from the provider's usage and log the call. If every target fails, release the reservation and return
503 with `Retry-After`.

## 5. Deep Dives

### Limits and budgets across replicas

Rate limits need a shared, atomic store: a token bucket in Redis updated by one Lua script per request; a
read-then-write from each replica admitted 50 of 50 requests at a limit of 20 in §11.10. Budgets need
exactness: reserve the worst case before the call with one conditional
`UPDATE ... WHERE remaining >= cost` (File 02, S10), and settle afterwards with the real cost, so
concurrent requests cannot overspend. At 1,000 reservations a second, one Postgres primary copes; batch
the ledger's call rows while keeping the reservation per request. Reconcile the ledger against provider
invoices monthly; the difference is the error in your price table.

### Routing and resilience

An alias names an ordered chain, such as "smart" → provider A's large model, then provider B's. Classify
failures (§11.12): rate limits, overload and timeouts are retried with full jitter within a deadline; "not
this provider" errors, such as a spend cap, fall back at once; invalid requests fail at once. One circuit
breaker per target, shared by every alias that uses it, so a failing provider is skipped instead of
costing a timeout on each request. Create provider clients with `max_retries=0`: layered retries sent 2.55
attempts per request in §11.12's outage. Read providers' rate-limit headers and slow down before they
refuse. Every response says which target served it, and the ledger records it.

### Streaming pass-through and normalization

Proxy server-sent events chunk by chunk, with buffering and compression off, and heartbeats through idle
timeouts. When a client disconnects, cancel the upstream call. Usage arrives at the end of a stream, so
settle in a `finally` block, including on errors and disconnects, which providers still bill. Normalize
usage at the edge: OpenAI's prompt tokens include cache reads and Anthropic's input tokens do not, so the
ledger stores uncached input, cache reads, cache writes and output separately, priced from a versioned
table (§11.3, §11.18).

### Change management for models

Teams call aliases, so the platform team can move "fast" to a new model without client changes, which also
means the gateway must make such changes safe. Route a small share of an alias's traffic to the candidate
(a canary) or mirror requests to it without returning its answers (shadow traffic), record the served
model for every call, and let teams run their evaluation sets through the candidate alias before the
switch. A switch is a configuration change with an owner, a date and a rollback.

## 6. Evaluation

The gateway's own quality is operational: added latency (p50 and p95 against direct calls), availability
during injected provider failures, fallback rate, budget accuracy (largest overshoot, and ledger against
invoice), and refusals by reason. The quality of answers belongs to each team's evaluation, which the
gateway supports through aliases for candidates, shadow traffic and per-call records of the served model
and prompt metadata.

## 7. Operations

| Failure | Mitigation |
|---|---|
| A provider is down | Breaker opens; chain falls back; alert with the fallback rate |
| Redis is down | Fail open with a local per-replica limit and an alert (§11.10) |
| Postgres is down | Budgets cannot be reserved: fail closed for budgeted keys, or allow a small local allowance, decided in advance |
| A leaked team key | Revoke its hash; damage bounded by that key's rate and budget |
| A team's loop burns its budget | Budget alerts at 50%, 80% and 100%; hard stop at 100% |
| Price change | Versioned price table; costs recomputed from stored token counts |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| API shape | OpenAI-compatible, plus native pass-through | A new internal API | Teams keep their SDKs; native features stay reachable |
| Build or adopt | Adopt an open-source proxy if it meets the controls; otherwise build | Always build | Budgets, ledger accuracy and per-tenant policies decide |
| Response caching | Opt-in per alias, exact match, scoped by team | On by default | A near miss can be a wrong answer (§11.6) |
| Content logging | Off by default, opt-in with retention | Log everything | Personal data and secrets in prompts |
| Where retries live | In the gateway only | In each team's code too | Layered retries multiply load during outages |

## 9. Follow-up Questions

- *A team needs a provider feature the compatible API lacks.* (Native pass-through routes for that
  provider, still authenticated, limited and metered.)
- *How do you keep the gateway from becoming the outage?* (Stateless replicas across zones, shared stores
  with failure modes decided in advance, and a tested bypass procedure for emergencies.)
- *How do you attribute cost to features, not just teams?* (A required metadata header for feature and
  prompt version, recorded in the ledger.)
- *Should the gateway add guardrails?* (Shared, opt-in checks such as PII redaction are reasonable;
  product-specific safety belongs to the product, which knows its context.)
- *How do you add self-hosted models?* (As another target type with its own health checks and capacity
  signals, behind the same aliases; see SD10.)

## 10. What a Strong Answer Includes

- Atomic limits and budgets across replicas, with reservation and settlement.
- Failure classification, breakers per target, retries in one layer.
- Streaming pass-through with cancellation and usage settled on every path.
- Normalized usage and a versioned price table.
- Aliases as a change-management tool, with canaries and shadow traffic.

**Go deeper:** §11.3, §11.6, §11.10, §11.12, §11.17, §11.18 · [Chapter
11](../../11_Production_GenAI_Engineering.md), Q20 · [File
02](../02_Backend_Distributed_Systems_and_SQL.md), S10 · Project P7.
