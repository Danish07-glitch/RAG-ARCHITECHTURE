# Interview Preparation 07 — Production, Troubleshooting, Cost and Latency

> **Questions Q96–Q120** · Chapter 11 (with §9.16 and §12.17) · Roadmap weeks 22–23 · Difficulty:
> *(Easy)*, *(Medium)*, *(Hard)*
>
> These are representative questions of the kind asked in GenAI engineering interviews. None is
> attributed to a company. The numbers in the answers come from the course's own runs, with fake models,
> simulations and a laptop CPU, with the section that produced them. The directions carry over to real
> systems; the absolute values do not.

**How to use this file.** Answer each question aloud in 60 to 90 seconds before reading the model answer.
Then answer the follow-up. Troubleshooting questions reward an order of investigation: say what you would
look at first, what each observation would rule in or out, and what you would change. **Go deeper** points
to the section and chapter question with the full explanation.

---

## Services, Streaming, Caching and Limits (Q96–Q105)

**Q96. Your FastAPI endpoint answers one user quickly and collapses at fifty concurrent users. What do you
suspect?** *(Medium)*

A blocking call inside `async def`, such as a synchronous SDK client or `requests`. It freezes the event
loop, so every request on that worker waits. In §11.3's load test, `async def` with an async client served
200 concurrent requests in 0.54 s; `def` endpoints ran in waves of 40, the size of the thread pool;
`asyncio.to_thread` ran in waves of 16; and the endpoint with a blocking call served one request at a
time, so 50 took 25 s. Confirm with event-loop lag or a profiler such as py-spy, then switch to the async
client or move the call off the loop.

- *Follow-up:* How many requests will be in flight at 20 per second? (Little's law: arrival rate times
  time per request, so 20 per second at 8 s each keeps 160 open, which sizes connection pools and limits.)
- **Go deeper:** §11.3 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q2.

**Q97. A client says the streamed answer arrives all at once at the end. What is wrong?** *(Easy)*

Something between the model and the browser is buffering. Check the proxy (nginx buffers responses unless
told otherwise, for example with `X-Accel-Buffering: no`), compression (gzip collects output before
sending it), and the server code (each event must be flushed). Streaming exists to change when the user
sees text: in §11.4 the first text appeared after 0.41 s instead of 2.18 s, while the whole answer took
slightly longer, 2.48 s. Also send heartbeats, so that idle timeouts in proxies and load balancers do not
cut the stream during a long wait for the first token or a tool call.

- *Follow-up:* SSE or WebSockets? (SSE for a reply streamed to a client; WebSockets only when the client
  must send while the server streams, as in voice.)
- **Go deeper:** §11.4 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q3.

**Q98. A user closes the tab halfway through an answer. What should happen, and how do you make sure it
does?** *(Medium)*

Generation should stop, because a provider bills every token generated. Generate inside the response's own
generator, so that the server stops pulling tokens when the client disconnects. In §11.4, when the client
left after five tokens, the pulling stream had generated five, while a producer running detached from the
response generated all 60. Record usage in a `finally` block so that cancelled streams are billed and
logged too, and end every completed stream with a `done` or `error` event, so clients can tell a finished
answer from a broken one.

- *Follow-up:* Why log usage on errors and disconnects? (Those calls are billed; a ledger that records
  only successes undercounts cost.)
- **Go deeper:** §11.1, §11.4 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q3.

**Q99. Why should a streaming endpoint wait for the first token before sending its response headers?**
*(Medium)*

Because after the headers go out with status 200, an error can no longer change the status. If the service
waits for the first event, a failure before it, such as a rate limit, a timeout or a rejected request,
still becomes a proper HTTP status with a problem-details body that the client can act on. After the first
event, a failure can only be reported inside the stream as `event: error`. Clients must therefore treat a
stream that ends without `done` as failed.

- *Follow-up:* Which status for a request the provider rejects as invalid? (502: the fault is in the
  service's request to the provider, not in anything the client can change; log the provider's message,
  return the request ID.)
- **Go deeper:** §11.4, §11.13 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q13.

**Q100. Which caches can change an answer, and how do you keep them safe?** *(Medium)*

Response caches, exact and semantic, return a stored answer instead of calling the model, so they can
serve a wrong or someone else's answer. Provider prompt caching and self-hosted prefix caching only reuse
computation, so the output does not change. Key response caches by everything that changes the answer
(model, prompt version, messages, `max_tokens`), scope them by tenant and permission set, store only
complete answers, and invalidate with a generation counter. Measure the trade-off: on QQP a semantic cache
at similarity 0.90 served 58% of duplicates at 75.8% precision, and exact caching hit 0.1%.

- *Follow-up:* Then why use exact caching? (Its hits come from repeated requests, such as retries, reloads
  and identical batch items, and it is always correct.)
- **Go deeper:** §11.6 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q5.

**Q101. How do you make provider prompt caching pay off?** *(Easy)*

Put static content first and variable content last, so that consecutive requests share the longest
possible prefix: system prompt, tool definitions and fixed documents, then the conversation. Check it in
the usage block, whose cache-read tokens show whether the cache was hit. The arithmetic favors caching: a
write costs 1.25 times the input price and a read 0.05 times, so one reuse within the cache's lifetime
pays for the write. In the §11.17 cost model, caching the static prefix cut the bill by 34% with no change
in answers. A self-hosted prefix cache did the same for latency: time to first token fell from 6.0 s to
0.69 s, with identical output.

- *Follow-up:* A prompt change dropped cache reads to zero. Why? (Something variable, such as a timestamp
  or user name, moved into the prefix, so no two requests share it.)
- **Go deeper:** §11.6, §11.17 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q5.

**Q102. A worker crashed and restarted, and a customer received the same summary email twice. Explain and
fix it.** *(Medium)*

Queues deliver at least once: a job whose worker dies before acknowledging it is delivered again, and its
side effects repeat. In §11.5 a crashed worker's batch sent 11 emails for 10 jobs. The fix is an
idempotency key derived from the job, such as `summary-email:{job_id}`, never from the attempt, checked by
the email step before sending; with the key, 10 emails went out. In Celery, also acknowledge late,
prefetch one task, set time limits, and keep the visibility timeout longer than the longest job.

- *Follow-up:* Why not derive the key from the attempt? (Every retry is a new attempt, so each would get a
  new key and send again.)
- **Go deeper:** §11.5 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q4 and Q7.

**Q103. Design rate limiting for an LLM API that runs on ten replicas.** *(Medium)*

Use a token bucket in a shared store, updated atomically, for requests and for tokens, per tenant and key,
with a monthly spend limit above it and the provider's own limits below. Atomicity matters: a
check-then-set counter admitted 50 of 50 simultaneous requests at a limit of 20, while the Lua token
bucket in Redis admitted exactly 20. Reserve the prompt plus `max_tokens` when a request starts and settle
with the real usage at the end; settling admitted 17 requests instead of 13 on the same budget. Compute
`Retry-After` from the bucket.

- *Follow-up:* Redis goes down. Fail open or closed? (Usually open with a local per-replica limit and an
  alert: closed turns a Redis outage into a full outage.)
- **Go deeper:** §11.10 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q8.

**Q104. How do you autoscale an LLM service?** *(Medium)*

On requests in flight or queue depth, not CPU: a replica holding 200 open streams is busy while its CPU is
idle. Grace periods and load-balancer deregistration delays must exceed the longest allowed answer, or
deployments cut streams. Remember that provider rate limits are the real capacity; more replicas do not
raise them. For self-hosted GPU replicas, which start slowly, keep headroom and warm replicas for
interactive traffic, and scale on leading signals such as queue length and KV-cache utilization.

- *Follow-up:* Self-hosted replicas keep prefix caches. How do you route? (Prefer the replica that has the
  prefix unless it is full: pure affinity drove a 374 s 95th-percentile time to first token in the §11.9
  simulation, while "affinity unless full" kept 64% cache hits with a 0.65 s tail.)
- **Go deeper:** §11.9 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q1; [Chapter
  12](../12_LLMOps_Evaluation_and_Deployment.md), Q12.

**Q105. Why does continuous batching beat static batching, and what limits the batch size?** *(Medium)*

Static batching holds every slot until the longest sequence in the batch finishes. Continuous batching
admits and retires sequences at every decoding step, so slots never sit idle. In §11.11's simulation,
static batching saturated at 7.0 tokens per second and continuous batching at 11.4, and at light load the
95th-percentile time to first token fell from 26 s to 1.5 s. The batch is limited by KV-cache memory:
bytes per token are $2 \times$ layers $\times$ KV heads $\times$ head dimension $\times$ bytes per value,
128 KiB for Llama 3.1 8B in 16-bit precision, about 1 GB for one 8,000-token sequence.

- *Follow-up:* What do you watch instead of GPU utilization? (Output tokens per second per GPU, batch
  size, queue length, KV-cache utilization, and time to first token and per output token.)
- **Go deeper:** §11.11 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q9 and Q10.

---

## Reliability, Security, Cost and Observability (Q106–Q120)

**Q106. The provider returns overload errors for ten minutes. Walk through what your service does.**
*(Hard)*

Classify each failure first. "Not now" (429, 529, 503, timeouts) is retried with exponential backoff and
full jitter, in one layer, under a retry budget and within the request's deadline. "Not this provider"
(spend cap, rejected key) falls back at once. "Not this request" (400) fails at once. A circuit breaker
stops calling the provider once the failure rate crosses a threshold, and a tested fallback route answers.
In §11.12's simulated outage, full jitter lowered the retry burst from 712 to 464 attempts per second, and
a 10% retry budget held load at 1.02 attempts per request. Retries alone rescued at most 17% of requests
that arrived during the outage; breaker plus fallback answered 99.6% of all requests.

- *Follow-up:* How do you know the fallback works? (Send it real traffic regularly, a small share or
  scheduled drills; an untested fallback fails when it is needed.)
- **Go deeper:** §11.12 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q11 and Q12.

**Q107. Which timeouts do you set on a model call, and where do retries belong?** *(Medium)*

Three, on purpose: a connect timeout, a per-attempt timeout above the 99th percentile of successful calls,
and a deadline for the whole request, which every retry must respect. Retries belong in exactly one layer.
When an SDK retrying three times sits inside application code retrying three times, attempts multiply: in
§11.12 the layered setup sent 2.55 attempts per request during the outage. Create SDK clients with
`max_retries=0` and retry in your own code, where the budget and deadline live.

- *Follow-up:* When is hedging worth it? (Only for short, latency-critical calls, sent to a different
  route; hedging a long generation doubles its cost.)
- **Go deeper:** §11.3, §11.12 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q11.

**Q108. Your service returns 200, but users see answers that stop mid-sentence. What happened?** *(Easy)*

The model hit `max_tokens`: the response finished with a length stop reason instead of a normal end, and
the service passed it on as success. A 200 says the service worked, not that the answer is right. Check
`finish_reason` (or `stop_reason`) on every call, decide per feature whether to continue, retry with a
larger limit or tell the user, never cache a reply that did not finish normally, and count truncations and
refusals per prompt version so that a prompt change that lengthens answers shows up on a dashboard.

- *Follow-up:* Why per prompt version? (A new version that asks for more detail can double output length;
  the truncation rate is the first signal.)
- **Go deeper:** §11.13 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q13.

**Q109. Map provider failures to the statuses your API returns.** *(Medium)*

Map them by what the client can do. Retryable failures (rate limits, overload, timeouts, every route down)
become 503 with a computed `Retry-After`. A request the provider rejects as invalid becomes 502: the fault
is in the service's request, and retrying will not help. A quota exhausted at the provider is also 503 for
the client, who can do nothing about it, and is logged for an operator, who can. Every error is an RFC
9457 problem-details body with a request ID, and provider error messages stay in the logs, never in the
response.

- *Follow-up:* Why not pass the provider's message through? (It can leak internal details such as model
  names, limits and prompt fragments, and clients start parsing text that you do not control.)
- **Go deeper:** §11.2, §11.13 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q13.

**Q110. When a dependency fails, should the service fail open or fail closed?** *(Medium)*

It depends on what the component does, and the choice should be written down per component before the
outage. Components that only make answers cheaper, faster or slightly better fail open: a cache, a
reranker, a tracing exporter, and usually the rate limiter, with a local fallback limit. Components that
make answers safe or correct fail closed: authentication, authorization, input and output guards, PII
redaction, and retrieval for grounded answers, since without sources the model guesses. Usage-ledger
writes are queued and retried, never dropped.

- *Follow-up:* How do you shed load before it becomes latency? (Reject excess requests at the door with
  pure ASGI middleware; `BaseHTTPMiddleware` released a streaming request's slot at its first byte and let
  two streams through a limit of one.)
- **Go deeper:** §11.13 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q12.

**Q111. How do you keep tenants isolated in a multi-tenant LLM product?** *(Hard)*

Take the tenant and user only from a verified credential, never from the body, a header or the prompt, and
enforce isolation in every layer. In the database, PostgreSQL row-level security with the tenant set per
transaction, `FORCE ROW LEVEL SECURITY` and an application role without `BYPASSRLS`. In retrieval, filter
by permission before ranking. In caches, key by tenant and permission set. Rate limits, prompts, LoRA
adapters, logs and even provider accounts are scoped per tenant too. The model never decides permissions.
Test it the way an attacker would: requests that name another tenant's IDs.

- *Follow-up:* Why filter before ranking rather than after? (Filtering after can return an empty or short
  list, and the ranked list itself can reveal that another tenant's documents exist.)
- **Go deeper:** §11.7, §11.14 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q6 and Q14.

**Q112. How do secrets leak in LLM systems, and how do you prevent it?** *(Easy)*

Beyond the usual routes (git, container images, build arguments, plain Kubernetes Secrets, which are only
base64-encoded), LLM systems add two: credentials placed in prompts or tool descriptions, which the model
can repeat, and documents indexed without scanning, which retrieval can return. Prefer workload identity
to stored keys, keep credentials in the code that runs the tool, mask secrets in logs (in §11.15 a log
processor that masks key-shaped values caught all three planted leaks), and rotate with two valid secrets.
After a leak, revoke first and investigate second.

- *Follow-up:* How do you rotate without downtime? (Add the new secret, roll it out, confirm the old one
  is unused, then revoke it.)
- **Go deeper:** §11.15 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q15.

**Q113. How do you defend an LLM application with tools against prompt injection?** *(Hard)*

Assume it will succeed sometimes, and limit what it can do. Mark untrusted text as data, but rely on
permissions: least privilege, identity and recipients from the session, approvals on outbound actions.
Break the lethal trifecta of private data, untrusted content and an outbound channel in one context by
removing or constraining one leg. Treat output as untrusted too: never execute it, escape it before
rendering, block Markdown images that make the client fetch attacker URLs, and add a
Content-Security-Policy. Detection classifiers are a signal, not a wall. Then test continuously with
attacks written for your tools.

- *Follow-up:* What did the course's injection experiment show? (No design leaked, but the 0.5B model
  could not carry out the attack at all, so the run proved nothing about prompt-level defenses; two
  designs were safe by construction.)
- **Go deeper:** §11.16, §9.16 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q16; [Chapter
  9](../09_AI_Agents_and_Agentic_Systems.md), Q12.

**Q114. How do you handle personal data in prompts and logs?** *(Medium)*

Decide what may reach the model and what may be stored, then measure the tool that enforces it. Pattern
redaction in §11.16 caught every email address, card number and IBAN, but no names or addresses. Phone
numbers were caught 90% of the time overall, while one format was caught 0% of the time, and the redactor
damaged invoice numbers. Measure recall per format on your own data before promising anything. Record
content only redacted or sampled, keep retention short, and make deletion reach messages, caches, traces,
logs and evaluation sets.

- *Follow-up:* What would you add for names and addresses? (A named-entity model or a data-protection
  service, measured the same way, per entity type.)
- **Go deeper:** §11.7, §11.16 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q17.

**Q115. The monthly LLM bill doubled. How do you investigate?** *(Medium)*

Start from a usage ledger with one row per model call: tenant, feature, prompt version, requested and
served model, tokens by type, cost. Break the increase down by those dimensions to find where it came
from: more traffic, more tokens per call or a pricier model. Then look for waste: layered retries,
unbounded agent loops, double submissions, generation after disconnects, prompts that grew, and a cache
that stopped hitting (cache-read tokens fall). Fix the waste first, then set budgets per request, tenant
and feature, with spend limits at the provider.

- *Follow-up:* Which single change most often explains a sudden jump? (A prompt or model change: a longer
  prompt, a broken cache prefix or a route to a larger model, which is why the prompt version and served
  model belong in every row.)
- **Go deeper:** §11.17 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q18.

**Q116. Rank the cost levers for a RAG assistant serving a million requests a month.** *(Medium)*

In §11.17's cost model, a Sonnet 5.5 baseline cost \$15,700 a month. Caching the static prefix saved 34%;
reranking to fewer passages 19% of what remained; shorter answers 12%; routing 60% of requests to Haiku
5.5 57%; the Batch API for offline work 2%; and an answer cache 10%: 82% in all. The model is the biggest
lever (Haiku alone would cost \$785), but it is the only one whose quality cost is unknown until
evaluated. Caching changes nothing users see. Each lever acts on what the previous ones left, so order
them on your own ledger.

- *Follow-up:* Why compare models by cost per successful task? (Tokenizers differ, Haiku 5.5 produces
  about 30% more tokens than Haiku 4.5 for the same text, and a cheaper model that fails more often costs
  retries and escalations.)
- **Go deeper:** §11.17 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q18.

**Q117. Why is "input tokens times the input price" a misleading cost metric?** *(Easy)*

Because input tokens are priced differently by type: uncached input, cache reads and cache writes each
have their own price, and output costs more again (five times input on the Claude 5.5 models). In §11.18,
a call with 2,580 input tokens, 2,400 of them cache reads, cost \$0.0024, while a dashboard multiplying
all input tokens by the input price would have shown nearly five times that. Providers also count
differently: OpenAI's prompt tokens include cache reads, Anthropic's input tokens do not, so normalize
usage at the edge before storing it.

- *Follow-up:* Where do you compute cost? (Once, from normalized usage and a versioned price table, stored
  in the ledger row, so that later price changes do not rewrite history.)
- **Go deeper:** §11.3, §11.17, §11.18 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q19.

**Q118. What do you record for every model call?** *(Medium)*

The request and trace IDs, tenant, feature, prompt version, the requested and the served model, tokens by
type, cost, time to first token, time per output token and finish reason. Use OpenTelemetry's GenAI
semantic conventions, pinned to a version, since they are still in development. Keep metric labels few
(tenant IDs as labels explode cardinality) and answer per-tenant questions from spans and the usage
ledger. Record prompt and response content only redacted or sampled, with short retention.

- *Follow-up:* Why record the served model separately from the requested one? (Fallbacks and aliases
  change it; without it, a quality or cost change cannot be traced to its cause.)
- **Go deeper:** §11.18 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q19.

**Q119. What do you alert on for an LLM service?** *(Medium)*

Symptoms against service-level objectives: error rate, and time-to-first-token and total-latency
percentiles per feature. Causes go on dashboards rather than pagers: provider error rates, retry and
fallback rates, cache hit rate, queue length, truncation and refusal rates. Quality needs its own signal,
because a wrong answer returns 200: sampled online evaluation and user feedback per prompt version,
compared with the offline evaluation. On self-hosted GPUs, watch tokens per second, batch size and
KV-cache utilization instead of `nvidia-smi` utilization.

- *Follow-up:* How do you notice that traffic has drifted from your evaluation set? (Compare input
  embeddings of recent traffic with the evaluation set, with thresholds set on drift-free windows, and
  pair it with judged quality on sampled traces.)
- **Go deeper:** §11.18, §12.17 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q19; [Chapter
  12](../12_LLMOps_Evaluation_and_Deployment.md), Q15.

**Q120. The 95th-percentile latency doubled after a deploy that did not change the model. How do you debug
it?** *(Hard)*

Split the latency into its parts with traces: time in the service before the model call, queueing and
rate-limit waits, time to first token, and time per output token. Then compare before and after. Longer
time to first token with fewer cache-read tokens points to a prompt change that broke the cached prefix (a
prefix cache cut time to first token from 6.0 s to 0.69 s in §11.6, so losing it hurts). More output
tokens point to a prompt that lengthens answers. More attempts per request point to new retries or 429s.
Latency that grows with concurrency points to a blocking call added in an async path.

- *Follow-up:* And if nothing in your service changed? (Check the provider's status and your rate-limit
  headers, the served model behind an alias, and the traffic mix, such as longer inputs from a new
  client.)
- **Go deeper:** §11.3, §11.6, §11.18 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q1 and Q19.

---

## Self-Check

| Topic | You are ready when you can… | Questions |
|---|---|---|
| Concurrency | Explain why one blocking call stalls every request, and size in-flight requests | Q96 |
| Streaming | Fix a buffered stream, stop generation on disconnect, report errors in a stream | Q97–Q99 |
| Caching | Say which caches can change answers and how to make prompt caching hit | Q100, Q101 |
| Queues and limits | Make a job's side effects happen once; build an atomic token bucket | Q102, Q103 |
| Scaling and serving | Pick an autoscaling signal; explain continuous batching and KV-cache size | Q104, Q105 |
| Failures | Classify provider errors, place retries in one layer, choose fail open or closed | Q106–Q110 |
| Security | Isolate tenants, keep secrets out of prompts, limit injection, measure redaction | Q111–Q114 |
| Cost | Investigate a bill and rank cost levers by cost per successful task | Q115–Q117 |
| Observability and debugging | List the per-call record, choose alerts, debug a latency regression | Q118–Q120 |
