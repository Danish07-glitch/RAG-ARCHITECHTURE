# SD04 — ChatGPT-Like Application

> **Difficulty:** Hard · **Time:** 60 minutes · **Chapters:** 3, 9, 11, 12 · **Roadmap:** week 22, again
> in week 26
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026.

## The Prompt

"Design a consumer chat assistant like ChatGPT. Users hold conversations that stream, come back to old
conversations, upload files, and can let the assistant search the web. There is a free tier and a paid
tier. Assume ten million daily active users."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| Usage per user? | About 8 messages a day; peaks at three times the average |
| Context per message? | About 3,000 input tokens (instructions, history, memories) and 400 output tokens |
| Which models? | Hosted model APIs: a small model for the free tier, a larger one for paid users |
| Features in scope? | Streaming chat, history, file upload, web search, memory across conversations |
| Clients? | Web and mobile apps |
| Data policy? | Users can delete conversations and memories; content is retained only as the policy allows |
| Abuse? | Expected: rate limits, moderation and account-level enforcement are in scope |

## 2. Requirements

**Functional.** Create, list, rename and delete conversations; send a message and receive a streamed
reply; stop a reply; regenerate; upload files and ask about them; web search with cited results; memories
the user can see and delete; feedback on replies.

**Non-functional.** First token within about one second for most messages; streams that survive brief
network drops; availability of 99.9% for chat; no conversation ever visible to another user; cost per
active user that the paid tier covers and the free tier can afford; safety controls on inputs and outputs.

## 3. Estimates

- **Traffic.** 10 million users × 8 = 80 million messages a day: about 930 per second on average and 2,800
  at peak. With replies streaming for about 10 s, that is roughly 28,000 open streams at peak.
- **Cost per message.** At Sonnet 5.5's prices, 3,000 × \$2/M + 400 × \$10/M = \$0.010; at Haiku 5.5's,
  3,000 × \$0.10/M + 400 × \$0.50/M = \$0.0005. All traffic on the larger model would cost \$800,000 a
  day; all on the smaller, \$40,000. With 80% of messages from free users on the small model and 20% from
  paid users on the larger one, about \$190,000 a day before caching.
- **Caching the history.** A conversation is append-only, so each request repeats the previous request as
  its prefix. If 2,500 of the 3,000 input tokens are read from the prompt cache, the larger model's
  message costs about \$0.0053 instead of \$0.010, provided the next message arrives within the cache
  lifetime.
- **Storage.** 80 million user messages plus 80 million replies at about 2 KB each: roughly 320 GB a day
  of conversation text, before files.
- **If the models were self-hosted.** 32 billion output tokens a day is about 370,000 tokens per second on
  average and 1.1 million at peak. If one GPU sustained 2,000 output tokens per second for the chosen
  model at the latency target, an assumption to measure, peak would need about 560 GPUs. The arithmetic is
  why most companies start on hosted APIs and self-host only steady, high-volume traffic (SD10).

## 4. Baseline Architecture

```mermaid
flowchart LR
    C["Web and mobile<br/>clients"] --> GW["Gateway<br/>auth, tier limits"]
    GW --> CS["Chat service<br/>stateless, SSE"]
    CS --> CB["Context builder<br/>history, memories, files"]
    CB --> DB[("Conversations<br/>by user")]
    CB --> MS[("Memory store")]
    CS --> MOD["Moderation<br/>input and output"]
    CS --> RT["Model router<br/>tier, task, fallback"]
    RT --> M1["Small model"]
    RT --> M2["Large model"]
    CS --> TL["Tools: web search,<br/>file parsing, sandbox"]
    CS -.-> Q["Queue"] -.-> BG["Background: titles,<br/>memory extraction"]
```

*Figure SD4.1 — A stateless chat service streams replies; a context builder assembles each request from
stored history, memories and files; a router picks the model by tier and task; slow work such as titles
and memory extraction runs in the background.*

A message's path: the gateway authenticates the user and applies the tier's rate limits; the chat service
stores the user message, the context builder assembles instructions, recent history, relevant memories and
file passages; input moderation runs; the router picks a model; the reply streams to the client over
server-sent events, passing output moderation in chunks; when it completes, the service stores the reply
with its usage, and a background job titles the conversation and extracts memories.

## 5. Deep Dives

### Streaming at scale

Twenty-eight thousand open streams need asynchronous servers and load balancers with idle timeouts longer
than the gaps between tokens, plus heartbeats while a tool runs. Each reply is generated inside the
response's own generator, so when the user presses stop or closes the tab the model call is cancelled
instead of running on and being billed (§11.4). Every streamed event carries the message ID and a sequence
number, and generated text is persisted as it streams, so a client that loses its connection reconnects
with the last sequence it saw and receives the rest. Deployments drain connections with a grace period
longer than the longest reply, or every deploy cuts thousands of answers.

### History and context

Conversations are stored by user and conversation, which is also the partition key: every query is scoped
to one user, which keeps the data model simple and isolation natural. The context builder keeps recent
turns verbatim and, for long conversations, retrieves older statements relevant to the new message instead
of resending everything: in §9.8, retrieval over past turns recalled 40 of 40 facts with 229 tokens, while
the full history recalled 31 of 40 with 1,066. Keep the prefix stable (instructions first, then history in
order) so that the provider's prompt cache serves it.

### Memory across conversations

A background job extracts durable facts ("prefers Python", "works in finance") from finished conversations
into a per-user memory store; the context builder retrieves the few relevant to each new message. Memories
are visible to the user, editable and deletable, and deletion removes them from every store and cache.
Extraction is conservative: no sensitive categories unless the user explicitly asks to be remembered, and
no facts taken from files or web pages, which are not the user's statements.

### Tools, files and untrusted content

Web results and uploaded files are untrusted input: their text can contain instructions. The assistant's
tools are therefore read-only or sandboxed: web search and fetch, file parsing, and code execution in a
sandbox without credentials and with restricted network access. Output is rendered safely: escaped, with
Markdown images that load remote URLs blocked or proxied, so that injected text cannot exfiltrate the
conversation through an image link (§11.16). Files are parsed and chunked on upload; small files go into
the context whole, large ones are retrieved from.

### Tiers, limits and overload

Rate limits per user and tier, on messages and tokens, with clear messages about when the limit resets.
Under overload, the router degrades in order: queue free-tier requests briefly, then route them to a
smaller model, and keep paid traffic on its model; the provider's rate limits, not the number of replicas,
are the capacity to plan against (§11.9).

## 6. Evaluation

- **Before release.** A regression suite over the most common intents (writing, coding, questions, file
  tasks), safety suites (harmful requests, jailbreaks, injection through files and pages) and tool-use
  tasks, compared with production on the same items with paired tests (§12.9).
- **Online.** A/B tests on retention, thumbs up or down, regenerations and stopped replies; sampled judged
  quality per intent; safety incident rates. Check A/B results with a fixed horizon or a sequential test,
  never by peeking (§12.17).
- **Cost per active user** by tier, as a tracked metric next to quality.

## 7. Operations

| Failure | Mitigation |
|---|---|
| Model provider degraded | Fallback route per tier; tell users when a smaller model is answering |
| A deploy cuts streams | Connection draining; reconnect with the last sequence number |
| Abuse and automated traffic | Limits per account and device, proof of work or verification for suspicious traffic, enforcement on repeated violations |
| A conversation leaks to another user | Data scoped by user in every query; caches keyed by user; tests that try cross-user access |
| Moderation false positives | Measured per category; appeal path; thresholds tuned per tier and locale |
| Cost overrun | Budgets per tier with alerts; caching; model routing reviewed monthly |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Transport | SSE | WebSockets | Server-to-client streaming is all chat needs; WebSockets for voice (SD08) |
| History in context | Recent turns plus retrieval | Whole history every time | Fewer tokens and better recall in §9.8 |
| Models | Small model for free, larger for paid, routing by task | One model for all | \$40,000 against \$800,000 a day at the extremes |
| Hosting | Hosted APIs | Own GPU fleet | About 560 GPUs at peak under the stated assumption, before redundancy |
| Memory | Explicit, visible, deletable | Silent profiling | Trust and data-protection obligations |

## 9. Follow-up Questions

- *A user regenerates a reply. What is stored?* (Both replies, as alternatives of the same turn; the
  chosen one continues the conversation, and the pair is a preference signal.)
- *How do you title conversations cheaply?* (A small model in the background after the first exchange,
  never on the request path.)
- *A user asks to delete everything.* (Delete conversations, files, memories and derived data such as
  embeddings and cached answers, and remove them from logs per the retention policy.)
- *How would you add voice?* (A separate real-time path with speech recognition, the same chat backend and
  speech synthesis, or a speech-to-speech model; see SD08.)
- *Peak traffic doubles after a launch.* (Raise provider limits ahead of time, shift free traffic to the
  small model, and queue with honest wait messages.)

## 10. What a Strong Answer Includes

- The estimate of open streams and cost per day, and model routing by tier as a consequence.
- Streaming details: cancellation, reconnection, draining.
- Context management with measured reasons, and prompt caching of the append-only history.
- Files and web pages treated as untrusted, safe rendering, sandboxed tools.
- User control over memory and deletion.

**Go deeper:** §3.6, §9.8, §11.3–§11.6, §11.9, §11.16, §11.17, §12.17 · [File
07](../07_Production_Troubleshooting_Cost_and_Latency.md), Q96–Q101.
