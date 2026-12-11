# Interview Preparation 02 — Backend, Distributed Systems and SQL

> **Questions B1–B8 and D1–D10, SQL problems S1–S12** · Draws on Chapters 7, 9 and 11 · Roadmap week 12
> (one backend design question), weeks 22–23 (the rest), and the SQL problems at any time · Difficulty:
> *(Easy)*, *(Medium)*, *(Hard)*
>
> These are representative questions of the kind asked in backend and GenAI engineering interviews. None
> is attributed to a company. Every SQL query below ran against the same seeded SQLite database, and the
> table under it is the output of that run; each result was also recomputed in plain Python and matched.
> The two Python demonstrations ran as shown.

**How to use this file.** For B and D questions, answer aloud in 60 to 90 seconds, then read the model
answer and the follow-up. For SQL problems, write the query on paper first, then run it: the schema and
the data generator are at the start of the SQL section, so you can rebuild the same database and compare
your results with the tables shown.

---

## What These Rounds Look For

GenAI engineers spend most of their time on ordinary backend work around the model: APIs, queues,
databases, caches and the failures between them. Backend and system-design rounds test that, and an LLM
feature adds its own twists: slow, streamed, metered, non-deterministic calls to a dependency you do not
control.

| Signal | What the interviewer wants to see |
|---|---|
| Contracts | Clear resources, status codes a client can act on, idempotent writes, versioning |
| Failure thinking | What happens on a timeout, a retry, a crash between two steps, a duplicate message |
| Data modeling | Keys, constraints and indexes chosen for the queries, and money stored exactly |
| Trade-offs | Consistency against availability and latency, said for a concrete case |
| SQL fluency | Joins, aggregation, window functions and query plans without hesitation |

---

## Backend Design (B1–B8)

**B1. Design the HTTP API for a chat feature backed by an LLM.** *(Medium)*

Resources first: `POST /v1/conversations` creates a conversation, `POST /v1/conversations/{id}/messages`
adds a user message and returns the reply, and `GET /v1/conversations` lists them with cursor pagination.
The reply streams as server-sent events when the client asks for `text/event-stream`, and the stream
always ends with a `done` or `error` event. Writes take an `Idempotency-Key`. The client chooses named
options ("fast", "thorough"), never a raw model name; the server maps them to a model, a prompt version
and limits, and returns the prompt version and model with each reply. Errors are RFC 9457 problem details
with a request ID, and the version sits in the path.

- *Follow-up:* Why not let clients pass the model name? (Then every model change breaks clients, and
  clients can pick expensive models; named options let the server change models after an evaluation.)
- **Go deeper:** §11.4, §11.8 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q7.

**B2. Offset or cursor pagination?** *(Easy)*

Cursor (keyset) pagination for anything users scroll. `OFFSET 10000` makes the database read and discard
ten thousand rows, so deep pages get slower, and rows inserted while the user pages shift everything, so
items repeat or vanish. A keyset cursor sends back the sort key of the last row seen, here
`(started_at, id)`, and the next page asks for rows strictly after it, which an index answers directly
(S12). The unique `id` in the key breaks ties between equal timestamps. Offsets remain fine for small
admin tables where users jump to page 7.

- *Follow-up:* How do you expose the cursor? (As an opaque token, for example the encoded sort key, so
  that clients cannot build their own and you can change the format later.)
- **Go deeper:** S12, §11.8.

**B3. How do you make a POST that starts an expensive generation safe to retry?** *(Medium)*

Require an `Idempotency-Key` header. On the first request, store the key with a hash of the body and mark
it in progress; when the work finishes, store the response under the key. A retry with the same key and
body gets the stored response without a second model call. If the first request is still running, return
the same job ID or 409 Conflict, never a second generation. The same key with a different body is a client
bug: reject it with 409 or 422 rather than returning the first request's result. Keys expire after a
retention period.

- *Follow-up:* Where do you store the keys? (In the database, in the same transaction as the work it
  protects when possible, with a unique constraint; a cache alone can lose a key and allow a duplicate.)
- **Go deeper:** §11.5, §11.8 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q7.

**B4. A request takes two minutes. How does the API handle it?** *(Easy)*

Not as a synchronous request that proxies and clients will time out. Accept it with `202 Accepted`, a job
ID and a status URL, run it in a background worker, and let the client poll the status, subscribe to an
event stream, or receive a webhook. Webhooks are signed with a shared secret (HMAC) so the receiver can
verify them, retried on failure, and carry an event ID so the receiver can ignore duplicates. Store job
status durably so that a restart of the API does not lose it.

- *Follow-up:* What does the worker do if it crashes halfway? (The queue redelivers the job; every side
  effect needs an idempotency key derived from the job, or the customer gets two emails.)
- **Go deeper:** §11.5 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q4.

**B5. What should liveness and readiness checks test in an LLM service?** *(Easy)*

Liveness answers "is this process healthy, or should it be restarted?", so it checks only the process
itself. Readiness answers "should this replica receive traffic?", so it checks that startup finished:
clients created, configuration loaded. Neither should fail because the model provider or another shared
dependency is down. If readiness did, a provider outage would take every replica out of rotation and turn
a partial outage, which fallbacks could handle, into a total one. Report dependency status in the
readiness body and in metrics instead.

- *Follow-up:* And a self-hosted model server? (Its readiness can require the model to be loaded, because
  that is the replica's own state, not a shared dependency.)
- **Go deeper:** §11.2, §12.13.

**B6. How would you store data for many tenants?** *(Medium)*

Three options. Shared tables with a `tenant_id` column are cheapest and simplest to migrate, but isolation
rests on every query filtering correctly, so add database-enforced row-level security in PostgreSQL. A
schema per tenant isolates better and allows per-tenant restores, at the cost of migrations run hundreds
of times. A database per tenant isolates fully, suits large or regulated customers, and is the most
expensive to operate. Many products mix them: shared tables for most tenants, dedicated databases for the
largest. The same choice repeats for vectors, caches, logs and model adapters.

- *Follow-up:* Where does the tenant ID come from? (From the verified credential only, never from the
  request body or a header the client controls.)
- **Go deeper:** §11.7, §11.14 · [Chapter 11](../11_Production_GenAI_Engineering.md), Q6.

**B7. How do you change an API without breaking clients?** *(Easy)*

Additive changes, such as new optional fields or endpoints, need no new version, provided clients ignore
unknown fields. A breaking change to the schema gets a new path version, and the old one is announced with
`Deprecation` and `Sunset` response headers (RFC 9745 and RFC 8594), so that client logs show it before
the date arrives. LLM APIs also change behavior without changing the schema: return the prompt version and
model with each response, pin model snapshots, and evaluate before switching.

- *Follow-up:* How do you know who still uses the old version? (Log requests per API version and client
  key, and contact the remaining clients before the sunset date.)
- **Go deeper:** §11.8.

**B8. REST, gRPC or a message queue between internal services?** *(Medium)*

REST with JSON is the default: simple, debuggable, supported everywhere. gRPC suits internal calls that
need typed contracts, streaming in both directions or lower overhead, at the cost of tooling and browser
support. A queue suits work that does not need an immediate answer: it decouples producer and consumer,
absorbs bursts and retries failed work, but adds delivery semantics to reason about (D1). For an LLM
platform, synchronous calls usually go over HTTP with streaming, and batch or long-running work goes
through a queue.

- *Follow-up:* What does a queue not give you? (Exactly-once processing: consumers must be idempotent, and
  the producer needs the outbox pattern to publish reliably, D2.)
- **Go deeper:** §11.5, §7.4.

---

## Distributed Systems (D1–D10)

**D1. Explain at-most-once, at-least-once and exactly-once delivery.** *(Medium)*

At-most-once acknowledges before processing, so a crash loses the message. At-least-once acknowledges
after processing, so a crash after the work but before the acknowledgment redelivers it, and the work
repeats. Exactly-once delivery is not achievable in general over an unreliable network. What systems
achieve is an effect that happens once: at-least-once delivery plus idempotent processing, through
idempotency keys, unique constraints or naturally idempotent operations. In §11.5 a crashed worker sent 11
emails for 10 jobs without a key and 10 with one.

- *Follow-up:* What about Kafka's exactly-once semantics? (They cover reads and writes within Kafka, using
  transactions; an external side effect, such as an email or a payment, still needs idempotency.)
- **Go deeper:** §9.9, §11.5 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q102.

**D2. What problem does the outbox pattern solve?** *(Medium)*

The dual write: a service updates its database and publishes a message, and a crash between the two leaves
them inconsistent, an order saved but no event, or an event for an order that rolled back. With an outbox,
the service writes the message as a row in an outbox table in the same database transaction as the state
change, so both happen or neither does. A separate relay reads the outbox and publishes, retrying until it
succeeds. Delivery is at least once, so consumers stay idempotent. Chapter 9's shop sends email this way:
the agent's action succeeds or fails with the transaction.

- *Follow-up:* How does the relay find new rows? (Polling with a sent flag, or change data capture from
  the database log, which avoids polling load.)
- **Go deeper:** §9.15.

**D3. What is a saga, and when do you need one?** *(Hard)*

A business transaction that spans several services cannot use one database transaction. A saga runs it as
a sequence of local transactions, and when a step fails and finishing is impossible, it runs compensating
actions for the completed steps in reverse order: release the reservation, reverse the refund. Each
compensation must itself be idempotent, because it can fail and be retried. An orchestrator, a workflow
engine or a coordinating service, can drive the steps, or services can react to each other's events
(choreography), which is harder to follow and debug. Compensations are code written by engineers, never
improvised by an agent.

- *Follow-up:* What can a saga not undo? (An email sent or money paid out: compensations are new actions,
  such as a correction email or a reversal, so put irreversible steps last and behind approval.)
- **Go deeper:** §9.9, §9.15.

**D4. Explain CAP with an example from an LLM product.** *(Medium)*

During a network partition, a replicated system must choose between consistency (every read sees the
latest write) and availability (every request gets an answer). PACELC adds that, even without a partition,
there is a trade-off between latency and consistency. Choose per component. The usage ledger and billing
need consistency: a lost or duplicated charge is a real error. A response cache can serve slightly stale
data. A distributed rate limiter is usually allowed to fail open with a local fallback limit, because
refusing all traffic when Redis is unreachable is worse than briefly exceeding a limit.

- *Follow-up:* Conversation history? (Read-your-writes for the user who wrote it, D6; other readers can
  tolerate a short delay.)
- **Go deeper:** §11.7, §11.10, §11.13.

**D5. Why use consistent hashing to spread keys across cache nodes?** *(Medium)*

With `hash(key) % n`, adding a node changes n and remaps almost every key, emptying the cache when it is
needed most. On a consistent-hash ring, nodes and keys hash to points on a circle and each key belongs to
the next node clockwise, so a new node takes keys only from its neighbors: about 1/(n + 1) of them. Each
node gets many virtual points to even out the load. The demonstration measures both effects when a fifth
node joins four:

```python
"""How many keys move when a fifth cache node joins: modulo hashing against a consistent-hash ring."""
import bisect
import hashlib
from collections import Counter


def h(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class Ring:
    def __init__(self, nodes: list[str], vnodes: int = 100):
        self.points = sorted((h(f"{node}#{i}"), node) for node in nodes for i in range(vnodes))
        self.hashes = [p for p, _ in self.points]

    def node(self, key: str) -> str:
        i = bisect.bisect(self.hashes, h(key)) % len(self.points)  # next point clockwise
        return self.points[i][1]


keys = [f"prefix-{i}" for i in range(20_000)]
before, after = [f"node{i}" for i in range(4)], [f"node{i}" for i in range(5)]
moved_mod = sum(h(k) % 4 != h(k) % 5 for k in keys) / len(keys)
for vnodes in (1, 100):
    r4, r5 = Ring(before, vnodes), Ring(after, vnodes)
    moved = sum(r4.node(k) != r5.node(k) for k in keys) / len(keys)
    load = Counter(r5.node(k) for k in keys)
    print(f"ring, {vnodes:>3} points per node: {moved:.1%} of keys move; "
          f"busiest node holds {max(load.values()) / (len(keys) / 5):.2f}x its share")
print(f"modulo hashing:            {moved_mod:.1%} of keys move")
```

Output from our run:

```text
ring,   1 points per node: 10.8% of keys move; busiest node holds 2.20x its share
ring, 100 points per node: 21.7% of keys move; busiest node holds 1.09x its share
modulo hashing:            79.6% of keys move
```

Modulo hashing moved 79.6% of keys; the ring with 100 points per node moved 21.7%, close to the ideal 20%.
With one point per node, fewer keys moved but the busiest node held 2.2 times its share.

- *Follow-up:* Where does an LLM platform use this? (Routing requests with the same prompt prefix to the
  replica that holds its KV cache, with a fallback when that replica is full: §11.9's "affinity unless
  full".)
- **Go deeper:** §11.9.

**D6. A user sends a message, reloads the page, and the message is missing. Why?** *(Medium)*

Most likely replication lag: the write went to the primary database and the reload read from a replica
that had not caught up. The guarantee the user expects is read-your-writes. Options: read from the primary
for a short window after a user writes, route a session's reads to the primary or to a replica known to
have caught up, or have the write return a position in the replication log that later reads must wait for.
For a chat product, the simplest fix is often to keep the conversation the user is in on the primary and
serve lists and history from replicas.

- *Follow-up:* Could caching cause the same symptom? (Yes, a cached conversation list that is not
  invalidated on write; the fix is invalidation or a version number in the cache key.)
- **Go deeper:** §11.6, §11.7.

**D7. What is backpressure, and how does an LLM service apply it?** *(Medium)*

Backpressure is a slow consumer pushing back on fast producers instead of letting work pile up without
limit. Unbounded queues turn overload into ever-growing latency and memory, until something crashes. So
bound every queue and concurrency pool, and when they are full, refuse at the door with 429 or 503 and a
computed `Retry-After`, so clients back off. Autoscale on queue depth or requests in flight, and remember
that the provider's rate limit is the real ceiling: more replicas cannot raise it.

- *Follow-up:* Where should load be shed? (As early as possible, before work is done: in §11.13, a
  middleware that released a streaming request's slot at its first byte let two streams through a limit of
  one.)
- **Go deeper:** §11.9, §11.13 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q104 and
  Q110.

**D8. Is a lock in Redis enough to make sure only one worker processes a job?** *(Hard)*

Not for correctness. A lock with an expiry can be held by two workers: the first pauses, for a garbage
collection or a slow network, its lock expires, a second worker takes it, and then the first resumes and
writes, believing it still holds the lock. The standard remedy is a fencing token: the lock service hands
out an increasing number with each grant, and the storage rejects writes carrying a lower number than one
it has seen (Kleppmann, "How to do distributed locking", 2016). Simpler still, make the work idempotent or
protect it with a unique constraint, and use locks only to avoid duplicate effort.

- *Follow-up:* When is a Redis lock fine? (When two workers occasionally doing the same work wastes money
  but corrupts nothing, such as warming a cache.)
- **Go deeper:** §9.9, §11.5.

**D9. How do you keep a cache consistent with the database?** *(Medium)*

Most services use cache-aside: read from the cache, on a miss read the database and fill the cache, and on
writes invalidate the key. Add a TTL as a safety net for missed invalidations. When invalidating many keys
is hard, a generation counter in the key (`v7:...`) invalidates them all by incrementing it. Protect
against stampedes, many requests missing the same hot key at once and all hitting the database, by letting
one request recompute while the others wait (single-flight) and by adding jitter to TTLs. For LLM response
caches, store only complete answers, scoped by tenant and permissions.

- *Follow-up:* Why invalidate rather than update the cache on write? (Two concurrent writers can update
  the cache in the opposite order to the database and leave it stale indefinitely; deleting the key is
  safe in either order.)
- **Go deeper:** §11.6 · [File 07](07_Production_Troubleshooting_Cost_and_Latency.md), Q100.

**D10. Why not order events from different services by their timestamps?** *(Medium)*

Machine clocks drift and are corrected by jumps, so two servers can disagree by milliseconds or more, and
an event can appear to happen before its cause. Wall-clock time also jumps backwards, which breaks
durations. Use a monotonic clock for durations and timeouts (`time.monotonic()`, as the cache and limiter
in File 01 do), and for ordering use a sequence assigned by one authority, such as a database sequence, a
log offset or a per-entity version number. Logical clocks (Lamport, hybrid logical clocks) order events
across services when no single authority exists.

- *Follow-up:* Where does this bite in an LLM service? (Ordering streamed events and tool results within a
  conversation; use per-conversation sequence numbers, not timestamps.)
- **Go deeper:** §9.9 · [File 01](01_Python_Coding_and_Data_Structures.md), C7 and C8.

---

## SQL (S1–S12)

All problems use one schema: tenants, users, conversations, messages and a usage ledger with one row per
model call. It follows the design rules of §11.7: integer micro-dollars for money, ISO 8601 timestamps in
UTC, a unique request ID so that a retried write cannot bill twice, and an index for the most common
query, one tenant's calls in a time range.

```sql
-- A multi-tenant chat product with a usage ledger (SQLite; notes in the text for PostgreSQL).
CREATE TABLE tenants (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE,
    plan  TEXT NOT NULL CHECK (plan IN ('free', 'pro', 'enterprise'))
);
CREATE TABLE users (
    id         INTEGER PRIMARY KEY,
    tenant_id  INTEGER NOT NULL REFERENCES tenants (id),
    email      TEXT NOT NULL,
    created_at TEXT NOT NULL,                        -- ISO 8601, UTC
    UNIQUE (tenant_id, email)
);
CREATE TABLE conversations (
    id         INTEGER PRIMARY KEY,
    tenant_id  INTEGER NOT NULL REFERENCES tenants (id),
    user_id    INTEGER NOT NULL REFERENCES users (id),
    started_at TEXT NOT NULL
);
CREATE TABLE messages (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations (id),
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    tool_calls      TEXT,                            -- JSON array, assistant messages only
    created_at      TEXT NOT NULL
);
CREATE TABLE llm_calls (                            -- one row per model call: the usage ledger
    request_id     TEXT PRIMARY KEY,                 -- a retried write cannot bill twice
    tenant_id      INTEGER NOT NULL REFERENCES tenants (id),
    user_id        INTEGER NOT NULL REFERENCES users (id),
    feature        TEXT NOT NULL,
    model          TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    input_tokens   INTEGER NOT NULL,                 -- including cached_tokens
    cached_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL,
    cost_micros    INTEGER NOT NULL,                 -- money as integer micro-dollars, never float
    latency_ms     INTEGER NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('ok', 'error', 'truncated')),
    created_at     TEXT NOT NULL
);
CREATE INDEX llm_calls_tenant_time ON llm_calls (tenant_id, created_at);
CREATE INDEX messages_conversation ON messages (conversation_id, created_at);
```

The data generator fills two months, October and November 2026, for three tenants: 2,262 model calls, 30
conversations and 176 messages. The prices in it are illustrative, not any provider's. The chat prompt
changes from `v3` to `v4` on 15 November, and each tenant's last user stops using the product in November;
S6 and S8 find these changes.

```python
"""Deterministic synthetic data for the SQL problems. Prices are illustrative, not any provider's."""
import json
import random
import sqlite3
from datetime import datetime, timedelta

PRICES = {  # dollars per million tokens: uncached input, cached input, output
    "model-large": (3.00, 0.30, 15.00),
    "model-small": (1.00, 0.10, 5.00),
}
TENANTS = [(1, "acme", "enterprise", 5, 24), (2, "globex", "pro", 4, 10), (3, "initech", "free", 3, 3)]


def seed(db: sqlite3.Connection, rng: random.Random) -> None:
    uid = 0
    users: dict[int, list[int]] = {}
    for tid, name, plan, n_users, _ in TENANTS:
        db.execute("INSERT INTO tenants VALUES (?, ?, ?)", (tid, name, plan))
        for k in range(n_users):
            uid += 1
            users.setdefault(tid, []).append(uid)
            db.execute("INSERT INTO users VALUES (?, ?, ?, ?)",
                       (uid, tid, f"user{k + 1}@{name}.example", f"2026-09-{k + 1:02d}T09:00:00Z"))
    start = datetime(2026, 10, 1)
    for day in range(61):  # October and November 2026
        for tid, _, _, _, per_day in TENANTS:
            active = users[tid][:-1] if day >= 31 else users[tid]  # each tenant's last user quits
            for _ in range(max(0, round(rng.gauss(per_day, per_day / 4)))):
                at = start + timedelta(days=day, seconds=rng.randrange(86_400))
                feature = rng.choices(["chat", "summarize", "classify"], [6, 3, 1])[0]
                model = "model-small" if feature == "classify" or rng.random() < 0.3 else "model-large"
                version = "v4" if feature == "chat" and at >= datetime(2026, 11, 15) else "v3"
                inp = rng.randint(1_500, 4_000)
                cached = int(inp * (0.75 if version == "v3" else 0.35) * rng.random() * 2) // 2 * 2
                cached = min(cached, inp)
                out = max(20, int(rng.gauss(420 if version == "v4" else 260, 80)))
                status = rng.choices(["ok", "error", "truncated"], [97, 2, 1])[0]
                p_in, p_cached, p_out = PRICES[model]
                cost = round((inp - cached) * p_in + cached * p_cached + out * p_out)  # micro-dollars
                base = 2_400 if model == "model-large" else 800
                latency = int(base * rng.lognormvariate(0, 0.35)) + out * 3
                db.execute("INSERT INTO llm_calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (f"req-{rng.getrandbits(48):012x}", tid, rng.choice(active), feature, model,
                            version, inp, cached, out, cost, latency, status,
                            at.strftime("%Y-%m-%dT%H:%M:%SZ")))
    tools = ["search_docs", "get_order", "request_refund"]
    for cid in range(1, 31):
        tid = rng.choice([1, 1, 2, 3])
        t0 = start + timedelta(days=rng.randrange(61), seconds=rng.randrange(80_000))
        db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)",
                   (cid, tid, rng.choice(users[tid]), t0.strftime("%Y-%m-%dT%H:%M:%SZ")))
        for turn in range(rng.randint(1, 4)):
            for role in ("user", "assistant"):
                t0 += timedelta(seconds=rng.randint(5, 300))
                calls = None
                if role == "assistant" and rng.random() < 0.5:
                    calls = json.dumps([{"name": rng.choices(tools, [5, 3, 1])[0]}
                                        for _ in range(rng.randint(1, 2))])
                db.execute("INSERT INTO messages (conversation_id, role, content, tool_calls, created_at)"
                           " VALUES (?, ?, ?, ?, ?)",
                           (cid, role, f"{role} turn {turn + 1}", calls, t0.strftime("%Y-%m-%dT%H:%M:%SZ")))


def build() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    with open("schema.sql", encoding="utf-8") as f:
        db.executescript(f.read())
    seed(db, random.Random(42))
    db.commit()
    return db
```

Each query runs on a freshly seeded database through this small runner, which prints result tables:

```python
"""run_sql.py FILE.sql — run each statement against a fresh seeded database; print SELECT results."""
import sqlite3
import sys

from seed import build


def show(cursor: sqlite3.Cursor) -> None:
    rows = cursor.fetchall()
    header = [d[0] for d in cursor.description]
    if header == ["id", "parent", "notused", "detail"]:  # EXPLAIN QUERY PLAN: keep the plan text
        header, rows = ["plan"], [(row[3],) for row in rows]
    table = [header] + [["NULL" if v is None else str(v) for v in row] for row in rows]
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    for r in table:
        print("  ".join(v.rjust(w) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v.ljust(w)
                        for v, w in zip(r, widths)).rstrip())
    print()


db = build()
buffer = ""
for line in open(sys.argv[1], encoding="utf-8"):
    buffer += line
    if sqlite3.complete_statement(buffer):
        cursor = db.execute(buffer)
        if cursor.description:
            show(cursor)
        buffer = ""
```

**S1. Monthly cost per tenant.** *(Easy)*

Report calls and cost in dollars per tenant and month, most expensive first within each month.

```sql
SELECT t.name                          AS tenant,
       substr(c.created_at, 1, 7)      AS month,
       COUNT(*)                        AS calls,
       ROUND(SUM(c.cost_micros) / 1e6, 2) AS cost_usd
FROM llm_calls AS c
JOIN tenants AS t ON t.id = c.tenant_id
GROUP BY t.name, month
ORDER BY month, cost_usd DESC;
```

```text
tenant   month    calls  cost_usd
acme     2026-10    698      3.85
globex   2026-10    315      1.76
initech  2026-10     93      0.55
acme     2026-11    762      5.04
globex   2026-11    300      1.94
initech  2026-11     94      0.62
```

Money is summed as integers and converted once, at the end. In PostgreSQL, write the month as
`date_trunc('month', created_at)` on a `timestamptz` column.

**S2. Each tenant's two most expensive features in November.** *(Medium)*

```sql
WITH by_feature AS (
    SELECT tenant_id, feature, SUM(cost_micros) AS cost
    FROM llm_calls
    WHERE created_at >= '2026-11-01' AND created_at < '2026-12-01'   -- a range the index can use
    GROUP BY tenant_id, feature
), ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY tenant_id ORDER BY cost DESC) AS rank_in_tenant
    FROM by_feature
)
SELECT t.name AS tenant, r.feature, ROUND(r.cost / 1e6, 2) AS cost_usd, r.rank_in_tenant
FROM ranked AS r
JOIN tenants AS t ON t.id = r.tenant_id
WHERE r.rank_in_tenant <= 2
ORDER BY t.name, r.rank_in_tenant;
```

```text
tenant   feature    cost_usd  rank_in_tenant
acme     chat           3.78               1
acme     summarize      1.07               2
globex   chat           1.33               1
globex   summarize      0.53               2
initech  chat           0.41               1
initech  summarize      0.18               2
```

`ROW_NUMBER()` numbers rows within each tenant, so "top n per group" becomes a filter. `RANK()` would give
tied features the same rank and could return more than two. The date filter is a half-open range on the
raw column, which an index can use (S9).

**S3. The latest message of each conversation.** *(Medium)*

```sql
WITH ordered AS (
    SELECT m.*,
           ROW_NUMBER() OVER (PARTITION BY conversation_id ORDER BY created_at DESC, id DESC) AS rn,
           COUNT(*) OVER (PARTITION BY conversation_id) AS n_messages
    FROM messages AS m
)
SELECT conversation_id, n_messages, role, created_at AS last_message_at
FROM ordered
WHERE rn = 1
ORDER BY last_message_at DESC
LIMIT 5;
```

```text
conversation_id  n_messages  role       last_message_at
              5           6  assistant  2026-11-29T10:21:55Z
              1           2  assistant  2026-11-28T18:51:00Z
              8           8  assistant  2026-11-22T19:34:48Z
             15           6  assistant  2026-11-21T18:40:35Z
             14           8  assistant  2026-11-18T12:15:22Z
```

One pass with window functions gives both the latest row and the message count. The alternative, a query
per conversation from application code, is the N+1 problem: one query for the list and one more for each
item, which is slow over a network even when each query is fast. PostgreSQL also offers
`DISTINCT ON (conversation_id) ... ORDER BY conversation_id, created_at DESC`.

**S4. Latency percentiles per model.** *(Medium)*

Report the 50th, 95th and 99th percentile latency of successful calls for each model, without a percentile
function.

```sql
WITH ranked AS (
    SELECT model, latency_ms,
           ROW_NUMBER() OVER (PARTITION BY model ORDER BY latency_ms) AS rn,
           COUNT(*) OVER (PARTITION BY model) AS n
    FROM llm_calls
    WHERE status = 'ok'
)
SELECT model, n AS calls,
       MAX(CASE WHEN rn = (50 * n + 99) / 100 THEN latency_ms END) AS p50_ms,   -- nearest rank:
       MAX(CASE WHEN rn = (95 * n + 99) / 100 THEN latency_ms END) AS p95_ms,   -- ceil(p * n)
       MAX(CASE WHEN rn = (99 * n + 99) / 100 THEN latency_ms END) AS p99_ms,
       MAX(latency_ms) AS max_ms
FROM ranked
GROUP BY model;
```

```text
model        calls  p50_ms  p95_ms  p99_ms  max_ms
model-large   1386    3310    5248    6527    9042
model-small    806    1696    2459    2792    3515
```

The nearest-rank percentile is the ⌈p·n⌉-th smallest value; `(95 * n + 99) / 100` computes that ceiling in
integer arithmetic. The averages would hide what users feel: the large model's p99 is twice its median.
PostgreSQL has `percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)`, which interpolates between
neighbors; dashboards usually compute percentiles from histograms instead.

**S5. A seven-day rolling total, including days without traffic.** *(Hard)*

For the smallest tenant, show daily tokens and the total over the last seven days for the end of November.
Days without calls must count as zero.

```sql
WITH RECURSIVE days(day) AS (                       -- a calendar, so days without calls still appear
    SELECT '2026-11-20'
    UNION ALL
    SELECT date(day, '+1 day') FROM days WHERE day < '2026-11-30'
), daily AS (
    SELECT substr(created_at, 1, 10) AS day, SUM(input_tokens + output_tokens) AS tokens
    FROM llm_calls
    WHERE tenant_id = 3 AND created_at >= '2026-11-14'          -- six days before the window too
    GROUP BY day
), filled AS (
    SELECT d.day, COALESCE(x.tokens, 0) AS tokens
    FROM (SELECT day FROM days
          UNION SELECT day FROM daily) AS d
    LEFT JOIN daily AS x ON x.day = d.day
)
SELECT day, tokens,
       SUM(tokens) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS tokens_7d
FROM filled
ORDER BY day DESC
LIMIT 8;
```

```text
day         tokens  tokens_7d
2026-11-30    6451      69697
2026-11-29   13496      72732
2026-11-28    7881      72818
2026-11-27   10975      70893
2026-11-26   12785      70293
2026-11-25    9293      67238
2026-11-24    8816      68504
2026-11-23    9486      70342
```

A window frame of `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` counts rows, not days, so a missing day would
silently stretch the window to eight days. The recursive CTE builds a calendar and the left join fills
gaps with zero; the extra six days before the window give the first rows a full week. In PostgreSQL,
`generate_series` builds the calendar.

**S6. Users with no calls in November.** *(Easy)*

```sql
SELECT t.name AS tenant, u.email
FROM users AS u
JOIN tenants AS t ON t.id = u.tenant_id
WHERE NOT EXISTS (                                  -- an anti-join; safe even if user_id had NULLs
    SELECT 1 FROM llm_calls AS c
    WHERE c.user_id = u.id AND c.created_at >= '2026-11-01'
)
ORDER BY tenant, u.email;
```

```text
tenant   email
acme     user5@acme.example
globex   user4@globex.example
initech  user3@initech.example
```

`NOT EXISTS` is the safe anti-join. `WHERE id NOT IN (SELECT user_id ...)` returns no rows at all if the
subquery yields a single `NULL`, because `x NOT IN (..., NULL)` is never true;
`LEFT JOIN ... WHERE c.request_id IS NULL` also works.

**S7. Idempotent writes and removing duplicates.** *(Medium)*

A worker writes the same usage row twice after a retry. Then clean a table that collected duplicate votes,
keeping each user's latest vote per message.

```sql
-- A worker retries after a timeout and writes the same usage row twice.
INSERT INTO llm_calls VALUES ('req-retry-1', 1, 1, 'chat', 'model-large', 'v4', 2000, 0, 300, 10500,
                              2900, 'ok', '2026-12-01T10:00:00Z')
ON CONFLICT (request_id) DO NOTHING;
INSERT INTO llm_calls VALUES ('req-retry-1', 1, 1, 'chat', 'model-large', 'v4', 2000, 0, 300, 10500,
                              2900, 'ok', '2026-12-01T10:00:00Z')
ON CONFLICT (request_id) DO NOTHING;
SELECT COUNT(*) AS rows_for_request, SUM(cost_micros) AS billed_micros
FROM llm_calls WHERE request_id = 'req-retry-1';

-- A feedback table without that constraint collected duplicates; keep each user's latest vote.
CREATE TABLE feedback (id INTEGER PRIMARY KEY, message_id INTEGER, user_id INTEGER, vote INTEGER,
                       created_at TEXT);
INSERT INTO feedback (message_id, user_id, vote, created_at) VALUES
    (10, 1, 1, '2026-11-01T10:00:00Z'), (10, 1, -1, '2026-11-01T10:05:00Z'),
    (10, 2, 1, '2026-11-01T11:00:00Z'), (11, 1, 1, '2026-11-02T09:00:00Z'),
    (11, 1, 1, '2026-11-02T09:00:00Z');
DELETE FROM feedback
WHERE id IN (SELECT id FROM (
    SELECT id, ROW_NUMBER() OVER (PARTITION BY message_id, user_id
                                  ORDER BY created_at DESC, id DESC) AS rn
    FROM feedback) WHERE rn > 1);
SELECT message_id, user_id, vote, created_at FROM feedback ORDER BY message_id, user_id;
```

```text
rows_for_request  billed_micros
               1          10500

message_id  user_id  vote  created_at
        10        1    -1  2026-11-01T10:05:00Z
        10        2     1  2026-11-01T11:00:00Z
        11        1     1  2026-11-02T09:00:00Z
```

The primary key plus `ON CONFLICT DO NOTHING` turns the retried write into a no-op: one row, billed once.
The cleanup numbers each user's votes newest first and deletes all but the first. Afterwards, add the
missing constraint, `UNIQUE (message_id, user_id)`, and write votes with `ON CONFLICT ... DO UPDATE`, or
the duplicates return.

**S8. Did the new prompt version change cost?** *(Medium)*

Compare the chat prompt versions in November on the large model: calls, output length, the share of input
served from the prompt cache, error rate and cost per call.

```sql
SELECT prompt_version,
       COUNT(*)                                                     AS calls,
       ROUND(AVG(output_tokens))                                    AS avg_output,
       ROUND(1.0 * SUM(cached_tokens) / SUM(input_tokens), 3)       AS cached_share,
       ROUND(AVG(CASE WHEN status = 'error' THEN 1.0 ELSE 0 END), 3) AS error_rate,
       ROUND(AVG(cost_micros) / 1e6, 5)                             AS usd_per_call
FROM llm_calls
WHERE feature = 'chat' AND model = 'model-large' AND created_at >= '2026-11-01'
GROUP BY prompt_version;
```

```text
prompt_version  calls  avg_output  cached_share  error_rate  usd_per_call
v3                260       259.0         0.644       0.023       0.00736
v4                238       421.0          0.35       0.021       0.01208
```

Conditional aggregation (`AVG(CASE ...)`) computes several rates in one pass. Version 4 writes 63% longer
answers and gets less of its input from the cache, so each call costs 64% more, with the same error rate.
That is why the prompt version belongs in every ledger row (§11.17); whether the longer answers are better
is a question for the evaluation, not the ledger. PostgreSQL's `FILTER (WHERE ...)` clause is a tidier
form of the same aggregation.

**S9. Will this query use the index?** *(Medium)*

```sql
EXPLAIN QUERY PLAN                                  -- range on the index's columns: an index search
SELECT SUM(cost_micros) FROM llm_calls
WHERE tenant_id = 2 AND created_at >= '2026-11-01' AND created_at < '2026-12-01';

EXPLAIN QUERY PLAN                                  -- a function on the column hides the range
SELECT SUM(cost_micros) FROM llm_calls
WHERE tenant_id = 2 AND substr(created_at, 1, 7) = '2026-11';

EXPLAIN QUERY PLAN                                  -- no index starts with feature: a full scan
SELECT SUM(cost_micros) FROM llm_calls WHERE feature = 'classify';
```

```text
plan
SEARCH llm_calls USING INDEX llm_calls_tenant_time (tenant_id=? AND created_at>? AND created_at<?)

plan
SEARCH llm_calls USING INDEX llm_calls_tenant_time (tenant_id=?)

plan
SCAN llm_calls
```

The first query searches the index on both columns. Wrapping `created_at` in a function hides the range
from the planner, so only `tenant_id` is used and every one of the tenant's rows is read. Filtering on
`feature` alone scans the table, because no index starts with it. Rules: put equality columns first and
the range column last in a composite index, keep functions off indexed columns, and read the plan
(`EXPLAIN ANALYZE` in PostgreSQL) instead of guessing.

**S10. Reserve budget without overspending.** *(Hard)*

Two workers try to reserve 80,000 micro-dollars from a tenant's remaining budget of 100,000 at the same
moment. Only one may succeed.

```python
"""Two workers reserve budget for the same tenant at the same moment, with two strategies."""
import sqlite3
import tempfile
from pathlib import Path

path = Path(tempfile.mkdtemp()) / "budget.db"
setup = sqlite3.connect(path)
setup.execute("CREATE TABLE budgets (tenant_id INTEGER PRIMARY KEY, remaining_micros INTEGER NOT NULL)")
setup.commit()
a = sqlite3.connect(path, isolation_level=None)  # two workers, each with its own connection,
b = sqlite3.connect(path, isolation_level=None)  # every statement committed on its own


def reset() -> None:
    a.execute("INSERT OR REPLACE INTO budgets VALUES (1, 100000)")


# 1. Check, then set: both workers read before either writes.
reset()
seen_a = a.execute("SELECT remaining_micros FROM budgets WHERE tenant_id = 1").fetchone()[0]
seen_b = b.execute("SELECT remaining_micros FROM budgets WHERE tenant_id = 1").fetchone()[0]
admitted = 0
for conn, seen in ((a, seen_a), (b, seen_b)):
    if seen >= 80000:
        conn.execute("UPDATE budgets SET remaining_micros = ? WHERE tenant_id = 1", (seen - 80000,))
        admitted += 1
left = a.execute("SELECT remaining_micros FROM budgets").fetchone()[0]
print(f"check then set:     admitted {admitted} reservations of 80000, remaining {left}")

# 2. One conditional UPDATE: the check and the write are a single atomic statement.
reset()
admitted = 0
for conn in (a, b):
    cur = conn.execute("UPDATE budgets SET remaining_micros = remaining_micros - 80000 "
                       "WHERE tenant_id = 1 AND remaining_micros >= 80000")
    admitted += cur.rowcount  # 1 if the row matched, 0 if the budget was too small
left = a.execute("SELECT remaining_micros FROM budgets").fetchone()[0]
print(f"conditional update: admitted {admitted} reservation of 80000, remaining {left}")
for conn in (a, b, setup):
    conn.close()
```

Output from our run:

```text
check then set:     admitted 2 reservations of 80000, remaining 20000
conditional update: admitted 1 reservation of 80000, remaining 20000
```

Reading and then writing lets both workers see 100,000 and both succeed, and the second write overwrites
the first: a lost update that admitted 160,000 of spending against a budget of 100,000. A single
conditional `UPDATE ... WHERE remaining_micros >= 80000` makes the check and the write one atomic
statement, and `rowcount` tells the caller whether it won. The same idea, check and update in one atomic
step, is why §11.10's limiter runs as one Lua script in Redis.

**S11. Which tools do agents call?** *(Medium)*

Assistant messages store their tool calls as a JSON array. Count calls and conversations per tool.

```sql
SELECT json_extract(call.value, '$.name') AS tool,
       COUNT(*)                            AS calls,
       COUNT(DISTINCT m.conversation_id)   AS conversations
FROM messages AS m, json_each(m.tool_calls) AS call
WHERE m.tool_calls IS NOT NULL
GROUP BY tool
ORDER BY calls DESC;
```

```text
tool            calls  conversations
search_docs        37             21
get_order          27             19
request_refund      5              5
```

`json_each` turns each array element into a row. In PostgreSQL, store the column as `jsonb` and use
`jsonb_array_elements`; if a field is queried often, promote it to a real column or a table of tool calls
with its own index.

**S12. Keyset pagination.** *(Medium)*

Return a tenant's conversations newest first, five per page, without `OFFSET`.

```sql
-- Page 1: the newest five conversations of tenant 1.
SELECT id, started_at FROM conversations
WHERE tenant_id = 1
ORDER BY started_at DESC, id DESC
LIMIT 5;

-- Page 2: the client sends back the last (started_at, id) it saw: no OFFSET, stable under inserts.
SELECT id, started_at FROM conversations
WHERE tenant_id = 1 AND (started_at, id) < ('2026-11-17T14:53:07Z', 7)
ORDER BY started_at DESC, id DESC
LIMIT 5;
```

```text
id  started_at
 5  2026-11-29T10:10:27Z
 1  2026-11-28T18:47:14Z
15  2026-11-21T18:25:42Z
14  2026-11-18T11:54:57Z
 7  2026-11-17T14:53:07Z

id  started_at
21  2026-11-13T03:39:07Z
 9  2026-11-03T07:56:57Z
17  2026-10-26T10:52:59Z
24  2026-10-23T07:39:51Z
 2  2026-10-17T00:27:56Z
```

The second page starts strictly after the last row of the first, `(2026-11-17T14:53:07Z, 7)`, using a row
value comparison. Including the unique `id` breaks ties between conversations that start at the same
second. An index on `(tenant_id, started_at, id)` would let each page read only its own rows.

---

## Self-Check

| Topic | You are ready when you can… | Questions |
|---|---|---|
| API design | Sketch a chat API with streaming, idempotent writes, pagination and versioning | B1–B3, B7 |
| Long work and health | Move work to jobs; say what liveness and readiness check | B4, B5 |
| Multi-tenancy | Compare shared tables, schemas and databases per tenant | B6 |
| Delivery and transactions | Explain at-least-once plus idempotency, the outbox and sagas | D1–D3 |
| Consistency | Apply CAP per component; fix read-your-writes and cache staleness | D4, D6, D9 |
| Scaling | Explain consistent hashing and backpressure with numbers | D5, D7 |
| Coordination | Explain why locks need fencing tokens and why timestamps do not order events | D8, D10 |
| SQL | Write S1–S12 from a blank page and explain each plan and pitfall | S1–S12 |
