# Project P7 — AI API Gateway

> **Level:** advanced · **Core scope:** about 8 hours, roadmap weeks 22–23 · **Prerequisites:**
> [Chapter 7](../07_Frameworks_and_Ecosystem.md) (§7.2, §7.4),
> [Chapter 11](../11_Production_GenAI_Engineering.md) (§11.4, §11.10, §11.12, §11.14, §11.17) · **You
> ship:** one OpenAI-compatible endpoint in front of several model providers, with model aliases that
> fall back from one provider to another, per-key rate limits, and a cost ledger that stops a key at its
> monthly budget, without overspending even when requests arrive at once.

---

## Project at a Glance

> **In plain words.** Every team in a company wants to call language models, and each one doing it
> separately means scattered keys, no spending limits and an outage whenever one provider goes down. A
> gateway is one service that all of them call instead. It looks like the OpenAI API, so their code
> changes only in its address and key. Behind it, the gateway decides which provider serves each request,
> switches to another when one fails, and counts what every team spends.

A gateway is where several ideas from Chapter 11 meet in one small service: authentication, rate limits,
retries and circuit breakers, fallbacks, streaming, cost accounting. Most of the hard parts already exist
in Chapter 11's `svc` package, so this project reuses `svc/llm.py` (the provider clients and their error
classes) and `svc/reliability.py` (`ResilientLLM`) unchanged, and adds what a gateway needs on top:

- **Aliases.** Clients ask for `fast` or `smart`, never for a provider's model name; the gateway maps an
  alias to an ordered chain of targets, so a provider or model can change without any client changing.
- **A priced configuration.** Every target has a price, and the configuration is refused at start-up if
  one does not, because an unpriced model makes spending impossible to control.
- **A ledger that reserves before it spends.** Each request reserves its worst-case cost, so concurrent
  requests cannot together overspend a budget; the real cost is settled afterwards.
- **OpenAI compatibility.** The unmodified OpenAI SDK works against the gateway, streaming included; the
  tests prove it by using the SDK itself.

**Core scope (about 8 hours):** the configuration, the ledger, the chat-completions endpoint with
streaming, aliases with fallback through `ResilientLLM`, per-key rate limits, the usage endpoint, tests
through the OpenAI SDK, and a README. **Extensions** (after the core): shared rate limits in Redis, a
Postgres ledger, caching, routing by cost or latency, an admin API; see the end of this guide.

**Reading path.** §7.2 (the OpenAI wire format, which the gateway speaks) and §7.4 (provider adapters and
`Fallback`); §11.12 (timeouts, retries with jitter, retry budgets, circuit breakers), §11.10 (rate
limiting), §11.4 (streaming), §11.14 (keys and principals) and §11.17 (cost).

---

## 1. Problem Statement

When teams call model providers directly, four problems appear together. **Keys spread**: provider keys
end up in many services and laptops, and revoking one breaks things nobody can list. **Spending is
unbounded**: a bug in one team's loop can spend a month's budget in an afternoon, and nobody sees it until
the invoice. **Outages propagate**: when a provider fails or rate-limits, every service that calls it
fails, each with its own half-finished retry logic. **Change is expensive**: moving from one model to
another means changing every caller.

The gateway must give every team one endpoint and one key per team, enforce a monthly budget and a
request rate per key, survive a provider outage by falling back to another target, and report spend per
key, while staying compatible with the SDKs the teams already use.

## 2. Business Use Case

A platform team runs the gateway for a company with a support assistant, a document-processing batch
job, and several internal tools. Each gets a key with its own aliases, rate limit and monthly budget. When
the primary provider has an incident, traffic for `fast` moves to the backup target within the same
request, and the response header says which target served it. Finance gets spend per team from the
ledger, priced with a versioned table, instead of reverse-engineering one invoice. When a better model
appears, the platform team changes the alias; no client code changes.

The value is control without friction: teams keep their SDK and change two settings; the company gains
one place for keys, limits, fallbacks and cost.

## 3. Functional Requirements

| # | Requirement | How this project meets it |
|---|---|---|
| FR1 | Speak the OpenAI chat-completions API, streaming included | `POST /v1/chat/completions`; the tests use the real OpenAI SDK |
| FR2 | Authenticate callers with the gateway's own keys | `Authorization: Bearer <key>`; the configuration stores only SHA-256 hashes |
| FR3 | Map aliases to ordered provider chains | `aliases` in the configuration; `ResilientLLM` tries targets in order |
| FR4 | Fall back when a provider fails, and stop calling a failing one | Retries with jitter, a retry budget and a circuit breaker per target (§11.12) |
| FR5 | Limit each key's request rate | A token bucket per key; `429` with `Retry-After` |
| FR6 | Stop each key at its monthly budget, even under concurrent requests | Reserve the worst case before the call, settle the real cost after; `429 insufficient_quota` |
| FR7 | Record every call's cost and who served it | The ledger's `calls` table, with the price-table version |
| FR8 | Reject what the gateway does not support, instead of ignoring it | Unknown request fields fail validation with `422` |
| FR9 | Show each key its models and spend | `GET /v1/models`, `GET /v1/usage` |

## 4. Non-Functional Requirements

| Requirement | How you set the target | How you check it |
|---|---|---|
| Overhead | The gateway's added latency, p95, measured against calling the provider directly | Lab 11.2's load test, with and without the gateway |
| Availability | Requests succeed while any target in the chain is healthy | Fault injection (Lab 11.3): the fallback test and a load test with the primary failing |
| Budget accuracy | Spend never exceeds a budget by more than one request's estimation error | The concurrency test, and a reconciliation of the ledger against provider invoices |
| Security | No provider key leaves the gateway; gateway keys are stored hashed | Configuration review; the secret scan of §13.3 |
| Compatibility | Official SDKs work unchanged | Tests through the OpenAI SDK, non-streaming and streaming |

## 5. System Architecture

```mermaid
flowchart TB
    C["Client with the OpenAI SDK:<br/>base URL + gateway key"] --> A["Authenticate:<br/>key hash → policy"]
    A --> L["Rate limit<br/>per key"]
    L --> B["Reserve the worst-case<br/>cost in the ledger"]
    B --> R["ResilientLLM for the alias:<br/>retries, breakers, fallback"]
    R --> P1["Primary target"]
    R -.->|"if the primary fails"| P2["Backup target"]
    P1 --> S["Settle the real cost;<br/>log the call"]
    P2 --> S
    S --> O["OpenAI-format response<br/>+ x-gateway-target"]
```
*Figure P7.1 — A request passes four checks before any provider is called, and the ledger is settled
with the real cost of whichever target served it.*

**Before the call.** The key's hash selects its policy: tenant, allowed aliases, rate and budget. A token
bucket admits or refuses the request. The ledger then reserves the request's worst-case cost: the input
estimated generously (one token per three characters), plus the maximum output tokens, both at the price
of the dearest target in the chain, since a fallback might use it.

**The call.** Each alias has a `ResilientLLM` (§11.12) built from shared routes: one route, and therefore
one circuit breaker, per target, so if two aliases use the same provider model, its failures count once.
A small wrapper, `Tagged`, stamps each completion with the target that produced it, so the gateway prices
the call correctly after a fallback.

**After the call.** The ledger replaces the reservation with the real cost, computed from the provider's
reported usage and the configured price, and logs the call. If every target fails, the reservation is
released and the client gets `503` with `Retry-After`.

## 6. Technology Stack

| Component | Choice | Why | Alternative |
|---|---|---|---|
| API | FastAPI, OpenAI chat-completions format | Every major SDK and many tools can talk to it (§7.2) | The Anthropic Messages format as a second front end |
| Provider clients | Chapter 11's `svc/llm.py`: `OpenAICompatLLM`, `AnthropicLLM`, `FakeLLM` | Errors already translated into retryable and non-retryable classes | LiteLLM's SDK (§7.5) |
| Resilience | Chapter 11's `ResilientLLM` | Retries, budgets, breakers and fallback, already tested in §11.12 | — |
| Ledger | SQLite, one conditional `UPDATE` per reservation | Atomic on one host with no extra service | Postgres, with the same statements (Extension 2) |
| Rate limits | An in-process token bucket per key | Enough for one replica | Redis buckets shared by all replicas (§11.10, Extension 1) |
| Off-the-shelf | — | Building it teaches what the products do | LiteLLM Proxy, or a managed gateway from your cloud provider; compare them in your ADR |

## 7. Database Schema

The ledger has two tables. `spend` holds one row per key and month, with settled and reserved amounts;
`calls` holds one row per request. Amounts are integers in micro-dollars, because a ledger must add up
exactly and repeated float additions drift; conveniently, a price in dollars per million tokens is the
same number as micro-dollars per token.

The schema is the `SCHEMA` string in `ledger.py` below. The statement that enforces the budget is a single
conditional update:

```sql
UPDATE spend SET reserved = reserved + :amount
WHERE key_id = :key AND month = :month AND settled + reserved + :amount <= :budget;
```

If it changes one row, the reservation succeeded; if it changes none, the budget would be exceeded. The
check and the write are one statement, so two concurrent requests cannot both read "enough left" and then
both spend it. The same statement works in Postgres (Extension 2), where it is atomic across replicas.

## 8. API Design

| Method and path | Body | Success | Errors |
|---|---|---|---|
| `POST /v1/chat/completions` | OpenAI format: `model` (an alias), `messages`, `max_tokens` or `max_completion_tokens`, `stream` | `200` completion or server-sent events; headers `x-gateway-target`, `x-gateway-cost-usd` | 401 unknown key, 403 alias not allowed, 422 unsupported field, 429 rate limit or budget (with `Retry-After`), 400 rejected by the provider, 503 every target failed |
| `GET /v1/models` | — | The aliases the key may use | 401 |
| `GET /v1/usage` | — | The key's spend, reservations and requests this month | 401 |

Errors use the OpenAI error shape (`{"error": {"message", "type", "code"}}`), so SDKs raise their usual
exceptions: a budget refusal arrives as `openai.RateLimitError` with type `insufficient_quota` and a
`Retry-After` that points to the start of the next month.

A session through the unmodified OpenAI SDK, in-process, with Chapter 11's `FakeLLM` playing two
providers. The backup target costs twice as much as the primary:

```python
"""example_sdk.py — a session with the gateway through the unmodified OpenAI SDK, in-process, with Chapter
11's FakeLLM playing two providers: a normal call, an outage of the primary, a budget running out."""
import random

import openai
from fastapi.testclient import TestClient
from openai import OpenAI

from gateway.app import create_app
from gateway.ledger import Ledger
from svc.llm import FakeLLM, Overloaded
from svc.reliability import ResilientLLM
from tests.test_gateway import CONFIG, HELLO, KEYS, NOW, no_sleep

fakes = {name: FakeLLM(name=name, ttft=0, per_token=0, output_tokens=12)
         for name in ("primary", "backup")}
app = create_app(CONFIG, Ledger(), lambda target: fakes[target.model], now=lambda: NOW,
                 chain=lambda routes: ResilientLLM(routes, rng=random.Random(0), sleep=no_sleep))
http = TestClient(app)


def ask(key: str, note: str) -> str:
    client = OpenAI(base_url="http://testserver/v1", api_key=KEYS[key], http_client=http, max_retries=0)
    try:
        raw = client.chat.completions.with_raw_response.create(model="chat", messages=HELLO, max_tokens=50)
        reply = raw.parse()
        print(f"{note:<28}{reply.usage.prompt_tokens} in / {reply.usage.completion_tokens} out, served by "
              f"{raw.headers['x-gateway-target']}, ${raw.headers['x-gateway-cost-usd']}")
        return ""
    except openai.RateLimitError as e:
        print(f"{note:<28}HTTP {e.status_code} {e.body['type']}, "
              f"Retry-After {e.response.headers['Retry-After']} s")
        return e.body["message"]


ask("team-a", "normal call")
fakes["primary"].faults = lambda: Overloaded("simulated outage")
for i in range(1, 7):
    ask("team-a", f"primary down, request {i}")
print(f"{'':<28}calls that reached the primary: {fakes['primary'].calls}")
fakes["primary"].faults = None
messages = {ask("tight", f"$0.001 budget, request {i}") for i in range(1, 13)} - {""}
print(f"{'':<28}error message: {messages.pop()}")
use = http.get("/v1/usage", headers={"Authorization": f"Bearer {KEYS['tight']}"}).json()
print(f"usage of key tight: spent ${use['spent_usd']:.6f} of ${use['budget_usd']}, "
      f"reserved ${use['reserved_usd']}, {use['requests']} requests")
```

Output:

```text
normal call                 6 in / 12 out, served by fake:primary, $0.000054
primary down, request 1     6 in / 12 out, served by fake:backup, $0.000108
primary down, request 2     6 in / 12 out, served by fake:backup, $0.000108
primary down, request 3     6 in / 12 out, served by fake:backup, $0.000108
primary down, request 4     6 in / 12 out, served by fake:backup, $0.000108
primary down, request 5     6 in / 12 out, served by fake:backup, $0.000108
primary down, request 6     6 in / 12 out, served by fake:backup, $0.000108
                            calls that reached the primary: 6
$0.001 budget, request 1    6 in / 12 out, served by fake:backup, $0.000108
$0.001 budget, request 2    6 in / 12 out, served by fake:backup, $0.000108
$0.001 budget, request 3    6 in / 12 out, served by fake:backup, $0.000108
$0.001 budget, request 4    6 in / 12 out, served by fake:backup, $0.000108
$0.001 budget, request 5    6 in / 12 out, served by fake:backup, $0.000108
$0.001 budget, request 6    6 in / 12 out, served by fake:backup, $0.000108
$0.001 budget, request 7    HTTP 429 insufficient_quota, Retry-After 1944000 s
$0.001 budget, request 8    HTTP 429 insufficient_quota, Retry-After 1944000 s
$0.001 budget, request 9    HTTP 429 insufficient_quota, Retry-After 1944000 s
$0.001 budget, request 10   HTTP 429 insufficient_quota, Retry-After 1944000 s
$0.001 budget, request 11   HTTP 429 insufficient_quota, Retry-After 1944000 s
$0.001 budget, request 12   HTTP 429 insufficient_quota, Retry-After 1944000 s
                            error message: the monthly budget of key tight is used up
usage of key tight: spent $0.000648 of $0.001, reserved $0.0, 6 requests
```

Three behaviours deserve a sentence each. During the outage, the primary received five failing calls and
then none: its circuit breaker opened, and later requests went straight to the backup. After the primary
recovered, requests still went to the backup and paid its price, because the breaker waits for its
cool-down (10 seconds by default) before letting a probe through; a fallback has a cost, and the ledger
shows it. And the `$0.001` budget refused the seventh request with \$0.000352 still unspent, because the
reservation for the worst case (here 444 micro-dollars) no longer fitted. A gateway refuses on what a
request might cost, not on what it will cost.

## 9. Folder Structure

```text
gateway/
├── gateway/
│   ├── config.py          aliases, targets, prices, key policies; validated at start-up
│   ├── ledger.py          spend per key and month: reserve, settle, usage
│   ├── app.py             the OpenAI-compatible endpoint, streaming, limits, errors
│   └── main.py            wiring from a configuration file and environment variables
├── svc/                   Chapter 11's llm.py and reliability.py, unchanged
├── tests/test_gateway.py  through the real OpenAI SDK, with FakeLLM providers
├── examples/gateway.json  an example configuration
├── example_sdk.py         the session in §8
├── pyproject.toml, uv.lock
└── README.md
```

## 10. Step-by-Step Implementation

The hours are a plan for the core scope, not a measurement.

1. **Configuration (1 h).** The Pydantic models and their start-up validation: aliases with targets,
   prices for every target, keys stored as hashes.
2. **Ledger (1.5 h).** The two tables, the conditional reservation, settlement, usage; the concurrency
   test with 50 threads.
3. **The endpoint (2 h).** Authentication, rate limit, reservation, `ResilientLLM` per alias with shared
   routes, the `Tagged` wrapper, the OpenAI response format, error shapes.
4. **Streaming (1.5 h).** Fallback before the first byte, server-sent events in the OpenAI chunk format, a
   final usage chunk, settlement when the stream ends or the client leaves.
5. **Tests and the SDK session (1 h).** The suite in §12, then the session in §8.
6. **Document (1 h).** README with the configuration format, the error table, a capacity measurement with
   Lab 11.2, and an ADR comparing your gateway with an off-the-shelf one.

## 11. Important Code Examples

**The configuration.** Validation happens once, at start-up: a misconfigured gateway should fail to start,
not fail a user's request.

```python
"""config.py — what the gateway serves and to whom: model aliases with their fallback chains, a versioned
price table, and API keys with their budgets. Validation fails at start-up, not on a user's request: an
alias that names an unpriced model would make spend impossible to control, so it is refused."""
import hashlib
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Target(BaseModel):
    provider: Literal["openai", "anthropic", "fake"]
    model: str
    base_url: str | None = None           # for OpenAI-compatible servers: vLLM, llama.cpp, Ollama, ...
    api_key_env: str | None = None        # the environment variable holding this provider's key

    @property
    def id(self) -> str:
        return f"{self.provider}:{self.model}"


class Price(BaseModel):                   # USD per million tokens
    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float | None = Field(default=None, ge=0)     # None: billed like input
    cache_write: float | None = Field(default=None, ge=0)


class KeyPolicy(BaseModel):
    key_id: str                           # logged and shown; the key itself never is
    key_sha256: str                       # the hash of the key, so the config file holds no secret
    tenant: str
    aliases: list[str] = Field(min_length=1)
    monthly_budget_usd: float = Field(gt=0)
    requests_per_minute: int = Field(gt=0)


class Config(BaseModel):
    price_version: str                    # recorded with every cost, because prices change
    prices: dict[str, Price]              # by target id, e.g. "openai:gpt-5-mini"
    aliases: dict[str, list[Target]]      # tried in order: the first is the primary
    keys: list[KeyPolicy]
    max_output_tokens: int = Field(default=4096, gt=0)

    @model_validator(mode="after")
    def check(self) -> "Config":
        for alias, targets in self.aliases.items():
            if not targets:
                raise ValueError(f"alias {alias!r} has no targets")
            if unpriced := [t.id for t in targets if t.id not in self.prices]:
                raise ValueError(f"alias {alias!r} uses unpriced models {unpriced}")
        for key in self.keys:
            if unknown := set(key.aliases) - set(self.aliases):
                raise ValueError(f"key {key.key_id!r} allows unknown aliases {sorted(unknown)}")
        return self

    def key_for(self, presented: str) -> KeyPolicy | None:
        digest = hashlib.sha256(presented.encode()).hexdigest()
        return next((k for k in self.keys if k.key_sha256 == digest), None)
```

**The ledger.**

```python
"""ledger.py — spend per API key per month. A request reserves its worst-case cost before the model call
and settles the actual cost afterwards, so concurrent requests cannot together overspend a budget. The
check and the reservation are one conditional UPDATE, which is atomic in SQLite and in Postgres alike.
Amounts are integer micro-dollars: sums of floats drift, and a ledger must add up exactly."""
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS spend (
    key_id    TEXT NOT NULL,
    month     TEXT NOT NULL,                       -- '2026-12'
    settled   INTEGER NOT NULL DEFAULT 0,          -- micro-USD
    reserved  INTEGER NOT NULL DEFAULT 0,          -- micro-USD held by requests in flight
    requests  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (key_id, month)
);
CREATE TABLE IF NOT EXISTS calls (
    at            REAL NOT NULL,
    key_id        TEXT NOT NULL,
    alias         TEXT NOT NULL,
    target        TEXT NOT NULL,                   -- who served it, after any fallback
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_micro    INTEGER NOT NULL,
    price_version TEXT NOT NULL,
    outcome       TEXT NOT NULL                    -- ok | client_disconnected | failed
);
"""


def micro(usd: float) -> int:
    return round(usd * 1_000_000)


class Ledger:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)   # autocommit
        self.lock = threading.Lock()                # one connection shared by threads: serialize its use
        self.db.executescript(SCHEMA)

    def reserve(self, key_id: str, month: str, amount: int, budget: int) -> bool:
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO spend (key_id, month) VALUES (?, ?)", (key_id, month))
            cursor = self.db.execute(
                "UPDATE spend SET reserved = reserved + ? "
                "WHERE key_id = ? AND month = ? AND settled + reserved + ? <= ?",
                (amount, key_id, month, amount, budget))
            return cursor.rowcount == 1

    def settle(self, key_id: str, month: str, reserved: int, actual: int, *, alias: str, target: str,
               input_tokens: int, output_tokens: int, price_version: str, outcome: str) -> None:
        with self.lock:
            self.db.execute("BEGIN")
            self.db.execute("UPDATE spend SET reserved = reserved - ?, settled = settled + ?, "
                            "requests = requests + 1 WHERE key_id = ? AND month = ?",
                            (reserved, actual, key_id, month))
            self.db.execute("INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (time.time(), key_id, alias, target, input_tokens, output_tokens, actual,
                             price_version, outcome))
            self.db.execute("COMMIT")

    def usage(self, key_id: str, month: str) -> tuple[int, int, int]:
        """(settled, reserved, requests) for one key and month."""
        with self.lock:
            row = self.db.execute("SELECT settled, reserved, requests FROM spend "
                                  "WHERE key_id = ? AND month = ?", (key_id, month)).fetchone()
        return row or (0, 0, 0)
```

**The gateway.**

```python
"""app.py — an OpenAI-compatible gateway: clients keep their SDK and change only the base URL and the key.
Every request is authenticated, rate-limited, checked against its key's monthly budget, sent along its
alias's provider chain with retries, circuit breakers and fallback (Chapter 11's ResilientLLM), priced
from the configured table, and settled in the ledger."""
import json
import math
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Literal

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from gateway.config import Config, KeyPolicy, Price, Target
from gateway.ledger import Ledger, micro
from svc.llm import LLM, BadRequest, Completion, LLMError, Usage
from svc.reliability import ResilientLLM, Route

FINISH = {"stop": "stop", "length": "length", "refusal": "content_filter"}


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=200_000)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")      # an unsupported parameter is an error, never ignored
    model: str
    messages: list[Message] = Field(min_length=1, max_length=200)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False


@dataclass
class Tagged:
    """A provider client whose completions record which configured target served them."""
    target: str
    llm: LLM

    @property
    def name(self) -> str:
        return self.target

    async def complete(self, messages: list[dict], *, max_tokens: int) -> Completion:
        completion = await self.llm.complete(messages, max_tokens=max_tokens)
        completion.provider = self.target
        return completion

    async def stream(self, messages: list[dict], *, max_tokens: int):
        inner = aiter(self.llm.stream(messages, max_tokens=max_tokens))
        try:
            async for event in inner:
                if isinstance(event, Completion):
                    event.provider = self.target
                yield event
        finally:
            await inner.aclose()


def cost_micro(price: Price, u: Usage) -> int:
    """A price in USD per million tokens is the same number as micro-dollars per token."""
    read = price.input if price.cache_read is None else price.cache_read
    write = price.input if price.cache_write is None else price.cache_write
    return math.ceil(u.input_tokens * price.input + u.output_tokens * price.output
                     + u.cache_read_tokens * read + u.cache_write_tokens * write)


def worst_case_micro(prices: list[Price], messages: list[Message], max_tokens: int) -> int:
    """Reserve for the dearest target in the chain, with a generous token estimate: one token per three
    characters. Settling replaces it with the real figure."""
    input_tokens = sum(len(m.content) // 3 + 8 for m in messages)
    per_input = max(max(p.input, p.cache_write or 0) for p in prices)
    return math.ceil(input_tokens * per_input + max_tokens * max(p.output for p in prices))


def error(status: int, kind: str, message: str, retry_after: float | None = None) -> JSONResponse:
    headers = {"Retry-After": str(math.ceil(retry_after))} if retry_after else None
    return JSONResponse({"error": {"message": message, "type": kind, "code": kind}}, status, headers=headers)


class RequestLimiter:
    """Requests per minute per key: a token bucket in this process. With several replicas, use the Redis
    version of §11.10 so that every replica draws from the same bucket."""
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock, self.buckets = clock, {}

    def wait(self, key_id: str, per_minute: int) -> float:
        """0.0 if the request is admitted, else the seconds until one would be."""
        now = self.clock()
        tokens, last = self.buckets.get(key_id, (float(per_minute), now))
        tokens = min(per_minute, tokens + (now - last) * per_minute / 60)
        admitted = tokens >= 1
        self.buckets[key_id] = (tokens - 1 if admitted else tokens, now)
        return 0.0 if admitted else (1 - tokens) * 60 / per_minute


def create_app(config: Config, ledger: Ledger, client_for: Callable[[Target], LLM], *,
               chain: Callable[[list[Route]], ResilientLLM] = ResilientLLM,
               limiter: RequestLimiter | None = None,
               now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> FastAPI:
    app = FastAPI(title="gateway", version="1.0")
    limiter = limiter or RequestLimiter()
    routes: dict[str, Route] = {}                  # one route, and one circuit breaker, per target

    def route(target: Target) -> Route:
        if target.id not in routes:
            routes[target.id] = Route(Tagged(target.id, client_for(target)))
        return routes[target.id]

    chains = {alias: chain([route(t) for t in targets]) for alias, targets in config.aliases.items()}

    def caller(authorization: str) -> KeyPolicy | None:
        return config.key_for(authorization.removeprefix("Bearer ").strip())

    def seconds_to_next_month() -> float:
        t = now()
        first = datetime(t.year + t.month // 12, t.month % 12 + 1, 1, tzinfo=timezone.utc)
        return (first - t).total_seconds()

    @app.post("/v1/chat/completions")
    async def chat(body: ChatCompletionRequest, authorization: str = Header(default="")):
        key = caller(authorization)
        if key is None:
            return error(401, "invalid_api_key", "unknown API key")
        if body.model not in key.aliases:
            return error(403, "model_not_allowed", f"this key may not use {body.model!r}")
        if wait := limiter.wait(key.key_id, key.requests_per_minute):
            return error(429, "rate_limit_exceeded", "too many requests for this key", wait)
        max_tokens = min(body.max_completion_tokens or body.max_tokens or config.max_output_tokens,
                         config.max_output_tokens)
        prices = [config.prices[t.id] for t in config.aliases[body.model]]
        held, month = worst_case_micro(prices, body.messages, max_tokens), now().strftime("%Y-%m")
        if not ledger.reserve(key.key_id, month, held, micro(key.monthly_budget_usd)):
            return error(429, "insufficient_quota", f"the monthly budget of key {key.key_id} is used up",
                         seconds_to_next_month())
        settle = partial(ledger.settle, key.key_id, month, held, alias=body.model,
                         price_version=config.price_version)
        messages, cid = [m.model_dump() for m in body.messages], f"chatcmpl-{uuid.uuid4().hex[:24]}"

        def failed(e: LLMError) -> JSONResponse:
            settle(0, target="-", input_tokens=0, output_tokens=0, outcome="failed")    # release the hold
            if isinstance(e, BadRequest):
                return error(400, "invalid_request_error", str(e))
            return error(503, "service_unavailable", "every provider for this model failed",
                         e.retry_after or 5)

        if not body.stream:
            try:
                c = await chains[body.model].complete(messages, max_tokens=max_tokens)
            except LLMError as e:
                return failed(e)
            cost = cost_micro(config.prices[c.provider], c.usage)
            settle(cost, target=c.provider, input_tokens=c.usage.input_tokens,
                   output_tokens=c.usage.output_tokens, outcome="ok")
            return JSONResponse(completion_body(cid, body.model, c), headers={
                "x-gateway-target": c.provider, "x-gateway-cost-usd": f"{cost / 1e6:.6f}"})

        events = aiter(chains[body.model].stream(messages, max_tokens=max_tokens))
        try:
            first = await anext(events)            # fallbacks happen here, before any byte is sent
        except LLMError as e:
            return failed(e)
        dearest = Price(input=max(p.input for p in prices), output=max(p.output for p in prices))
        return StreamingResponse(relay(cid, body.model, first, events, settle, dearest),
                                 media_type="text/event-stream")

    async def relay(cid: str, alias: str, first, events: AsyncIterator, settle,
                    dearest: Price) -> AsyncIterator[str]:
        parts, final, outcome = [], None, "client_disconnected"
        try:
            event = first
            while True:
                if isinstance(event, Completion):
                    final = event
                    break
                parts.append(event)
                yield sse(chunk(cid, alias, {"content": event}, None))
                event = await anext(events)
            yield sse(chunk(cid, alias, {}, FINISH.get(final.finish_reason, "stop")))
            yield sse({**chunk(cid, alias, {}, None), "choices": [], "usage": usage_body(final.usage)})
            yield "data: [DONE]\n\n"
            outcome = "ok"
        except LLMError as e:                       # after the first token the client has seen text
            outcome = "failed"
            yield sse({"error": {"message": str(e), "type": "provider_error", "code": "provider_error"}})
        finally:
            if final:
                target, usage = final.provider, final.usage
                cost = cost_micro(config.prices[target], usage)
            else:                                   # cut short: estimate what was produced, at the top price
                target, usage = "?", Usage(0, math.ceil(len("".join(parts)) / 3))
                cost = cost_micro(dearest, usage)
            settle(cost, target=target, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                   outcome=outcome)
            await events.aclose()

    @app.get("/v1/models")
    async def models(authorization: str = Header(default="")):
        key = caller(authorization)
        if key is None:
            return error(401, "invalid_api_key", "unknown API key")
        return {"object": "list", "data": [{"id": a, "object": "model", "owned_by": "gateway"}
                                           for a in key.aliases]}

    @app.get("/v1/usage")
    async def usage(authorization: str = Header(default="")):
        key = caller(authorization)
        if key is None:
            return error(401, "invalid_api_key", "unknown API key")
        month = now().strftime("%Y-%m")
        settled, reserved, requests = ledger.usage(key.key_id, month)
        return {"key_id": key.key_id, "month": month, "spent_usd": settled / 1e6,
                "reserved_usd": reserved / 1e6, "budget_usd": key.monthly_budget_usd, "requests": requests}

    return app


def usage_body(u: Usage) -> dict:
    prompt = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
    return {"prompt_tokens": prompt, "completion_tokens": u.output_tokens,
            "total_tokens": prompt + u.output_tokens}


def completion_body(cid: str, alias: str, c: Completion) -> dict:
    return {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": alias,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": c.text},
                         "finish_reason": FINISH.get(c.finish_reason, "stop")}],
            "usage": usage_body(c.usage)}


def chunk(cid: str, alias: str, delta: dict, finish: str | None) -> dict:
    return {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": alias,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"
```

Four decisions in this file matter beyond this project:

- **Fallback happens before the first byte.** For streaming, the handler pulls the first event before it
  creates the response, so a failure there can still become a `503` or move to the backup target. After
  the first token the client has seen text, and a failure is reported inside the stream, as §11.4
  explains.
- **A stream cut short is still charged.** If the client disconnects, the provider has generated tokens
  anyway; the gateway estimates them from the text produced and charges the dearest price in the chain.
- **The budget can be exceeded by one estimate's error.** Settlement records the real cost even if it is
  above the reservation. The generous input estimate keeps this rare; reconcile the ledger against
  invoices to find out how rare.
- **The client never sees provider names unless you choose to show them.** Here the `x-gateway-target`
  header shows them because internal teams need to know when a fallback served them, for example because
  the backup is a weaker model.

`main.py` builds a client per target from the configuration: `AnthropicLLM` or `OpenAICompatLLM` (any
OpenAI-compatible server, such as Chapter 7's local server, vLLM or a hosted API), with each provider's
key read from the environment variable the target names. `examples/gateway.json` shows the format:

```json
{
  "price_version": "2026-12-09: Claude prices as in Chapter 11's table (§11.17); local model at zero",
  "prices": {
    "anthropic:claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "anthropic:claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "openai:qwen2.5-0.5b-instruct": {"input": 0.0, "output": 0.0}
  },
  "aliases": {
    "fast": [
      {"provider": "anthropic", "model": "claude-haiku-5-5", "api_key_env": "ANTHROPIC_API_KEY"},
      {"provider": "openai", "model": "qwen2.5-0.5b-instruct", "base_url": "http://127.0.0.1:8001/v1"}
    ],
    "smart": [
      {"provider": "anthropic", "model": "claude-sonnet-5-5", "api_key_env": "ANTHROPIC_API_KEY"}
    ]
  },
  "keys": [
    {"key_id": "support-team", "tenant": "support", "aliases": ["fast", "smart"],
     "key_sha256": "1d45bcd5b01837273344ebb1e7f6db5ade5c7353fbc26e0c7f6e7389d6ebe2a5",
     "monthly_budget_usd": 200, "requests_per_minute": 120},
    {"key_id": "batch-jobs", "tenant": "analytics", "aliases": ["fast"],
     "key_sha256": "8f078296bf7b2147beb44cba4157eb2d2f37d47db88a42506105e8608639baa3",
     "monthly_budget_usd": 50, "requests_per_minute": 30}
  ]
}
```

## 12. Testing Strategy

| Layer | What it proves | Runs |
|---|---|---|
| Compatibility | The OpenAI SDK works unchanged, non-streaming and streaming, and reads usage and headers | Every commit, seconds |
| Resilience | Fallback serves from the backup; the breaker stops calls to a failing primary; all targets down gives `503` and releases the reservation | Every commit |
| Money | Costs are computed from usage and prices exactly; the budget refuses with the right `Retry-After`; 50 concurrent reservations never exceed a budget | Every commit |
| Admission | Unknown keys, disallowed aliases, unsupported fields and excess rates are refused with the right status | Every commit |
| Load and faults | Overhead and behaviour under load with a failing primary | Lab 11.2 and Lab 11.3, before releases |

`FakeLLM` with zero latency stands in for the providers; its `faults` hook injects outages. Retries use a
no-op sleep and a seeded random generator, so the suite is fast and deterministic.

```python
"""Gateway tests: the real OpenAI SDK talks to the app in-process, and Chapter 11's FakeLLM plays the
providers."""
import hashlib
import random
import threading
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from pydantic import ValidationError

from gateway.app import RequestLimiter, create_app
from gateway.config import Config, KeyPolicy, Price, Target
from gateway.ledger import Ledger
from svc.llm import FakeLLM, Overloaded
from svc.reliability import ResilientLLM

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
KEYS = {"team-a": "sk-test-team-a", "tight": "sk-test-tight", "slow": "sk-test-slow"}


def policy(key_id: str, **overrides) -> KeyPolicy:
    fields = {"key_id": key_id, "key_sha256": hashlib.sha256(KEYS[key_id].encode()).hexdigest(),
              "tenant": key_id, "aliases": ["chat"], "monthly_budget_usd": 1.0, "requests_per_minute": 100}
    return KeyPolicy(**{**fields, **overrides})


CONFIG = Config(
    price_version="test-2026-12",
    prices={"fake:primary": Price(input=1.0, output=4.0), "fake:backup": Price(input=2.0, output=8.0)},
    aliases={"chat": [Target(provider="fake", model="primary"), Target(provider="fake", model="backup")],
             "backup-only": [Target(provider="fake", model="backup")]},
    keys=[policy("team-a"), policy("tight", monthly_budget_usd=0.001),
          policy("slow", requests_per_minute=2)])


async def no_sleep(_: float) -> None:
    pass


@pytest.fixture
def fakes():
    return {name: FakeLLM(name=name, ttft=0, per_token=0, output_tokens=12)
            for name in ("primary", "backup")}


@pytest.fixture
def gateway(fakes):
    ledger = Ledger()
    app = create_app(CONFIG, ledger, lambda target: fakes[target.model],
                     chain=lambda routes: ResilientLLM(routes, rng=random.Random(0), sleep=no_sleep),
                     limiter=RequestLimiter(clock=lambda: 0.0), now=lambda: NOW)   # a frozen clock
    return TestClient(app), ledger


def sdk(client: TestClient, key: str) -> OpenAI:
    return OpenAI(base_url="http://testserver/v1", api_key=KEYS[key], http_client=client, max_retries=0)


HELLO = [{"role": "user", "content": "Please summarize the attached meeting notes"}]


def test_the_openai_sdk_works_unchanged(gateway):
    client, ledger = gateway
    raw = sdk(client, "team-a").chat.completions.with_raw_response.create(model="chat", messages=HELLO,
                                                                            max_tokens=50)
    reply = raw.parse()
    assert reply.choices[0].message.content and reply.usage.completion_tokens == 12
    assert raw.headers["x-gateway-target"] == "fake:primary"
    cost = 6 * 1.0 + 12 * 4.0                                   # 6 input words, 12 output, in micro-USD
    assert raw.headers["x-gateway-cost-usd"] == f"{cost / 1e6:.6f}"
    assert ledger.usage("team-a", "2026-12") == (cost, 0, 1)    # settled, nothing left reserved


def test_fallback_and_the_circuit_breaker(gateway, fakes):
    client, _ = gateway
    fakes["primary"].faults = lambda: Overloaded("primary is down")
    targets = [sdk(client, "team-a").chat.completions.with_raw_response.create(
        model="chat", messages=HELLO, max_tokens=50).headers["x-gateway-target"] for _ in range(6)]
    assert targets == ["fake:backup"] * 6
    assert fakes["primary"].calls == 5                          # then the breaker opened: no more calls


def test_the_budget_is_reserved_settled_and_enforced(gateway):
    client, ledger = gateway
    headers = {"Authorization": f"Bearer {KEYS['tight']}"}
    body = {"model": "chat", "messages": HELLO, "max_tokens": 50}
    statuses = [client.post("/v1/chat/completions", json=body, headers=headers) for _ in range(20)]
    ok = [r for r in statuses if r.status_code == 200]
    refused = statuses[len(ok)]
    assert refused.status_code == 429 and refused.json()["error"]["type"] == "insufficient_quota"
    assert refused.headers["Retry-After"] == str(int((datetime(2027, 1, 1, tzinfo=timezone.utc) - NOW)
                                                      .total_seconds()))
    settled, reserved, requests = ledger.usage("tight", "2026-12")
    assert settled == sum(round(float(r.headers["x-gateway-cost-usd"]) * 1e6) for r in ok) <= 1000
    assert reserved == 0 and requests == len(ok)


def test_concurrent_reservations_never_overspend():
    ledger, wins = Ledger(), []
    threads = [threading.Thread(target=lambda: wins.append(ledger.reserve("k", "2026-12", 300, 1000)))
               for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(wins) == 3 and ledger.usage("k", "2026-12") == (0, 900, 0)


def test_rate_limit_answers_with_retry_after(gateway):
    client, _ = gateway
    headers = {"Authorization": f"Bearer {KEYS['slow']}"}
    body = {"model": "chat", "messages": HELLO, "max_tokens": 5}
    codes = [client.post("/v1/chat/completions", json=body, headers=headers) for _ in range(3)]
    assert [r.status_code for r in codes] == [200, 200, 429] and codes[2].headers["Retry-After"] == "30"


def test_requests_that_must_be_refused(gateway):
    client, _ = gateway
    good = {"Authorization": f"Bearer {KEYS['team-a']}"}
    body = {"model": "chat", "messages": HELLO}
    assert client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer nope"}
                       ).status_code == 401
    assert client.post("/v1/chat/completions", json={**body, "model": "backup-only"}, headers=good
                       ).status_code == 403
    assert client.post("/v1/chat/completions", json={**body, "temperature": 2}, headers=good
                       ).status_code == 422                     # unsupported parameters are not ignored
    assert [m["id"] for m in client.get("/v1/models", headers=good).json()["data"]] == ["chat"]


def test_streaming_through_the_sdk(gateway, fakes):
    client, ledger = gateway
    stream = sdk(client, "team-a").chat.completions.create(model="chat", messages=HELLO, max_tokens=50,
                                                            stream=True)
    chunks = list(stream)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text.split() == ("summarize the attached meeting notes " * 3).split()[:12]   # the fake echoes
    assert chunks[-1].usage.completion_tokens == 12
    assert ledger.usage("team-a", "2026-12") == (6 * 1 + 12 * 4, 0, 1)


def test_all_providers_down_is_a_503_and_releases_the_hold(gateway, fakes):
    client, ledger = gateway
    for fake in fakes.values():
        fake.faults = lambda: Overloaded("down")
    r = client.post("/v1/chat/completions", json={"model": "chat", "messages": HELLO},
                    headers={"Authorization": f"Bearer {KEYS['team-a']}"})
    assert r.status_code == 503 and "Retry-After" in r.headers
    assert ledger.usage("team-a", "2026-12") == (0, 0, 1)


def test_config_refuses_unpriced_models():
    with pytest.raises(ValidationError, match="unpriced"):
        Config(price_version="v", prices={}, aliases={"chat": [Target(provider="fake", model="x")]}, keys=[])
```

```bash
uv run pytest -q
```

Output:

```text
.........                                                                [100%]
9 passed in 5.32s
exit status 0
```

As in P2 and P3, we broke each protection on purpose to check that a test notices: removing the budget
condition from the reservation, not releasing the reservation when every target fails, ignoring unknown
fields and skipping the rate limit each made at least one test fail.

## 13. Deployment Architecture

```mermaid
flowchart TB
    T["Teams' services<br/>(OpenAI SDK)"] --> LB["Load balancer, TLS"]
    LB --> G["Gateway replicas"]
    G --> RD[("Redis: rate-limit<br/>buckets")]
    G --> PG[("Postgres: ledger")]
    G --> P["Providers: hosted APIs,<br/>self-hosted vLLM"]
    G -.-> O["Metrics and logs by key,<br/>alias and target"]
```
*Figure P7.2 — Production deployment with several replicas: the buckets and the ledger move out of the
process so that every replica enforces the same limits and budgets.*

One replica with SQLite and in-process buckets is the core scope, and it is correct on one host. With
several replicas, the rate limits must move to Redis (the `TenantLimits` of §11.10) and the ledger to
Postgres, or each replica enforces its own copy of every limit. Provider keys come from a secret store
(§11.15). Export metrics labeled by key, alias and target (§11.18): requests, errors, fallbacks, breaker
state, latency and cost. An alert on "fallback rate above normal" catches a provider incident before
users report it.

## 14. Performance Considerations

- **The gateway is on every request's path.** Its own work is small (a hash, a bucket, two short database
  statements), so measure its overhead with Lab 11.2 and keep it a small fraction of model latency.
- **Use async clients end to end.** `svc`'s clients are async, so one replica serves many concurrent
  requests while they wait on providers (§11.3).
- **The ledger's write rate equals the request rate.** SQLite serializes writes; at high rates use
  Postgres, or batch the `calls` rows while keeping the reservation statement per request.
- **Breakers save time during outages.** Without them, every request would wait for the failing primary's
  timeouts before falling back.

## 15. Security Considerations

- **Provider keys never leave the gateway**, and the gateway's own keys are stored as hashes; a leaked
  configuration file exposes no secret.
- **Budgets and rate limits are security controls.** A stolen gateway key can spend at most one key's
  budget at one key's rate; revoke it by removing its hash.
- **Do not log prompts by default.** Log key, alias, target, tokens and cost; prompts and completions can
  contain personal data (§11.16), so log them only with a retention policy.
- **Refuse unsupported parameters.** Ignoring them silently lets a client believe a setting (a JSON
  schema, a tool definition) was applied when it was not.
- **Tenants share providers, not data.** The gateway forwards each request on its own; if you add caching
  (Extension 3), scope cache keys by tenant, as §11.6 does.

## 16. Evaluation Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| Added latency (p50, p95) | Gateway end-to-end minus the provider's time | The price every team pays for the gateway |
| Availability during an injected outage | Share of requests answered while the primary fails | Whether fallback works under load |
| Fallback rate | Share of requests served by a non-primary target | An early signal of provider trouble, and a cost driver |
| Budget accuracy | Largest overshoot of settled spend over a budget, and the ledger against the invoice | Whether the money controls can be trusted |
| Refusals by reason | 401, 403, 422, 429 rate, 429 budget, 503 | Misconfigured clients versus real limits |

## 17. Resume-Ready Project Description

Fill the brackets with your own measured values; the formats follow §13.4.

```text
One line
  Built an OpenAI-compatible LLM gateway with provider fallback, per-key rate limits and a budget ledger
  that reserves worst-case cost; under an injected primary outage it served [X]% of [N] requests, adding
  [Y] ms p95 overhead.

One paragraph
  Teams were calling model providers directly, with scattered keys, no spending limits and outages that
  hit every service. I built a gateway that speaks the OpenAI API, maps aliases to provider chains with
  retries, circuit breakers and fallback, enforces per-key rate limits, and stops each key at its monthly
  budget by reserving worst-case cost in a single atomic statement. Tests drive it through the unmodified
  OpenAI SDK; under load with the primary failing, [result]. [link]
```

Two-minute version: the problem of direct provider access (20 s); the design, aliases, fallback chains,
reserve-then-settle (40 s); the hardest bug class, concurrent overspend, and how one statement prevents
it (30 s); the measured overhead and availability, and what you would add next (30 s).

## Extensions

1. **Shared rate limits** in Redis with `TenantLimits` (§11.10), including token-per-minute limits next to
   request limits.
2. **A Postgres ledger** with the same statements, and a monthly reconciliation against provider invoices.
3. **Caching** with Chapter 11's exact cache (§11.6), scoped by tenant, and cache hits recorded in the
   ledger at zero cost.
4. **Routing by cost or latency**: send a request to the cheapest healthy target that meets the alias's
   latency objective, using the metrics you already export.
5. **An admin API** to issue and revoke keys and change budgets without a restart, with an audit log.
6. **The Anthropic Messages format** as a second front end, reusing the same ledger and chains.

## Key Takeaways

- A gateway gives teams one endpoint and gives the company one place for keys, limits, fallbacks and cost.
- Reserve the worst-case cost before calling and settle the real cost after; make the budget check and the
  reservation one atomic statement.
- Price every target at start-up, in integer micro-dollars, with a versioned price table.
- Fall back before the first byte of a stream; after it, report failures inside the stream.
- A fallback and an open breaker both cost money; make the serving target visible and measured.

## References

- Course sections: §7.2, §7.4, §7.5, §11.3, §11.4, §11.6, §11.10, §11.12, §11.14–11.18, §13.3–13.4; Labs
  11.2, 11.3; Chapter 11's `svc` package.
- OpenAI API reference, *Chat Completions*: https://platform.openai.com/docs/api-reference/chat
