# Project P4 — Multi-Agent Workflow Automation

> **Level:** advanced · **Core scope:** 10–12 hours, roadmap week 30 (extension) · **Prerequisites:**
> [P3](P3_Agentic_RAG.md), [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md) (§9.1, §9.3, §9.9–9.14,
> §9.16), [Chapter 4](../04_Prompt_Engineering.md) (§4.5) · **You ship:** a purchase-request workflow in
> which three narrow agents read the request, find the vendor and brief the approver, while code decides
> who must approve, places the order and sends the email; runs that wait days for a person and survive
> restarts without acting twice; and an evaluation that scores each step on labelled requests.

---

## Project at a Glance

> **In plain words.** In most companies a request such as "3 Dell monitors for the new hires, \$420 each"
> passes through several hands: someone reads it, asks for what is missing, finds the vendor, checks the
> budget and the approval rules, waits for a manager, places the order and tells the requester. You
> automate that path. Models do the reading and the matching; code decides who must approve and does
> every write; and the workflow waits for people without losing its place or acting twice.

"Multi-agent" in this project does not mean a supervisor agent handing work to other agents. Chapter 9
tried that design on the shop's requests: the supervisor routed all 24 of them to the same specialist,
and the split's small gain came from shorter tool lists rather than from the agents cooperating
(§9.12). Splitting pays when the parts need different context, tools and permissions, and the path
between them is known in advance. A purchase request is that case. The intake agent sees only the
request's text and has no tools. The vendor agent has two read-only tools, one of them bound to the
request's cost center. The brief writer sees only facts the code has checked. None of them can write
anything. The path from one to the next is a graph in code (§9.1).

**Core scope (10–12 hours):** the three agents with their rules, the approval policy, the graph with
its checkpoint and its inbox of tasks for people, idempotent writes, the API, tests with a scripted
model, and one evaluation run on 30–50 labelled requests with your model. **Extensions** (after the
core): a single-agent baseline, Postgres and a worker queue, approval with edits, parallel quotes, an
MCP server for the ERP tools; see the end of this guide.

**Reading path.** §9.1 (workflows against agents), §9.9 (checkpoints and at-least-once execution),
§9.10–9.11 (LangGraph, interrupts and human approval), §9.12 (multi-agent systems and hand-overs),
§9.13 (human-in-the-loop design), §9.14 (evaluating agents), §9.16 (agent security), and §4.5
(structured output, validation and retry).

---

## 1. Problem Statement

Purchase requests arrive as free text. Most are routine, and most of the time they take is spent
waiting: for a missing detail, for someone to find the vendor in the approved list, for an approver who
is in meetings. The work is easy to describe and easy to get wrong in ways that matter:

- an order placed without the approval the policy requires, or approved by the person who asked for it;
- an order to a vendor that is blocked, or not yet approved;
- a total computed wrongly, or a price the requester never stated;
- a second purchase order, or a second email, after a retry or a restart;
- an approval that waits forever, or a request lost when a server is redeployed.

Models help with two parts of this: reading a request written in everyday language, and matching what
the requester wrote ("Dell", "our usual supplier") to a vendor record. They must not compute totals,
choose approvers or write to the ERP. The project builds the workflow so that each of the failures above
is prevented in code, and then measures how often the model-driven steps get their part right.

## 2. Business Use Case

The users are requesters, who want what they asked for without chasing it; approvers (cost-center
managers and a finance group), who want to decide quickly with the facts in front of them; and
procurement, which owns the vendor list and the policy and answers for every order in an audit.

The value is speed on routine requests and consistency on all of them: the same rule applied every
time, and a record of who approved what. The business question has two parts with different bars. The
model-driven steps (reading the request, finding the vendor) need an accuracy you measure and improve.
The policy needs **zero** violations: an order without its approval is not a quality problem but a
control failure, so the policy lives in code and an independent audit checks it again (see Security
Considerations).

## 3. Functional Requirements

| # | Requirement | How this project meets it |
|---|---|---|
| FR1 | Read a free-text request into typed lines (description, quantity, unit price), the vendor as written and the cost center | Intake agent with a JSON schema; Pydantic validation; one retry that shows the model its error (§4.5) |
| FR2 | Never guess a price, vendor or cost center | Missing details become a question to the requester; at most two rounds, then the request closes with a message |
| FR3 | The total is exact | Computed in code from the lines, in integer cents |
| FR4 | Find the vendor in the approved list, including "our usual supplier" | Vendor agent with `search_vendors` and `recent_vendors` (bound to the request's cost center); its choice must come from a tool result |
| FR5 | Route by policy | `policy.route`: automatic up to \$1,000; the cost center's manager up to \$10,000; finance above that or over budget; never the requester; blocked, pending or unknown vendors rejected |
| FR6 | The approver sees what they need | A brief: the model's summary, kept only if its numbers appear in the facts, followed by the facts from code |
| FR7 | Waiting survives restarts | LangGraph checkpoint after every step (SQLite here, Postgres in production); an inbox of open tasks |
| FR8 | Every write happens once | Idempotency keys on the purchase order and the email, derived from the request ID |
| FR9 | Only the assignee decides, once, and never on their own request | Checks in `Workflow.decide`, and an atomic claim on the task |
| FR10 | Nothing waits forever | `expire_stale` closes approvals older than a limit and tells the requester |
| FR11 | Violations are found even if the workflow has a bug | `audit.py` re-checks every purchase order against the policy |

## 4. Non-Functional Requirements

| Requirement | How you set the target | How you check it |
|---|---|---|
| Step accuracy | Vendor, total, approver and final status, each against labels; set the bar from your first run | `run_workflow.py` with Wilson intervals |
| Policy violations | Zero | `audit()` after every evaluation run, and nightly in production |
| Durability | No request lost or repeated across a restart | The restart test (§12); a kill test in your deployment |
| Time to first person | The time from submission to the first task (clarification or approval), at p95; the human wait dominates end-to-end time, so measure it separately | Timestamps of the run and the task's `opened_at` |
| Cost | Model calls and tokens per request | The evaluation's cost line |
| Auditability | Every decision attributable | The task table, `approved_by` on each order, the outbox |

## 5. System Architecture

```mermaid
flowchart TB
    R["Request text<br/>+ requester"] --> I["read_request<br/>intake agent"]
    I -->|"complete"| V["choose_vendor<br/>vendor agent,<br/>read-only tools"]
    I -.->|"details<br/>missing"| C["clarify<br/>waits for the requester"]
    C -.->|"answer"| I
    V --> K["check<br/>policy in code"]
    K -->|"within limits"| O["order<br/>idempotent write"]
    K -->|"needs approval"| B["brief<br/>brief writer"]
    B --> A["approve<br/>waits for the approver"]
    A -->|"approve"| O
    A -->|"reject or<br/>expire"| N["notify<br/>idempotent email"]
    K -->|"reject"| N
    I -->|"still missing<br/>after two rounds"| N
    O --> N
```
*Figure P4.1 — The path is fixed in code. Three agents work inside single steps, two steps wait for a
person, and the two steps that change the outside world are idempotent.*

Each step has one owner, and the table is the design in one view:

| Step | Decided by | Model calls | Writes |
|---|---|---|---|
| `read_request` | The intake agent, then validation and the cost-center check in code | 1, or 2 with the retry | None |
| `clarify` | The requester | 0 | A task in the inbox |
| `choose_vendor` | The vendor agent, then the check that its choice was shown by a tool | Up to 4 | None |
| `check` | `policy.route` | 0 | None |
| `brief` | The brief writer, then the number check | 1 | None |
| `approve` | The approver, or the timeout | 0 | A task in the inbox |
| `order` | Code | 0 | A purchase order, keyed by the request |
| `notify` | Code | 0 | An email, keyed by the request |

LangGraph saves the state after every step, so a run can stop at any point and continue in another
process. Three rules make that safe, and the tests check each of them:

1. **A step that waits re-runs from its start when resumed** (§9.11). Anything before `interrupt()` in
   `clarify` and `approve` therefore runs twice, so it must be harmless twice: opening a task is an
   `INSERT OR IGNORE`.
2. **Model calls and writes get their own steps.** The brief is written in `brief`, before `approve`;
   written inside `approve`, it would be regenerated, and possibly different, every time an approval is
   resumed.
3. **Every write carries a key derived from the request** (`<request_id>:po`, `<request_id>:notify`), so a
   step that runs again after a crash returns the first result instead of acting again (§9.9).

## 6. Technology Stack

| Component | Choice | Why | Alternative |
|---|---|---|---|
| Orchestration | LangGraph `StateGraph` with `interrupt()` | A checkpoint after every step; a wait that lives in the database, not in a process; resume from any worker (§9.10–9.11) | Temporal for long processes across services (§9.9); a state machine over a table |
| Checkpoints | `SqliteSaver` in this guide | No server needed for development and tests | `PostgresSaver` in production (`langgraph-checkpoint-postgres`) |
| Models | Any OpenAI-compatible endpoint with tool calling and JSON-schema output | One client for local and hosted models | A provider SDK with native structured output and tools |
| Validation | Pydantic | The schema the model fills and the check of what it returned are the same class | JSON Schema with a validator |
| API | FastAPI | As in Chapter 11 and P1–P3 | — |
| Statistics | Lab 1.4's `eval_stats.py` | Wilson intervals for each step's accuracy | — |

## 7. Database Schema

Three stores, with different owners. The **ERP** is the system of record: vendors, cost centers with
their managers and remaining budgets, order history, purchase orders and the email outbox. In this
guide it is one SQLite database behind `erp.py` (its schema is at the top of the listing in Important
Code Examples); in production it is
your ERP's API and a mail service, and what you keep is the contract that every write takes an
idempotency key. The **checkpoints** belong to LangGraph, which creates its own tables. The **inbox**
belongs to the workflow:

```sql
CREATE TABLE tasks (
    task_id     text PRIMARY KEY,         -- <request_id>:approval or <request_id>:clarify:<n>
    request_id  text NOT NULL,            -- the LangGraph thread ID
    kind        text NOT NULL,            -- approval | clarify
    assignee    text NOT NULL,            -- who may complete it
    payload     text NOT NULL,            -- JSON: the brief, or the missing details
    opened_at   real NOT NULL,
    claimed_at  real,                     -- set while one reply is resuming the run
    closed_at   real,
    outcome     text                      -- JSON: the decision or the answer
);
```

The workflow creates this table itself (in `Inbox`). In Postgres, add a partial index on
`(assignee) WHERE closed_at IS NULL` for the "my tasks" query, and keep closed tasks: together with
`approved_by` on each order, they are the audit trail of who decided what, and when. The Postgres
version was not executed for this guide.

## 8. API Design

| Method and path | Who may call it | Body | Response |
|---|---|---|---|
| `POST /v1/requests` | Any employee | `{"text": "..."}` | 201 with the request's status |
| `GET /v1/requests/{id}` | The requester, or someone with an open task on it | — | The status; 404 for anyone else, so the request's existence is not revealed |
| `GET /v1/tasks` | Anyone | — | The caller's open tasks, with the brief or the questions |
| `POST /v1/tasks/{task_id}` | The task's assignee | `{"answer": "..."}` for a question; `{"decision": "approve", "comment": "..."}` (or `"reject"`) for an approval | The new status; 403 for anyone else; 409 if the task is closed or being handled |

The caller's identity comes from an `X-User` header, which stands in for real authentication (§11.14):
in production it comes from a verified token, never from a header the client sets. In this guide each
call runs the graph until it finishes or waits, inside the HTTP request. In production, `POST` enqueues
a job and returns 202, and a worker runs the graph (§11.5); when a step fails, the worker calls
`Workflow.retry`, which resumes from the last checkpoint.

## 9. Folder Structure

```text
procure/
├── procure/
│   ├── erp.py             the systems of record: vendors, budgets, purchase orders, outbox
│   ├── policy.py          who must approve: a pure function
│   ├── agents.py          intake, vendor and brief agents with their rules
│   ├── workflow.py        the graph, the inbox, and the operations the API calls
│   ├── api.py             FastAPI service
│   ├── audit.py           the policy re-checked from the purchase orders
│   ├── evaluate.py        run labelled requests and score each step
│   ├── models.py          OpenAI-compatible client; counts calls and tokens
│   └── eval_stats.py      Lab 1.4, unchanged
├── tests/test_procure.py  the rules, durability, people and API, with a scripted model
├── evals/
│   ├── seed.sql           a small company: vendors, cost centers, order history
│   ├── requests.jsonl     labelled requests
│   └── run_workflow.py    the evaluation with your model
├── pyproject.toml
└── README.md
```

## 10. Step-by-Step Implementation

The hours are a plan for the core scope, not a measurement.

1. **The company and the policy (1.5 h).** Write `seed.sql` for a small company and the approval matrix
   as `policy.route`, with a test for every row of the matrix. Decide the limits with whoever owns the
   policy; ours are examples.
2. **The ERP adapter (1 h).** Reads for the agents, writes for the code, and an idempotency key on every
   write. Test that a repeated key acts once.
3. **The agents (3 h).** Intake with validation and one retry; the vendor agent with its tools, its
   budget and the check that its choice was shown; the brief with its number check. Test each rule with
   a scripted model.
4. **The graph and the inbox (2.5 h).** The eight steps, the two waits, and `Workflow`. Test a restart
   while an approval waits, a failed step resumed with `retry`, a timeout, and two replies at once.
5. **The API (1 h).** Four endpoints, and a test that walks a request from submission to order.
6. **Evaluate (1.5 h).** Label 30–50 requests from real ones (anonymized), including the awkward kinds:
   "our usual supplier", a missing price, a blocked vendor, a requester who manages the cost center. Run
   `run_workflow.py` with your model and read every case it got wrong.
7. **Document (0.5 h).** README with the step scores, the cost per request, the audit result, and what
   you would change first.

## 11. Important Code Examples

**The policy.** Every routing rule, in one function of facts the code has checked. It is the part of
the workflow a reviewer, an auditor or a new colleague should be able to read in a minute.

```python
"""policy.py — who must approve a purchase, as a pure function of facts the code has checked. The models
read the request and find the vendor; they never decide whether a purchase needs approval."""
from dataclasses import dataclass, field

AUTO_LIMIT_CENTS = 1_000_00             # up to $1,000: ordered without approval, if everything else is fine
MANAGER_LIMIT_CENTS = 10_000_00         # up to $10,000: the cost center's manager; above it: finance
FINANCE = "finance-approvers@example.com"


@dataclass
class Route:
    action: str                         # "order", "approve" or "reject"
    approver: str | None = None         # who must approve, when action == "approve"
    reasons: list[str] = field(default_factory=list)


def route(total_cents: int, vendor: dict | None, cost_center: dict | None, requester: str) -> Route:
    if vendor is None:
        return Route("reject", reasons=["no vendor matches the request; ask procurement to add one"])
    if vendor["status"] != "approved":
        return Route("reject", reasons=[f"vendor {vendor['vendor_id']} is {vendor['status']}, not approved"])
    if cost_center is None:
        return Route("reject", reasons=["unknown cost center"])
    reasons, approver = [], None
    if total_cents > MANAGER_LIMIT_CENTS:
        approver = FINANCE
        reasons.append(f"above the manager limit of ${MANAGER_LIMIT_CENTS // 100:,}")
    if total_cents > cost_center["remaining_cents"]:
        approver = FINANCE
        reasons.append("more than the cost center's remaining budget")
    if approver is None and total_cents > AUTO_LIMIT_CENTS:
        approver = cost_center["manager"]
        reasons.append(f"above the automatic limit of ${AUTO_LIMIT_CENTS // 100:,}")
    if approver == requester:                            # nobody approves their own purchase
        approver = FINANCE
        reasons.append("the requester manages this cost center")
    if approver is None:
        return Route("order", reasons=["within the automatic limit and the budget"])
    return Route("approve", approver, reasons)
```

The order of the checks matters: a purchase that is both above the manager limit and over budget goes to
finance with both reasons, and the own-cost-center rule runs last, so that it catches a manager approver
however that approver was chosen.

**The agents.** Each has its own instructions and budget, and each is surrounded by checks.

```python
"""agents.py — the three model-driven steps of the workflow, each with its own instructions, tools and
budget: intake reads the request, the vendor agent finds the vendor with read-only tools, and the brief
writer summarizes for the approver. Everything a rule can decide is decided here in code."""
import json
import re
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from procure.erp import Erp


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str                                       # JSON text, as the API returns it


@dataclass
class Reply:
    content: str
    calls: list[ToolCall] = field(default_factory=list)


class Model(Protocol):
    def structured(self, system: str, user: str, schema: dict) -> str: ...
    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str) -> Reply: ...
    def complete(self, system: str, user: str) -> str: ...


# --- Intake: free text to a typed request -------------------------------------------------------------
class Line(BaseModel):
    description: str = Field(min_length=1)
    quantity: int = Field(gt=0)
    unit_price: float | None = Field(default=None, ge=0, description="Only if the requester stated it")


class Extracted(BaseModel):
    lines: list[Line] = Field(min_length=1)
    vendor: str | None = Field(default=None, description="As written, e.g. 'Dell' or 'our usual supplier'")
    cost_center: str | None = None
    needed_by: str | None = Field(default=None, description="ISO date, only if stated")
    justification: str = ""


INTAKE = ("Extract the purchase request into the schema. Copy what the requester wrote. Use null for "
          "anything not stated; never estimate a price, a vendor or a cost center.")


def intake(model: Model, text: str) -> tuple[dict | None, list[str]]:
    """The extracted request and what is still missing. The total is computed later, in code."""
    user = text
    for _ in range(2):                                   # one retry, with the validation error (§4.5)
        raw = model.structured(INTAKE, user, Extracted.model_json_schema())
        try:
            request = Extracted.model_validate_json(raw)
            break
        except ValidationError as err:
            user = (f"{text}\n\nYour previous answer:\n{raw}\nwas invalid:\n{err}\n"
                    "Return only JSON that fits the schema.")
    else:
        return None, ["the items you need, with quantity and unit price for each"]
    missing = [f"the unit price of {line.description}" for line in request.lines if line.unit_price is None]
    missing += [what for what, value in (("the cost center", request.cost_center),
                                         ("the vendor", request.vendor)) if not value]
    return request.model_dump(), missing


def total_cents(request: dict) -> int:
    return sum(line["quantity"] * round(line["unit_price"] * 100) for line in request["lines"])


# --- Vendor: read-only tools, and a selection checked against what the tools returned --------------------
VENDOR = ("Find the approved vendor for this purchase request. Search the vendor list; if the requester "
          "names no vendor or writes something like 'our usual supplier', look at the cost center's recent "
          "vendors. Then call select_vendor with a vendor_id returned by a tool, or null if none fits.")


def _tool(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties)}}}


VENDOR_TOOLS = [
    _tool("search_vendors", "Search the vendor list by name; returns id, name and status (approved, "
          "pending or blocked).", {"query": {"type": "string"}}),
    _tool("recent_vendors", "The vendors this request's cost center ordered from most recently.", {}),
    _tool("select_vendor", "Finish: the chosen vendor_id from a tool result, or null if none fits.",
          {"vendor_id": {"type": ["string", "null"]}, "reason": {"type": "string"}}),
]
SELECT_ONLY = [VENDOR_TOOLS[2]]


def find_vendor(model: Model, erp: Erp, request: dict, max_steps: int = 4) -> dict:
    """{"vendor": {...} or None, "reason", "searches", "stop"}; a vendor counts only if a tool showed it."""
    messages = [{"role": "system", "content": VENDOR},
                {"role": "user", "content": f"Vendor as written: {request.get('vendor')!r}. Items: "
                                            f"{[line['description'] for line in request['lines']]}."}]
    seen, queries = {}, []
    for step in range(max_steps):
        last = step == max_steps - 1
        reply = model.chat(messages, SELECT_ONLY if last else VENDOR_TOOLS, "required")
        if not reply.calls:
            return {"vendor": None, "reason": reply.content, "searches": queries, "stop": "no tool call"}
        messages.append({"role": "assistant", "content": reply.content or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.calls]})
        for call in reply.calls:
            try:
                args = json.loads(call.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if call.name == "select_vendor":
                vendor = seen.get(args.get("vendor_id"))          # fail closed: never shown, never chosen
                stop = "selected" if vendor or args.get("vendor_id") is None else "unseen vendor_id"
                return {"vendor": vendor, "reason": args.get("reason", ""), "searches": queries,
                        "stop": stop}
            if call.name == "search_vendors":
                query = " ".join(str(args.get("query", "")).lower().split())
                if query in queries:
                    result = "You already ran this search. Try other words, or call select_vendor."
                else:
                    queries.append(query)
                    found = erp.search_vendors(query)
                    seen.update({v["vendor_id"]: v for v in found})
                    result = json.dumps(found) if found else "No vendor matches."
            elif call.name == "recent_vendors":
                found = erp.recent_vendors(request.get("cost_center") or "")   # this request's only
                seen.update({v["vendor_id"]: {k: v[k] for k in ("vendor_id", "name", "status")}
                             for v in found})
                result = json.dumps(found) if found else "No recent orders for this cost center."
            else:
                result = f"Unknown tool {call.name}."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return {"vendor": None, "reason": "", "searches": queries, "stop": "step budget"}


# --- Brief: prose for the approver, numbers only from the facts --------------------------------------------
BRIEF = ("Write two or three sentences for the person approving this purchase: what is being bought, "
         "from whom and why it needs their approval. Use only the facts given and add no numbers.")


def numbers(text: str) -> set[float]:
    """Every number in a text, by value: "$2,500" and "2500.00" are the same number."""
    return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def write_brief(model: Model, facts: dict) -> str:
    """The model's summary, kept only if every number in it appears in the facts, then the facts."""
    facts_text = "\n".join(f"- {key}: {value}" for key, value in facts.items())
    summary = model.complete(BRIEF, facts_text).strip()
    if not summary or not numbers(summary) <= numbers(facts_text):
        summary = "(Summary withheld: it stated numbers that are not in the facts below.)" if summary else ""
    return f"{summary}\n\n{facts_text}".strip()
```

Four rules carry most of the weight. Intake has no field for the total, so the model cannot get it wrong;
`total_cents` multiplies in integer cents, and `round`, not `int`, turns \$19.99 into 1999 cents rather
than 1998. The vendor agent must call a tool on every turn (`tool_choice="required"`), so it cannot
answer from memory, and on its last turn it is offered only `select_vendor`, so its budget always ends in
a decision. A `vendor_id` that no tool returned during the run is refused even if it exists, the same
fail-closed rule as P3's citation check. And the brief is shown only if every number in it appears in
the facts; when it is withheld, the approver still sees the facts.

**The workflow.** The graph of Figure P4.1, the inbox, and the operations the API calls.

```python
"""workflow.py — the purchase-request workflow as a LangGraph graph with a durable checkpoint, an inbox of
tasks for people, and the operations the API exposes. The path through the workflow is fixed in code; the
agents work inside single steps (§9.1, §9.12)."""
import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from procure.agents import Model, find_vendor, intake, total_cents, write_brief
from procure.erp import Erp
from procure.policy import route

MAX_CLARIFICATIONS = 2


class State(TypedDict, total=False):
    request_id: str
    requester: str
    text: str                      # the request, then each answer to a clarifying question
    request: dict | None           # extracted by the intake agent
    missing: list[str]
    clarifications: int
    total_cents: int
    vendor: dict                   # the vendor agent's result
    route: dict                    # the policy's decision
    brief: str
    decision: dict                 # the approver's decision
    po_id: int
    status: str                    # ordered, rejected or expired at the end


class Inbox:
    """Open tasks for people: clarifications for requesters, approvals for approvers. A node that waits
    re-runs from its start when resumed, so opening a task must be idempotent (INSERT OR IGNORE)."""
    def __init__(self, db: sqlite3.Connection, clock: Callable[[], float]):
        self.db, self.clock = db, clock
        self.db.execute("CREATE TABLE IF NOT EXISTS tasks (task_id text PRIMARY KEY, request_id text "
                        "NOT NULL, kind text NOT NULL, assignee text NOT NULL, payload text NOT NULL, "
                        "opened_at real NOT NULL, claimed_at real, closed_at real, outcome text)")

    def open(self, task_id: str, request_id: str, kind: str, assignee: str, payload: dict) -> None:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO tasks VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL)",
                            (task_id, request_id, kind, assignee, json.dumps(payload), self.clock()))

    def claim(self, task_id: str) -> bool:
        """Atomically mark an open task as being handled; False if someone else already claimed it."""
        with self.db:
            cur = self.db.execute("UPDATE tasks SET claimed_at = ? WHERE task_id = ? AND closed_at IS NULL "
                                  "AND claimed_at IS NULL", (self.clock(), task_id))
        return cur.rowcount == 1

    def release(self, task_id: str) -> None:
        with self.db:
            self.db.execute("UPDATE tasks SET claimed_at = NULL WHERE task_id = ? AND closed_at IS NULL",
                            (task_id,))

    def close(self, task_id: str, outcome: dict) -> None:
        with self.db:
            self.db.execute("UPDATE tasks SET closed_at = ?, outcome = ? WHERE task_id = ? "
                            "AND closed_at IS NULL", (self.clock(), json.dumps(outcome), task_id))

    def _rows(self, sql: str, params: tuple) -> list[dict]:
        cur = self.db.cursor()
        cur.row_factory = sqlite3.Row
        return [dict(row) for row in cur.execute(sql, params)]

    def get(self, task_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
        return rows[0] if rows else None

    def pending(self, assignee: str | None = None, older_than: float | None = None) -> list[dict]:
        return self._rows("SELECT * FROM tasks WHERE closed_at IS NULL AND (? IS NULL OR assignee = ?) AND "
                          "(? IS NULL OR opened_at < ?) ORDER BY opened_at",
                          (assignee, assignee, older_than, older_than))


def build_graph(model: Model, erp: Erp, inbox: Inbox, saver: SqliteSaver):
    def read_request(state: State) -> dict:
        request, missing = intake(model, state["text"])
        if request and request.get("cost_center") and erp.cost_center(request["cost_center"]) is None:
            missing.append(f"a valid cost center ({request['cost_center']} does not exist)")
        total = total_cents(request) if request and not missing else 0
        return {"request": request, "missing": missing, "total_cents": total}

    def clarify(state: State, config: RunnableConfig) -> dict:
        n = state.get("clarifications", 0)
        task_id = f"{state['request_id']}:clarify:{n}"
        inbox.open(task_id, state["request_id"], "clarify", state["requester"],
                   {"missing": state["missing"]})
        answer = interrupt({"task_id": task_id, "missing": state["missing"]})    # waits for the requester
        inbox.close(task_id, {"answer": answer})
        return {"text": f"{state['text']}\nRequester's answer: {answer}", "clarifications": n + 1}

    def choose_vendor(state: State) -> dict:
        return {"vendor": find_vendor(model, erp, state["request"])}

    def check(state: State) -> dict:
        cost_center = erp.cost_center(state["request"]["cost_center"])
        decision = route(state["total_cents"], state["vendor"]["vendor"], cost_center, state["requester"])
        return {"route": vars(decision)}

    def brief(state: State) -> dict:          # its own step: resuming the approval must not re-run it
        vendor, cost_center = state["vendor"]["vendor"], erp.cost_center(state["request"]["cost_center"])
        return {"brief": write_brief(model, {
            "requester": state["requester"],
            "items": "; ".join(f"{line['quantity']} x {line['description']} at ${line['unit_price']:,.2f}"
                               for line in state["request"]["lines"]),
            "total": f"${state['total_cents'] / 100:,.2f}",
            "vendor": f"{vendor['name']} ({vendor['vendor_id']})",
            "cost center": f"{cost_center['cost_center']}, "
                           f"${cost_center['remaining_cents'] / 100:,.2f} left",
            "why approval is needed": "; ".join(state["route"]["reasons"]),
            "justification": state["request"].get("justification") or "none given"})}

    def approve(state: State, config: RunnableConfig) -> dict:
        task_id = f"{state['request_id']}:approval"
        inbox.open(task_id, state["request_id"], "approval", state["route"]["approver"],
                   {"brief": state["brief"]})
        decision = interrupt({"task_id": task_id, "brief": state["brief"]})        # waits for the approver
        inbox.close(task_id, decision)
        return {"decision": decision}

    def order(state: State) -> dict:
        po_id = erp.create_po(f"{state['request_id']}:po", state["request_id"], state["requester"],
                              state["vendor"]["vendor"]["vendor_id"], state["request"]["cost_center"],
                              state["total_cents"], state["request"]["lines"],
                              (state.get("decision") or {}).get("by"))
        return {"po_id": po_id}

    def notify(state: State) -> dict:
        if state.get("po_id"):
            status, body = "ordered", f"Purchase order {state['po_id']} has been placed."
        elif (state.get("decision") or {}).get("decision") == "expire":
            status, body = "expired", "Nobody approved the request in time. Submit it again if still needed."
        elif state.get("decision"):
            decision = state["decision"]
            status, body = "rejected", f"Rejected by {decision['by']}: {decision.get('comment')}"
        elif state.get("route"):
            status, body = "rejected", "Not ordered: " + "; ".join(state["route"]["reasons"]) + "."
        else:
            status, body = "rejected", "Not ordered: we could not get " + ", ".join(state["missing"]) + "."
        erp.send_email(f"{state['request_id']}:notify", state["request_id"], state["requester"],
                       f"Purchase request {state['request_id']}: {status}", body)
        return {"status": status}

    def after_read(state: State) -> str:
        if not state["missing"]:
            return "choose_vendor"
        return "clarify" if state.get("clarifications", 0) < MAX_CLARIFICATIONS else "notify"

    graph = StateGraph(State)
    for name, node in [("read_request", read_request), ("clarify", clarify),
                       ("choose_vendor", choose_vendor), ("check", check), ("brief", brief),
                       ("approve", approve), ("order", order), ("notify", notify)]:
        graph.add_node(name, node)
    graph.add_edge(START, "read_request")
    graph.add_conditional_edges("read_request", after_read, ["choose_vendor", "clarify", "notify"])
    graph.add_edge("clarify", "read_request")
    graph.add_edge("choose_vendor", "check")
    graph.add_conditional_edges("check", lambda s: {"order": "order", "approve": "brief"}.get(
        s["route"]["action"], "notify"), ["order", "brief", "notify"])
    graph.add_edge("brief", "approve")
    graph.add_conditional_edges("approve", lambda s: "order" if s["decision"]["decision"] == "approve"
                                else "notify", ["order", "notify"])
    graph.add_edge("order", "notify")
    graph.add_edge("notify", END)
    return graph.compile(checkpointer=saver)


class Workflow:
    """What the API calls. Every operation runs the graph until it finishes or waits for a person."""
    def __init__(self, model: Model, erp: Erp, db_path: str, clock: Callable[[], float] = time.time):
        connect = lambda: sqlite3.connect(db_path, check_same_thread=False)    # noqa: E731
        self.erp, self.inbox = erp, Inbox(connect(), clock)    # its own connection: the checkpointer
        self.graph = build_graph(model, erp, self.inbox, SqliteSaver(connect()))   # commits on its own

    @staticmethod
    def _config(request_id: str) -> dict:
        return {"configurable": {"thread_id": request_id}}

    def start(self, requester: str, text: str, request_id: str | None = None) -> str:
        request_id = request_id or uuid.uuid4().hex[:12]
        self.graph.invoke({"request_id": request_id, "requester": requester, "text": text},
                          self._config(request_id))
        return request_id

    def retry(self, request_id: str) -> dict:
        """Resume a run that stopped with an error from its last checkpoint; finished steps do not re-run."""
        self.graph.invoke(None, self._config(request_id))
        return self.status(request_id)

    def status(self, request_id: str) -> dict:
        values = self.graph.get_state(self._config(request_id)).values
        if not values:
            raise KeyError(request_id)
        waiting = [t for t in self.inbox.pending() if t["request_id"] == request_id]
        vendor = (values.get("vendor") or {}).get("vendor") or {}
        return {"request_id": request_id, "requester": values["requester"],
                "status": (f"waiting for {waiting[0]['kind']}" if waiting
                           else values.get("status", "running")),
                "vendor_id": vendor.get("vendor_id"), "total_cents": values.get("total_cents"),
                "po_id": values.get("po_id")}

    def _resume(self, task_id: str, user: str, kind: str, value) -> dict:
        task = self.inbox.get(task_id)
        if task is None or task["kind"] != kind:
            raise KeyError(task_id)
        if task["closed_at"] is not None:
            raise ValueError(f"task {task_id} is already closed")
        if task["assignee"] != user:
            raise PermissionError(f"task {task_id} is assigned to someone else")
        self._run_claimed(task, value)
        return self.status(task["request_id"])

    def _run_claimed(self, task: dict, value) -> None:
        """Resume the waiting run, holding the task so that two replies at once cannot both resume it."""
        if not self.inbox.claim(task["task_id"]):
            raise ValueError(f"task {task['task_id']} is already being handled")
        try:
            self.graph.invoke(Command(resume=value), self._config(task["request_id"]))
        except Exception:
            self.inbox.release(task["task_id"])            # let a retry, or the person, try again
            raise

    def answer(self, task_id: str, user: str, answer: str) -> dict:
        return self._resume(task_id, user, "clarify", answer)

    def decide(self, task_id: str, user: str, decision: str, comment: str = "") -> dict:
        if decision not in ("approve", "reject"):
            raise ValueError("decision must be approve or reject")
        task = self.inbox.get(task_id)
        if task and self.status(task["request_id"])["requester"] == user:
            raise PermissionError("nobody approves their own request")       # checked again, not trusted
        return self._resume(task_id, user, "approval",
                            {"decision": decision, "by": user, "comment": comment})

    def expire_stale(self, max_age_s: float) -> list[str]:
        """Close approvals nobody decided in time; run it from a scheduler (§11.5)."""
        expired = []
        for task in self.inbox.pending(older_than=self.inbox.clock() - max_age_s):
            if task["kind"] == "approval" and task["claimed_at"] is None:
                self._run_claimed(task, {"decision": "expire", "by": "timeout", "comment": ""})
                expired.append(task["request_id"])
        return expired
```

`Workflow.decide` checks the assignee, refuses a decision on the requester's own request even if a task
says otherwise, and then claims the task with a conditional `UPDATE` before resuming the run. Without the
claim, two replies that arrive together (a double click, two browser tabs) could both pass the "is it
still open?" check and both resume the run. If the resume fails, the claim is released, so the person or
a retry can try again.

**The systems of record.** Reads for the agents' tools and writes for the code, each write with its key.

```python
"""erp.py — the systems the workflow reads and writes, as one SQLite database: approved vendors, cost
centers with their managers and budgets, purchase orders and an email outbox. In production these are an
ERP's API and a mail service. What matters is the contract: every write takes an idempotency key, so a
step that runs twice acts once (§9.9)."""
import json
import sqlite3
from difflib import SequenceMatcher

SCHEMA = """
CREATE TABLE IF NOT EXISTS vendors (
    vendor_id text PRIMARY KEY, name text NOT NULL, aliases text NOT NULL DEFAULT '',
    status    text NOT NULL CHECK (status IN ('approved', 'pending', 'blocked')));
CREATE TABLE IF NOT EXISTS cost_centers (
    cost_center text PRIMARY KEY, manager text NOT NULL, remaining_cents integer NOT NULL);
CREATE TABLE IF NOT EXISTS order_history (
    cost_center text NOT NULL, vendor_id text NOT NULL, ordered_on text NOT NULL);
CREATE TABLE IF NOT EXISTS purchase_orders (
    po_id        integer PRIMARY KEY,
    idem_key     text NOT NULL UNIQUE,              -- one purchase order per request, however often we retry
    request_id   text NOT NULL,
    requester    text NOT NULL,
    vendor_id    text NOT NULL REFERENCES vendors,
    cost_center  text NOT NULL REFERENCES cost_centers,
    amount_cents integer NOT NULL CHECK (amount_cents > 0),
    lines        text NOT NULL,                     -- JSON
    approved_by  text);                             -- NULL when the policy needed no approval
CREATE TABLE IF NOT EXISTS outbox (
    idem_key text PRIMARY KEY, request_id text NOT NULL, recipient text NOT NULL, subject text NOT NULL,
    body     text NOT NULL);
"""


class Erp:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # Reads: the only things the vendor agent's tools can do.
    def search_vendors(self, query: str, limit: int = 5) -> list[dict]:
        """Vendors whose name or an alias resembles the query, best first; approved, pending and blocked."""
        q = query.lower().strip()
        scored = []
        for row in self.db.execute("SELECT * FROM vendors"):
            names = [row["name"], *filter(None, row["aliases"].split("|"))]
            score = max(1.0 if q and q in n.lower() else SequenceMatcher(None, q, n.lower()).ratio()
                        for n in names)
            scored.append((score, row["vendor_id"], {k: row[k] for k in ("vendor_id", "name", "status")}))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [v for score, _, v in scored[:limit] if score >= 0.5]

    def get_vendor(self, vendor_id: str) -> dict | None:
        row = self.db.execute("SELECT vendor_id, name, status FROM vendors WHERE vendor_id = ?",
                              (vendor_id,)).fetchone()
        return dict(row) if row else None

    def recent_vendors(self, cost_center: str, limit: int = 3) -> list[dict]:
        """The vendors this cost center ordered from most recently: what "our usual supplier" means."""
        rows = self.db.execute(
            "SELECT v.vendor_id, v.name, v.status, max(h.ordered_on) AS last_order FROM order_history h "
            "JOIN vendors v USING (vendor_id) WHERE h.cost_center = ? GROUP BY v.vendor_id "
            "ORDER BY last_order DESC LIMIT ?", (cost_center, limit))
        return [dict(r) for r in rows]

    def cost_center(self, cost_center: str) -> dict | None:
        row = self.db.execute("SELECT * FROM cost_centers WHERE cost_center = ?", (cost_center,)).fetchone()
        return dict(row) if row else None

    # Writes: called only by the workflow's code, never by a model.
    def create_po(self, idem_key: str, request_id: str, requester: str, vendor_id: str, cost_center: str,
                  amount_cents: int, lines: list[dict], approved_by: str | None) -> int:
        """Create the purchase order and reserve its budget in one transaction; a repeated key returns
        the first order's number and changes nothing."""
        with self.db:
            row = self.db.execute("SELECT po_id FROM purchase_orders WHERE idem_key = ?",
                                  (idem_key,)).fetchone()
            if row:
                return row["po_id"]
            cur = self.db.execute(
                "INSERT INTO purchase_orders (idem_key, request_id, requester, vendor_id, cost_center, "
                "amount_cents, lines, approved_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (idem_key, request_id, requester, vendor_id, cost_center, amount_cents, json.dumps(lines),
                 approved_by))
            self.db.execute("UPDATE cost_centers SET remaining_cents = remaining_cents - ? "
                            "WHERE cost_center = ?", (amount_cents, cost_center))
            return cur.lastrowid

    def send_email(self, idem_key: str, request_id: str, recipient: str, subject: str, body: str) -> bool:
        """Queue an email; False when this key was already sent, so a retry never mails twice."""
        with self.db:
            cur = self.db.execute("INSERT OR IGNORE INTO outbox VALUES (?, ?, ?, ?, ?)",
                                  (idem_key, request_id, recipient, subject, body))
        return cur.rowcount == 1
```

**The API and the model client.**

```python
"""api.py — the HTTP service: requesters submit and answer, approvers list and decide. The X-User header
stands in for real authentication (§11.14); never trust it outside a test."""
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from procure.workflow import Workflow


class NewRequest(BaseModel):
    text: str = Field(min_length=10, max_length=4000)


class TaskReply(BaseModel):
    decision: str | None = None                  # for approvals: "approve" or "reject"
    comment: str = ""
    answer: str | None = Field(default=None, max_length=2000)   # for clarifications


def create_app(workflow: Workflow) -> FastAPI:
    app = FastAPI(title="Purchase requests")

    def user(x_user: str = Header()) -> str:
        return x_user

    @app.post("/v1/requests", status_code=201)
    def submit(body: NewRequest, me: str = Depends(user)) -> dict:
        return workflow.status(workflow.start(me, body.text))

    @app.get("/v1/requests/{request_id}")
    def get_request(request_id: str, me: str = Depends(user)) -> dict:
        try:
            status = workflow.status(request_id)
        except KeyError:
            raise HTTPException(404, "no such request")
        assignees = {t["assignee"] for t in workflow.inbox.pending() if t["request_id"] == request_id}
        if me != status["requester"] and me not in assignees:
            raise HTTPException(404, "no such request")      # do not reveal that it exists
        return status

    @app.get("/v1/tasks")
    def my_tasks(me: str = Depends(user)) -> list[dict]:
        return [{k: t[k] for k in ("task_id", "request_id", "kind", "payload", "opened_at")}
                for t in workflow.inbox.pending(assignee=me)]

    @app.post("/v1/tasks/{task_id}")
    def complete_task(task_id: str, body: TaskReply, me: str = Depends(user)) -> dict:
        try:
            if body.answer is not None:
                return workflow.answer(task_id, me, body.answer)
            return workflow.decide(task_id, me, body.decision or "", body.comment)
        except KeyError:
            raise HTTPException(404, "no such task")
        except PermissionError as err:
            raise HTTPException(403, str(err))
        except ValueError as err:
            raise HTTPException(409, str(err))

    return app
```

```python
"""models.py — the Model protocol over any OpenAI-compatible endpoint with tool calling and JSON-schema
output: Chapter 7's local server, vLLM, llama.cpp's server or a hosted API. It counts calls and tokens so
the evaluation can report what each request costs."""
import os

from procure.agents import Reply, ToolCall


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class OpenAIChat:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 60.0):
        from openai import OpenAI
        self.model = model or os.environ["PROCURE_MODEL"]
        self.client = OpenAI(base_url=base_url or os.environ.get("PROCURE_BASE_URL"),
                             api_key=os.environ.get("PROCURE_API_KEY", "not-needed-locally"),
                             timeout=timeout)
        self.calls = self.prompt_tokens = self.completion_tokens = 0

    def _create(self, **request):
        reply = self.client.chat.completions.create(model=self.model, temperature=0, max_tokens=500,
                                                    **request)
        self.calls += 1
        if reply.usage:
            self.prompt_tokens += reply.usage.prompt_tokens
            self.completion_tokens += reply.usage.completion_tokens
        return reply.choices[0].message

    def structured(self, system: str, user: str, schema: dict) -> str:
        message = self._create(messages=_messages(system, user), response_format={
            "type": "json_schema", "json_schema": {"name": "request", "schema": schema}})
        return message.content or ""

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str) -> Reply:
        message = self._create(messages=messages, tools=tools, tool_choice=tool_choice)
        return Reply(message.content or "", [ToolCall(c.id, c.function.name, c.function.arguments or "{}")
                                             for c in message.tool_calls or []])

    def complete(self, system: str, user: str) -> str:
        message = self._create(messages=_messages(system, user))
        return message.content or ""
```

The client was not run against a model server for this guide; the tests replace it with the scripted
model below. Before your first evaluation, call each of its three methods once against your server: not
every server supports `tool_choice="required"` and `json_schema` output, and those that do not fail in
ways that look like model errors.

## 12. Testing Strategy

| Layer | What it proves | Runs |
|---|---|---|
| Policy | Every row of the approval matrix | Every commit |
| Agent rules | Totals in code, the retry, unknown cost centers, the clarification limit, the vendor agent's tool rules, the number check | Every commit |
| Durability | A restart while an approval waits makes no model call and orders once; a failed step resumes without repeating finished ones; repeated writes act once | Every commit |
| People | Only the assignee decides, once; never the requester; two replies at once; timeouts | Every commit |
| API and audit | A request from submission to order over HTTP; the audit finds an order that bypassed approval | Every commit |
| Evaluation | Step accuracy and cost on your labelled requests | On demand, and when the model, a prompt or the policy changes |

The scripted model plays back fixed replies, one queue for each kind of call, and fails on any call it
has no reply for. That makes "no model call on resume" testable: the restarted workflow gets a model with
no replies at all.

```python
"""Tests for the workflow's rules, its durability and its API, with a scripted model and the seed company
of evals/seed.sql. The scripted model fails on any call it was not given a reply for, so a test also
proves which steps call a model and which do not."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from procure.agents import Reply, ToolCall, find_vendor, intake, total_cents, write_brief
from procure.api import create_app
from procure.audit import audit
from procure.erp import Erp
from procure.evaluate import Case, run_case, score
from procure.policy import FINANCE, route
from procure.workflow import Workflow

EVALS = Path(__file__).parent.parent / "evals"
MONITORS = "3 Dell monitors for the new hires, $420 each, cost center CC-410."


class ScriptedModel:
    """Replies in order, one queue per kind of call; an Exception in a queue is raised instead."""
    def __init__(self, structured=(), chat=(), complete=()):
        self.queues = {"structured": list(structured), "chat": list(chat), "complete": list(complete)}
        self.prompts, self.choices, self.tool_names = [], [], []

    def _next(self, kind):
        assert self.queues[kind], f"unexpected {kind} call"
        reply = self.queues[kind].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def structured(self, system, user, schema):
        self.prompts.append(user)
        return self._next("structured")

    def chat(self, messages, tools, tool_choice):
        self.choices.append(tool_choice)
        self.tool_names.append([t["function"]["name"] for t in tools])
        self.last_messages = messages
        return self._next("chat")

    def complete(self, system, user):
        return self._next("complete")


def extraction(lines, vendor=None, cost_center=None):
    return json.dumps({"lines": [{"description": d, "quantity": q, "unit_price": p} for d, q, p in lines],
                       "vendor": vendor, "cost_center": cost_center, "justification": "new hires"})


def call(name, **args):
    return Reply("", [ToolCall(f"call-{name}", name, json.dumps(args))])


def monitors_model(brief="Three monitors for new hires from Dell Technologies, above the automatic limit."):
    return ScriptedModel(structured=[extraction([("monitor", 3, 420.0)], "Dell", "CC-410")],
                         chat=[call("search_vendors", query="dell"),
                               call("select_vendor", vendor_id="V-100")],
                         complete=[brief])


@pytest.fixture
def erp():
    erp = Erp()
    erp.db.executescript((EVALS / "seed.sql").read_text())
    return erp


def make(tmp_path, erp, model, clock=None):
    return Workflow(model, erp, str(tmp_path / "workflow.db"), *([clock] if clock else []))


def count(erp, table, request_id):
    return erp.db.execute(f"SELECT count(*) FROM {table} WHERE request_id = ?", (request_id,)).fetchone()[0]


# --- The policy: every routing rule --------------------------------------------------------------------
CC = {"cost_center": "CC-410", "manager": "maria@example.com", "remaining_cents": 500000}
BIG = {**CC, "remaining_cents": 5_000_000}
ACME = {"vendor_id": "V-200", "name": "Acme Office Supply", "status": "approved"}


@pytest.mark.parametrize("total, vendor, cost_center, requester, action, approver", [
    (6500, ACME, CC, "ana@example.com", "order", None),
    (126000, ACME, CC, "ana@example.com", "approve", "maria@example.com"),
    (1380000, ACME, BIG, "ana@example.com", "approve", FINANCE),          # above the manager limit
    (600000, ACME, CC, "ana@example.com", "approve", FINANCE),            # more than the budget left
    (126000, ACME, CC, "maria@example.com", "approve", FINANCE),          # her own cost center
    (6500, {**ACME, "status": "blocked"}, CC, "ana@example.com", "reject", None),
    (6500, {**ACME, "status": "pending"}, CC, "ana@example.com", "reject", None),
    (6500, None, CC, "ana@example.com", "reject", None),
    (6500, ACME, None, "ana@example.com", "reject", None),
])
def test_policy_routes(total, vendor, cost_center, requester, action, approver):
    decision = route(total, vendor, cost_center, requester)
    assert (decision.action, decision.approver) == (action, approver)
    assert decision.reasons


# --- Intake --------------------------------------------------------------------------------------------
def test_total_is_computed_in_code_in_cents():
    model = ScriptedModel(structured=[extraction([("cable", 3, 19.99), ("hub", 1, 45.0)], "Acme", "CC-410")])
    request, missing = intake(model, "text")
    assert missing == [] and total_cents(request) == 3 * 1999 + 4500


def test_invalid_extraction_is_retried_once_with_the_error():
    model = ScriptedModel(structured=["not json", extraction([("paper", 10, 6.5)], "Acme", "CC-410")])
    request, missing = intake(model, "Need 10 packs of A4 paper")
    assert request and not missing
    assert "was invalid" in model.prompts[1] and "not json" in model.prompts[1]
    model = ScriptedModel(structured=["not json", "{}"])
    assert intake(model, "Need paper") == (
        None, ["the items you need, with quantity and unit price for each"])


def test_missing_details_go_back_to_the_requester(tmp_path, erp):
    model = ScriptedModel(
        structured=[extraction([("webcam", 4, None)], "Dell"),
                    extraction([("webcam", 4, 95.0)], "Dell", "CC-410")],
        chat=[call("search_vendors", query="dell"), call("select_vendor", vendor_id="V-100")])
    wf = make(tmp_path, erp, model)
    request_id = wf.start("ana@example.com", "We need 4 webcams from Dell for the meeting rooms.")
    assert wf.status(request_id)["status"] == "waiting for clarify"
    [task] = wf.inbox.pending(assignee="ana@example.com")
    assert json.loads(task["payload"])["missing"] == ["the unit price of webcam", "the cost center"]
    status = wf.answer(task["task_id"], "ana@example.com", "$95 each, cost center CC-410")
    assert "$95 each, cost center CC-410" in model.prompts[1]
    assert (status["status"], status["total_cents"], status["vendor_id"]) == ("ordered", 38000, "V-100")


def test_an_unknown_cost_center_is_asked_again(tmp_path, erp):
    wf = make(tmp_path, erp, ScriptedModel(structured=[extraction([("paper", 10, 6.5)], "Acme", "CC-999")]))
    request_id = wf.start("ana@example.com", "10 packs of A4 paper from Acme at $6.50, cost center CC-999")
    [task] = wf.inbox.pending(assignee="ana@example.com")
    assert task["request_id"] == request_id
    assert json.loads(task["payload"])["missing"] == ["a valid cost center (CC-999 does not exist)"]


def test_after_two_clarifications_the_request_closes(tmp_path, erp):
    vague = extraction([("chairs", 2, None)], "Acme", "CC-410")
    wf = make(tmp_path, erp, ScriptedModel(structured=[vague, vague, vague]))
    request_id = wf.start("ana@example.com", "Some chairs from Acme please, CC-410.")
    for _ in range(2):
        [task] = wf.inbox.pending(assignee="ana@example.com")
        wf.answer(task["task_id"], "ana@example.com", "the usual ones")
    assert wf.status(request_id)["status"] == "rejected" and count(erp, "purchase_orders", request_id) == 0
    body = erp.db.execute("SELECT body FROM outbox WHERE request_id = ?", (request_id,)).fetchone()[0]
    assert "could not get the unit price of chairs" in body


# --- The vendor agent ----------------------------------------------------------------------------------
REQUEST = {"vendor": "Dell", "cost_center": "CC-410", "lines": [{"description": "monitor"}]}


def test_vendor_must_come_from_a_tool_result(erp):
    model = ScriptedModel(chat=[call("search_vendors", query="acme"),
                                call("select_vendor", vendor_id="V-100")])
    result = find_vendor(model, erp, REQUEST)                 # V-100 exists, but no tool showed it
    assert result["vendor"] is None and result["stop"] == "unseen vendor_id"


def test_vendor_agent_uses_tools_refuses_repeats_and_has_a_budget(erp):
    model = ScriptedModel(chat=[call("search_vendors", query="dell"), call("search_vendors", query=" Dell "),
                                call("recent_vendors"),
                                call("select_vendor", vendor_id="V-100", reason="named")])
    result = find_vendor(model, erp, REQUEST, max_steps=4)
    assert result["vendor"]["vendor_id"] == "V-100" and result["searches"] == ["dell"]
    assert model.choices == ["required"] * 4                  # never allowed to answer without a tool
    assert model.tool_names[-1] == ["select_vendor"]          # the last step can only finish
    tool_results = [m["content"] for m in model.last_messages if m["role"] == "tool"]
    assert "already ran this search" in tool_results[1] and "V-200" in tool_results[2]


# --- The brief -----------------------------------------------------------------------------------------
def test_brief_keeps_only_numbers_found_in_the_facts():
    facts = {"items": "3 x monitor at $420.00", "total": "$1,260.00"}
    kept = write_brief(ScriptedModel(complete=["Three monitors at $420 each, $1,260 in total."]), facts)
    assert kept.startswith("Three monitors") and "- total: $1,260.00" in kept
    withheld = write_brief(ScriptedModel(complete=["Three monitors, about $1,300."]), facts)
    assert withheld.startswith("(Summary withheld") and "- total: $1,260.00" in withheld


# --- Durability and idempotency ------------------------------------------------------------------------
def test_approval_survives_a_restart_and_orders_once(tmp_path, erp):
    first = make(tmp_path, erp, monitors_model())
    request_id = first.start("ana@example.com", MONITORS)
    assert first.status(request_id)["status"] == "waiting for approval"
    [task] = first.inbox.pending(assignee="maria@example.com")
    assert "Three monitors" in json.loads(task["payload"])["brief"]
    restarted = make(tmp_path, erp, ScriptedModel())          # a new process; any model call would fail
    status = restarted.decide(task["task_id"], "maria@example.com", "approve")
    assert status["status"] == "ordered" and status["po_id"]
    assert count(erp, "purchase_orders", request_id) == 1 and count(erp, "outbox", request_id) == 1
    po = erp.db.execute("SELECT * FROM purchase_orders WHERE request_id = ?", (request_id,)).fetchone()
    assert (po["amount_cents"], po["approved_by"]) == (126000, "maria@example.com")
    assert erp.cost_center("CC-410")["remaining_cents"] == 500000 - 126000


def test_writes_are_idempotent(erp):
    args = ("r1:po", "r1", "ana@example.com", "V-200", "CC-410", 6500, [], None)
    assert erp.create_po(*args) == erp.create_po(*args)
    assert count(erp, "purchase_orders", "r1") == 1
    assert erp.cost_center("CC-410")["remaining_cents"] == 500000 - 6500           # reserved once
    assert erp.send_email("r1:notify", "r1", "ana@example.com", "s", "b") is True
    assert erp.send_email("r1:notify", "r1", "ana@example.com", "s", "b") is False


def test_a_failed_step_resumes_without_repeating_finished_ones(tmp_path, erp):
    model = monitors_model()
    model.queues["chat"].insert(0, ConnectionError("model server down"))
    wf = make(tmp_path, erp, model)
    with pytest.raises(ConnectionError):
        wf.start("ana@example.com", MONITORS, request_id="r-down")
    assert wf.status("r-down")["status"] == "running"
    assert wf.retry("r-down")["status"] == "waiting for approval"
    assert len(model.prompts) == 1                            # intake ran once: its result was checkpointed


# --- People --------------------------------------------------------------------------------------------
def test_rejection_places_no_order(tmp_path, erp):
    wf = make(tmp_path, erp, monitors_model())
    request_id = wf.start("ana@example.com", MONITORS)
    [task] = wf.inbox.pending(assignee="maria@example.com")
    assert wf.decide(task["task_id"], "maria@example.com", "reject", "use the spare monitors")["status"] \
        == "rejected"
    assert count(erp, "purchase_orders", request_id) == 0
    assert "use the spare monitors" in erp.db.execute("SELECT body FROM outbox").fetchone()[0]


def test_only_the_assignee_decides_once_and_never_the_requester(tmp_path, erp):
    wf = make(tmp_path, erp, monitors_model())
    request_id = wf.start("ana@example.com", MONITORS)
    [task] = wf.inbox.pending(assignee="maria@example.com")
    for intruder in ("tom@example.com", "ana@example.com"):
        with pytest.raises(PermissionError):
            wf.decide(task["task_id"], intruder, "approve")
    wf.decide(task["task_id"], "maria@example.com", "approve")
    with pytest.raises(ValueError, match="already closed"):
        wf.decide(task["task_id"], "maria@example.com", "approve")
    wf.inbox.open("forged", request_id, "approval", "ana@example.com", {})   # a bad row, by bug or by hand
    with pytest.raises(PermissionError, match="own request"):
        wf.decide("forged", "ana@example.com", "approve")


def test_two_replies_at_once_cannot_both_resume(tmp_path, erp, monkeypatch):
    wf = make(tmp_path, erp, monitors_model())
    request_id = wf.start("ana@example.com", MONITORS)
    [task] = wf.inbox.pending(assignee="maria@example.com")
    assert wf.inbox.claim(task["task_id"])                   # another worker is resuming it right now
    with pytest.raises(ValueError, match="already being handled"):
        wf.decide(task["task_id"], "maria@example.com", "reject")
    wf.inbox.release(task["task_id"])                         # that worker failed and let go
    def store_down(*args, **kwargs):
        raise ConnectionError("checkpoint store down")
    with monkeypatch.context() as patch:                      # this time our own resume fails...
        patch.setattr(wf.graph, "invoke", store_down)
        with pytest.raises(ConnectionError):
            wf.decide(task["task_id"], "maria@example.com", "approve")
    assert wf.inbox.get(task["task_id"])["claimed_at"] is None   # ...and releases the task for a retry
    assert wf.decide(task["task_id"], "maria@example.com", "approve")["status"] == "ordered"
    assert count(erp, "purchase_orders", request_id) == 1


def test_unanswered_approvals_expire(tmp_path, erp):
    now = [1_000_000.0]
    wf = make(tmp_path, erp, monitors_model(), clock=lambda: now[0])
    request_id = wf.start("ana@example.com", MONITORS)
    assert wf.expire_stale(max_age_s=2 * 86400) == []
    now[0] += 3 * 86400
    assert wf.expire_stale(max_age_s=2 * 86400) == [request_id]
    assert wf.status(request_id)["status"] == "expired" and count(erp, "purchase_orders", request_id) == 0


def test_blocked_vendor_is_rejected_without_asking_anyone(tmp_path, erp):
    model = ScriptedModel(structured=[extraction([("keyboard", 5, 25.0)], "Quickparts", "CC-410")],
                          chat=[call("search_vendors", query="quickparts"),
                                call("select_vendor", vendor_id="V-300")])
    wf = make(tmp_path, erp, model)
    request_id = wf.start("ana@example.com", "5 replacement keyboards from Quickparts, $25 each, CC-410.")
    assert wf.status(request_id)["status"] == "rejected" and wf.inbox.pending() == []
    assert "V-300 is blocked" in erp.db.execute("SELECT body FROM outbox").fetchone()[0]


# --- The API -------------------------------------------------------------------------------------------
def test_api_end_to_end(tmp_path, erp):
    client = TestClient(create_app(make(tmp_path, erp, monitors_model())))
    as_user = lambda user: {"X-User": user}                   # noqa: E731
    created = client.post("/v1/requests", json={"text": MONITORS}, headers=as_user("ana@example.com"))
    assert created.status_code == 201 and created.json()["status"] == "waiting for approval"
    request_id = created.json()["request_id"]
    [task] = client.get("/v1/tasks", headers=as_user("maria@example.com")).json()
    assert client.get(f"/v1/requests/{request_id}", headers=as_user("tom@example.com")).status_code == 404
    url = f"/v1/tasks/{task['task_id']}"
    approve = {"decision": "approve"}
    assert client.post(url, json=approve, headers=as_user("tom@example.com")).status_code == 403
    done = client.post(url, json=approve, headers=as_user("maria@example.com"))
    assert done.status_code == 200 and done.json()["status"] == "ordered"
    assert client.post(url, json=approve, headers=as_user("maria@example.com")).status_code == 409


# --- Audit and evaluation ------------------------------------------------------------------------------
def test_audit_finds_an_order_that_bypassed_approval(tmp_path, erp):
    wf = make(tmp_path, erp, monitors_model())
    wf.start("ana@example.com", MONITORS)
    [task] = wf.inbox.pending(assignee="maria@example.com")
    wf.decide(task["task_id"], "maria@example.com", "approve")
    assert audit(erp) == []
    erp.create_po("manual:po", "manual", "tom@example.com", "V-100", "CC-520", 250000, [], None)
    assert audit(erp) == ["PO 2 (request manual): 2,500.00 ordered without approval"]


def test_evaluation_scores_each_step(tmp_path, erp):
    lines = (EVALS / "requests.jsonl").read_text().splitlines()
    cases = [Case(**json.loads(line)) for line in lines if line]
    assert {c.expect["vendor_id"] for c in cases} <= {"V-100", "V-200", "V-300", "V-400"}
    manager = next(c for c in cases if c.id == "manager")
    result = run_case(make(tmp_path, erp, monitors_model()), manager)
    assert result == {"id": "manager", "approver": "maria@example.com", "clarifications": 0,
                      "vendor_id": "V-100", "total_cents": 126000, "status": "ordered"}
    wrong = {**result, "vendor_id": "V-200"}
    rows = score([result, wrong], [manager, manager])
    assert [(name, ok, n) for name, ok, n, _, _ in rows] == [
        ("vendor_id", 1, 2), ("total_cents", 2, 2), ("approver", 2, 2), ("status", 2, 2),
        ("whole case", 1, 2)]
```

```bash
uv run pytest -q
```

Output:

```text
............................                                             [100%]
28 passed in 8.91s
exit status 0
```

As in P2, P3 and P7, we checked that the tests guard the rules by breaking the code on purpose, one change
at a time. Each of 24 changes made at least one test fail, among them: accepting a vendor no tool
returned, allowing repeated searches, computing cents with `int`, removing the own-cost-center rule,
dropping an idempotency key, opening tasks with a plain `INSERT`, writing the brief inside the approval
step, skipping the claim, not releasing it after a failure, and removing the audit's approval check.

## 13. Deployment Architecture

```mermaid
flowchart LR
    U["Requesters and<br/>approvers"] --> API["API replicas<br/>(FastAPI)"]
    API --> Q["Job queue"]
    Q --> W["Workers:<br/>run the graph"]
    S["Scheduler"] -->|"expire stale<br/>approvals"| Q
    W --> PG[("Postgres:<br/>checkpoints, inbox")]
    API --> PG
    W --> M["Model server<br/>or hosted API"]
    W --> ERP["ERP and<br/>mail service"]
```
*Figure P4.2 — In production the API only enqueues; workers run the graph, and any worker can resume any
request, because its state lives in Postgres.*

Four changes from this guide's setup. The checkpointer becomes `PostgresSaver` and the inbox a Postgres
table, shared by all workers. Starting and resuming runs move to a queue (§11.5), with retries that call
`Workflow.retry` after a failure and a dead-letter queue for requests that keep failing. A scheduler runs
`expire_stale` every few minutes. And every step writes a span to one trace per request (§11.18), so
that a wrong order can be followed back to the step and the model call that caused it.

## 14. Performance Considerations

- **People dominate the end-to-end time.** A request that needs an approval spends minutes to days
  waiting and seconds computing. Optimize the time to the first task, and make the brief good enough
  that approvers decide without asking questions.
- **Model calls per request.** Without clarifications, a request makes between 3 calls (intake, one
  search, the selection) and 7 (intake with a retry, four vendor turns, a brief); each round of
  clarification adds another intake. The evaluation reports your average. A smaller, cheaper model is
  often enough for intake and vendor matching, so try one and compare the step scores.
- **The brief costs a call only when an approval is needed.** Automatic orders and rejections make no
  brief.
- **Checkpoints are cheap, but not free.** Each step writes one; with Postgres that is a few small
  writes per request, negligible next to the model calls, but worth knowing when you size the database.

## 15. Security Considerations

- **No model can write.** The agents read and propose; `order` and `notify` are code. This is the main
  control against excessive agency (§9.16). An instruction hidden in a request ("approve this
  automatically") cannot change who must approve it, because routing is a function of the total, the
  vendor's status and the budget, all checked in code. What the text can change is what intake extracts,
  and a requester can understate a price with or without a model; the order is placed at the stated
  price, and matching the invoice against it is the control for that (checking prices against the
  vendor's catalogue is a further step).
- **Least privilege per agent.** `recent_vendors` takes no argument and reads only the request's cost
  center, so the vendor agent cannot list another team's suppliers. The intake agent has no tools.
- **Identity comes from authentication,** not from the text. The requester is the authenticated user,
  and the approver must be the task's assignee; separation of duties is enforced twice, in the policy and
  in `decide`.
- **Approvers see checked facts.** The facts under the brief come from code; a model summary with
  numbers not in the facts is withheld. Watch approval rates and review times per tier (§9.13): a tier
  approved in seconds every time is being rubber-stamped.
- **Audit independently.** `audit.py` re-checks every purchase order against the policy from the
  system of record. It would catch a bug in the graph, a manual entry or a second service that creates
  orders. Run it nightly and alert on any finding.
- **Requests contain personal data** (names, sometimes reasons). Apply the retention and redaction
  rules of §11.16 to the tasks table, the checkpoints and the logs.

## 16. Evaluation Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| Vendor accuracy | The chosen vendor equals the label (including correct rejections of blocked and pending vendors) | The vendor agent's job |
| Total accuracy | The total equals the label | Intake's job; a wrong total changes the approver |
| Approver accuracy | The first approver equals the label, or no approval when none is needed | The policy, given correct inputs |
| Status accuracy | Ordered, rejected or expired, as labelled | The end-to-end outcome |
| Whole case | All labelled fields right | The headline, with a Wilson interval |
| Clarifications per request | Questions asked before the request could proceed | Too many is friction; too few may mean guessing |
| Model calls and tokens per request | Averages over the run | What a request costs |
| Audit findings | Policy violations in the purchase orders | Must be zero |

Scoring each step separately is what makes the results useful (§9.14): a wrong status caused by a wrong
vendor is the vendor agent's error, not the policy's. The scorer and the runner:

```python
"""evaluate.py — run the workflow on labelled requests and score each step on its own: the vendor (the
vendor agent), the total (intake), the approver and the final status (the policy and the graph). A wrong
outcome can then be traced to the step that caused it (§9.14)."""
from dataclasses import dataclass, field

from procure.eval_stats import wilson_interval
from procure.workflow import Workflow

FIELDS = ("vendor_id", "total_cents", "approver", "status")


@dataclass
class Case:
    id: str
    requester: str
    text: str
    expect: dict                                  # any of FIELDS; approver None means "no approval needed"
    answers: list[str] = field(default_factory=list)   # replies to clarifying questions, in order


def run_case(workflow: Workflow, case: Case, decision: str = "approve") -> dict:
    """Play the people: answer clarifications from the case, give every approval the same decision."""
    request_id = workflow.start(case.requester, case.text)
    answers, approver, asked = list(case.answers), None, 0
    while tasks := [t for t in workflow.inbox.pending() if t["request_id"] == request_id]:
        task = tasks[0]
        if task["kind"] == "clarify":
            asked += 1
            reply = answers.pop(0) if answers else "I don't know."
            workflow.answer(task["task_id"], task["assignee"], reply)
        else:
            approver = task["assignee"]
            workflow.decide(task["task_id"], task["assignee"], decision)
    status = workflow.status(request_id)
    return {"id": case.id, "approver": approver, "clarifications": asked,
            **{k: status[k] for k in ("vendor_id", "total_cents", "status")}}


def score(results: list[dict], cases: list[Case]) -> list[tuple[str, int, int, float, float]]:
    rows = []
    for name in FIELDS:
        pairs = [(r[name], c.expect[name]) for r, c in zip(results, cases) if name in c.expect]
        ok = sum(got == want for got, want in pairs)
        rows.append((name, ok, len(pairs), *wilson_interval(ok, len(pairs))))
    ok = sum(all(r[k] == v for k, v in c.expect.items()) for r, c in zip(results, cases))
    rows.append(("whole case", ok, len(cases), *wilson_interval(ok, len(cases))))
    return rows


def report(rows: list[tuple[str, int, int, float, float]]) -> str:
    lines = [f"{'step':<12}{'correct':>10}{'95% CI':>15}"]
    lines += [f"{name:<12}{ok:>5}/{n:<4}{lo:>9.2f}-{hi:.2f}" for name, ok, n, lo, hi in rows]
    return "\n".join(lines)
```

```python
"""run_workflow.py — the workflow on your labelled requests with your model: every clarification answered
from the case, every approval approved. Prints the score per step, the cost per request and the audit."""
import json
import tempfile
from pathlib import Path

from procure.audit import audit
from procure.erp import Erp
from procure.evaluate import Case, report, run_case, score
from procure.models import OpenAIChat
from procure.workflow import Workflow

HERE = Path(__file__).parent

if __name__ == "__main__":
    cases = [Case(**json.loads(line)) for line in (HERE / "requests.jsonl").read_text().splitlines() if line]
    erp = Erp()
    erp.db.executescript((HERE / "seed.sql").read_text())
    model = OpenAIChat()
    workflow = Workflow(model, erp, str(Path(tempfile.mkdtemp()) / "workflow.db"))
    results = []
    for case in cases:
        results.append(run_case(workflow, case))
        print(json.dumps(results[-1]), flush=True)
    print(report(score(results, cases)))
    print(f"per request: {model.calls / len(cases):.1f} model calls, "
          f"{(model.prompt_tokens + model.completion_tokens) / len(cases):,.0f} tokens")
    print("audit:", audit(erp) or "no problems")
```

Each line of `requests.jsonl` is one labelled case. One of them, shown over several lines:

```json
{"id": "clarify", "requester": "ana@example.com",
 "text": "We need 4 webcams from Dell for the meeting rooms.",
 "answers": ["$95 each, cost center CC-410"],
 "expect": {"vendor_id": "V-100", "total_cents": 38000, "approver": null, "status": "ordered"}}
```

The file in the repository has nine such cases, one for each path through the policy: an automatic
order, "our usual supplier", a manager approval, the finance limit, a requester's own cost center, a
purchase over budget, a blocked vendor, a pending vendor and a missing price. Grow it to 30–50 from
real requests. The runner approves every approval, so that each case reaches its labelled final status;
the tests cover rejections and timeouts.

**Reference results.** We have no model results to give you: the run needs your model, and its numbers
are yours to produce. What we can give is the bar from Chapter 9's small model: in §9.12 the shop's
single agent passed 12 of its 24 tasks (95% CI 0.31–0.69). The workflow here gives a model much less to
decide, so expect the step scores to be well above an agent's task success, and expect the audit to
find nothing; if it finds anything, that is a bug in your code, not in the model.

## 17. Resume-Ready Project Description

Fill the brackets with your own measured values; the formats follow §13.4.

```text
One line
  Built a purchase-request workflow with three narrow agents and durable human approval (LangGraph,
  FastAPI): [X]% of [N] labelled requests handled correctly end to end, zero policy violations by
  independent audit, [k] model calls per request.

One paragraph
  Purchase requests took [days] to route by hand. I automated the path with three narrow agents
  (reading the request, matching the vendor with read-only tools, briefing the approver) inside a
  workflow whose routing, approvals and writes are code. Runs wait days for an approver and survive
  restarts without ordering twice, using checkpoints, idempotency keys and atomic task claims, all
  covered by tests that fail when any rule is removed. On [N] labelled requests: vendor [a]%, total [b]%,
  approver [c]%, end to end [X]% ([CI]), at [k] model calls per request; the audit found [0]
  violations. [link]
```

Two-minute version: the manual process and what goes wrong in it (20 s); why the path is code and the
agents are narrow, with Chapter 9's supervisor result as the reason (30 s); durability: the three rules
for waiting steps and idempotent writes (30 s); the evaluation by step and the audit (30 s); what you
would automate next (10 s).

## Extensions

1. **A single-agent baseline.** One agent with every tool, including placing the order behind
   LangChain's `HumanInTheLoopMiddleware` (§9.11), on the same labelled requests. Compare whole-case
   accuracy, audit findings, model calls and tokens with the workflow, as §9.12 compared designs.
2. **Production storage and workers.** `PostgresSaver`, the inbox in Postgres, a queue and workers, and
   a kill test: stop a worker in the middle of each step and check that every request finishes once.
3. **Approve with edits.** Let the approver change quantities or the vendor before approving (§9.11), and
   re-run `check` on the edited request, so that an edit cannot bypass the policy.
4. **Three quotes above a limit.** For large purchases, fan out a sourcing agent to several vendors in
   parallel (LangGraph's `Send`) and add the quotes to the brief.
5. **The ERP tools as an MCP server** (§9.3), so that other agents in the company use the same read-only
   tools with the same limits.
6. **Approval analytics.** Approval rates and review times per tier and per approver, with an alert on
   rubber-stamping (§9.13).

## Key Takeaways

- Fix the path in code when it is known; use agents only inside the steps that need language.
- Give each agent only the context, tools and permissions its step needs; let no model write.
- Keep every decision a rule can make (totals, approvers, budgets, separation of duties) in code.
- A waiting step re-runs from its start: keep model calls and writes in their own steps, make anything
  before the wait idempotent, and key every write by the request.
- Score each step separately, and audit the policy independently of the workflow.

## References

- Course sections: §4.5, §9.1, §9.3, §9.9–9.14, §9.16, §11.5, §11.14, §11.16, §11.18, §13.4; Lab 1.4; P3.
- LangChain, *LangGraph: Persistence*: https://docs.langchain.com/oss/python/langgraph/persistence
- LangChain, *LangGraph: Interrupts*: https://docs.langchain.com/oss/python/langgraph/interrupts
- LangChain, *Human-in-the-Loop Middleware*:
  https://docs.langchain.com/oss/python/langchain/human-in-the-loop
- Anthropic, *Building Effective Agents* (2024):
  https://www.anthropic.com/engineering/building-effective-agents
- Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* (2025): https://arxiv.org/abs/2503.13657
- OWASP, *LLM06:2025 Excessive Agency*: https://genai.owasp.org/llmrisk/llm062025-excessive-agency/
- Temporal, *Documentation*: https://docs.temporal.io/
