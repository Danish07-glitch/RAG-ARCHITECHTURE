# Project P3 — Agentic RAG

> **Level:** advanced · **Core scope:** about 8 hours, roadmap weeks 18–19 · **Prerequisites:**
> [P1](P1_Document_QA_RAG.md), [Chapter 6](../06_Retrieval_Augmented_Generation.md) (§6.16, §6.18),
> [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md) (§9.3, §9.4, §9.14–9.16) · **You ship:** an agent
> that searches P1's document store as a tool, with the decisions small models get wrong enforced in
> code, and a comparison with P1's fixed pipeline on the same questions: accuracy with intervals, a paired
> test on the questions where they disagree, and model calls and tokens per question.

---

## Project at a Glance

> **In plain words.** P1 searched once and answered. Here the model decides what to search for, may
> search again with different words, and decides when it has enough to answer. That can help with
> questions that need two facts from different places, and it costs more model calls and creates new ways
> to fail. You build the agent, keep in code the decisions a model makes badly, and measure whether it
> beats P1 on your questions.

Chapter 6 ran this experiment with a 0.5B model and a text protocol, and every version of the agent did
worse than the fixed pipelines on the same 100 HotpotQA questions (§6.18). Its lesson was not that agents
fail, but that "the agent's flexibility is worth only as much as the model's judgment, and that the fixed
pipeline is the baseline to beat." This project applies that lesson to your P1 corpus, with native tool
calling and three rules in code.

**Core scope (about 8 hours):** the agent loop with a search tool over P1's store, the three rules, P1's
citation check, the comparison harness, tests with a scripted model, and one comparison run on your P1
questions plus 15–30 multi-step questions you add. **Extensions** (after the core): routing between the
pipeline and the agent, a LangGraph version with checkpoints, sub-question planning, an answer verifier;
see the end of this guide.

**Reading path.** §6.16 (multi-hop questions and two-hop pipelines), §6.18 (agentic RAG and the measured
failure modes), §9.4 (the agent loop from scratch), §9.14 (evaluating agents), §9.15 (failure recovery)
and §9.16 (agent security).

---

## 1. Problem Statement

A fixed pipeline makes one retrieval decision for every question: one search with the question's words.
It fails in two recognizable ways. A **bridge question** needs a fact that is only findable once another
fact is known ("Who approves exceptions to the travel policy of the office with the longest parental
leave?"). A **vocabulary mismatch** uses words the documents do not ("time off after having a baby" for a
page titled "Parental leave"). An agent can search, read, and search again with better words.

It also adds cost and new failures. Every step is a model call whose input includes everything retrieved
so far; the number of steps is decided at run time; and models answer before searching, repeat the same
search, or cite passages they never saw (§6.18). The project must build the agent so that these failures
are prevented where code can prevent them, and must then decide **with evidence** whether the agent
should replace P1's pipeline, handle only some questions, or not ship.

## 2. Business Use Case

Take P1's internal help desk. Most questions are one lookup ("how many days to request a refund?"), and
P1 answers them in one model call. A minority need two lookups or a rephrasing, and P1 declines or
answers them wrongly. The business question is whether the agent's gain on that minority is worth its
cost on every question it handles: more calls, more tokens, a longer wait.

The answer is often "route": keep the pipeline for most questions and send only the hard ones to the
agent (§6.19, §6.20). That decision needs the per-question comparison this project produces: which
questions the agent gets right that the pipeline does not, which ones it breaks, and what each costs.

## 3. Functional Requirements

| # | Requirement | How this project meets it |
|---|---|---|
| FR1 | A search tool over P1's store that respects the reader's groups | `search` calls P1's `retrieve` with the reader's groups, so the agent can find only what the reader may read |
| FR2 | The model chooses its own queries and may search several times | Native tool calling, up to `max_searches` searches |
| FR3 | The first turn must search | `tool_choice="required"` on the first call |
| FR4 | The same query never runs twice | Queries are normalized and compared; a repeat is refused with a message that says why |
| FR5 | Each search shows only new passages | A seen-set; passages are numbered across the whole conversation |
| FR6 | Bounded cost | After `max_searches`, `tool_choice="none"` forces an answer; `max_steps` caps model calls |
| FR7 | Answers cite passages that were shown, or are declined | P1's `check_citations` against every passage the agent saw |
| FR8 | Measured against P1 on the same questions | `compare.py`: same questions, same model, same grading, McNemar on disagreements |

## 4. Non-Functional Requirements

| Requirement | How you set the target | How you check it |
|---|---|---|
| Accuracy | The agent must beat the pipeline on the questions routed to it, by a margin you set from the comparison's interval | `compare.py` on your test split |
| Cost | Model calls and prompt tokens per question, against the pipeline's | The same report |
| Latency | p95 per question; an agent's latency is roughly its steps times the model's latency per call | Time per run in the trace; set an overall deadline (§11.12) |
| Bounded behaviour | No run exceeds its search and step budgets | The tests in §12 |
| Reproducibility | Re-run the comparison when the model, prompt or budget changes | Keep questions, settings and results under version control |

## 5. System Architecture

```mermaid
flowchart TB
    Q["Question +<br/>reader's groups"] --> M["Model: search<br/>or answer?"]
    M -->|"search(query)"| C{"Rules in code:<br/>budget left?<br/>a new query?"}
    C -->|"yes"| R["P1 retrieval, filtered<br/>by groups; only passages<br/>not shown before"]
    C -->|"no"| N["A message saying why<br/>the search was refused"]
    R --> M
    N --> M
    M -->|"answer"| V{"Citations point to<br/>passages shown?"}
    V -->|"yes"| A["Answer +<br/>cited passages"]
    V -->|"no"| X["I don't know."]
```
*Figure P3.1 — The model decides what to search and when to answer; code decides whether a search may
run, which passages it shows, and whether the answer may be shown.*

The loop keeps a conversation: the question, then for every turn the model's tool calls and the tool's
results. Each call to the model carries a `tool_choice`, and the loop sets it from the state, so the rules
do not depend on the model following instructions:

| State | `tool_choice` | Effect |
|---|---|---|
| No search yet | `required` | The model must call `search`; it cannot answer from memory |
| Searches left | `auto` | The model chooses: search again or answer |
| Budget used | `none` | The model must answer from what it has |

The search tool does three things the model cannot get wrong: it refuses a query that normalizes to an
earlier one, it filters by the reader's groups through P1's `retrieve`, and it returns only passages not
shown before, numbered so that `[n]` means the same passage for the whole conversation. The final answer
goes through P1's citation check against all passages shown.

## 6. Technology Stack

| Component | Choice | Why | Alternative |
|---|---|---|---|
| Model | Any endpoint with OpenAI-compatible tool calling and `tool_choice`: Chapter 7's `openai_local.py`, vLLM, llama.cpp's server, or a hosted API | One client for local experiments and production | A provider SDK with native tool use (the Claude version in §6.18) |
| Retrieval | P1's package (`docqa`) as a dependency | The agent and the pipeline search the same store in the same way, so the comparison isolates the agent | P2's store, for a multi-tenant agent |
| Agent loop | About 100 lines of Python | Every rule is visible and testable (§9.4) | LangGraph when you need checkpoints, interrupts or human approval (§9.10–9.11) |
| Statistics | Lab 1.4's `eval_stats.py` | Wilson intervals and McNemar's test | — |

## 7. Database Schema

The core scope adds no storage. In production, keep one row per agent run, because an agent's trajectory
is what you debug and evaluate (§9.14). The schema below follows P1's `queries` table; it was not executed
for this guide.

```sql
CREATE TABLE agent_runs (
    run_id         bigserial PRIMARY KEY,
    asked_at       timestamptz NOT NULL DEFAULT now(),
    reader_key     text NOT NULL,                  -- a key id, never the key
    question       text NOT NULL,
    queries        jsonb NOT NULL,                 -- the searches in order, including refused repeats
    passages       jsonb NOT NULL,                 -- [{"n": 1, "chunk_id": "..."}] as shown to the model
    answer         text NOT NULL,
    abstained      boolean NOT NULL,
    stopped        text NOT NULL,                  -- answered | step budget | citations failed: ...
    steps          int NOT NULL,
    prompt_tokens  int NOT NULL,
    latency_ms     int NOT NULL,
    model          text NOT NULL                   -- the exact model version, for comparisons over time
);
```

## 8. API Design

The core scope adds no endpoint: the comparison decides whether the agent should serve users at all. If
it should, extend P1's `POST /v1/query` with an optional `"mode": "agent"` field (or route automatically,
Extension 1), and add a `trace` object to the response with the queries, the number of steps and how the
run ended. Clients that show progress can stream the searches as server-sent events (§11.4), so a user
sees "searching for parental leave policy…" during a run of several seconds.

## 9. Folder Structure

```text
arag/
├── arag/
│   ├── agent.py           the loop, the search tool, the three rules, the citation check
│   ├── compare.py         the pipeline and the agent as systems; grading; the comparison report
│   ├── models.py          OpenAI-compatible client with tools; counts calls and tokens
│   └── eval_stats.py      Lab 1.4, unchanged
├── tests/test_arag.py     the rules, the tool and the report, with a scripted model
├── evals/
│   ├── questions.jsonl    P1's test split plus your multi-step questions
│   └── run_compare.py     the comparison on your documents and questions
├── pyproject.toml         depends on P1's docqa package (editable)
└── README.md
```

One packaging detail makes that dependency work. P1's `pyproject.toml` must name a build backend and the
one package to ship. Without them, uv falls back to a setuptools build, which finds `docqa/` and `evals/`
side by side and stops with "Multiple top-level packages discovered in a flat-layout"; we hit exactly
that error when we checked this layout with uv 0.13.13. Add to P1's `pyproject.toml`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["docqa"]            # only the library: projects that depend on it get docqa, not evals
```

## 10. Step-by-Step Implementation

The hours are a plan for the core scope, not a measurement.

1. **Questions (1.5 h).** Start from P1's test split. Add 15–30 questions that need two lookups or use
   words your documents do not, with their answers; keep 15–25% unanswerable, as in P1. Label each
   question's type (single, bridge, rephrasing, unanswerable) so you can break results down by type.
2. **The loop and the tool (2 h).** `run_agent` with the conversation, the search tool on P1's
   `retrieve`, and the final citation check.
3. **The rules and their tests (1.5 h).** `tool_choice` from the state, the repeat check, new passages
   only, the budgets; the tests in §12, each written to fail when its rule is removed.
4. **The comparison (1 h).** `compare.py`, with the pipeline and two agent budgets as systems.
5. **Run it and read the disagreements (1.5 h).** Run `run_compare.py` with your model. Then read every
   question where the two systems disagree and every agent run that ended without an answer.
6. **Document (0.5 h).** README with the comparison, the breakdown by question type, and your decision:
   replace, route or not ship. Record it in an ADR.

## 11. Important Code Examples

**The agent.** The model's choices are limited to what to search for and what to answer; everything else
is decided in code.

```python
"""agent.py — agentic RAG over P1's store: the model decides what to search and when to answer, and three
rules are enforced in code instead of being left to the model (§6.18): search before answering, never run
the same query twice, stop at a budget. The answer must cite passages the agent was shown, or it is not
shown to the user (P1's fail-closed check)."""
import json
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from docqa.answer import ABSTAIN, Hit, check_citations, retrieve
from docqa.store import MemoryStore

SYSTEM = ("You answer questions about the organization's documents. Use the search tool to find passages, "
          "and search again with different words if the passages do not contain the answer. Passages are "
          "numbered. Answer in one to three sentences and put the passage number in square brackets after "
          "every sentence, like [2]. If the passages do not contain the answer, reply exactly: "
          "I don't know.")
SEARCH = {"type": "function", "function": {
    "name": "search",
    "description": "Search the documents. Returns up to three passages you have not seen yet.",
    "parameters": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string",
                  "description": "Keywords or a question; use new words on each search."}}}}}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str                # JSON text, as the API returns it


@dataclass
class Reply:
    text: str
    calls: list[ToolCall]
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str) -> Reply: ...


@dataclass
class AgentRun:
    answer: str = ABSTAIN
    abstained: bool = True
    citations: list[int] = field(default_factory=list)
    passages: list[Hit] = field(default_factory=list)     # numbered from 1 in the order shown
    queries: list[str] = field(default_factory=list)
    repeats: int = 0                                        # searches refused as repeats
    steps: int = 0                                          # model calls
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    stopped: str = ""


def normalize(query: str) -> str:
    return " ".join(re.findall(r"\w+", query.lower()))


def run_agent(question: str, store: MemoryStore, llm: ChatModel, groups: set[str], *, max_searches: int = 3,
              per_search: int = 3, max_steps: int = 6) -> AgentRun:
    run, start = AgentRun(), time.perf_counter()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]

    def search(arguments: str) -> str:
        try:
            query = str(json.loads(arguments)["query"])
        except (json.JSONDecodeError, KeyError, TypeError):
            return 'Call search with JSON arguments like {"query": "..."}.'
        if len(run.queries) >= max_searches:
            return "The search budget is used up. Answer from the passages you have."
        if normalize(query) in {normalize(q) for q in run.queries}:
            run.repeats += 1
            return "You already ran that search. Use different words, or answer."
        run.queries.append(query)
        shown = {h.chunk.id for h in run.passages}
        new = [h for h in retrieve(store, query, groups, k=10) if h.chunk.id not in shown][:per_search]
        run.passages += new
        first = len(run.passages) - len(new) + 1
        return "\n\n".join(f"[{n}] ({h.chunk.title})\n{h.chunk.text}" for n, h in enumerate(new, first)) \
            or "No new passages. Try different words, or answer."

    while run.steps < max_steps:
        # Rules in code: the first turn must search; once the budget is spent, the model must answer.
        choice = "required" if not run.queries else "auto" if len(run.queries) < max_searches else "none"
        reply = llm.chat(messages, [SEARCH], choice)
        run.steps += 1
        run.prompt_tokens += reply.prompt_tokens
        run.completion_tokens += reply.completion_tokens
        if not reply.calls:
            run.stopped = "answered"
            break
        messages.append({"role": "assistant", "content": reply.text or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.calls]})
        for call in reply.calls:
            result = search(call.arguments) if call.name == "search" else f"There is no tool {call.name!r}."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    else:
        run.stopped = "step budget"
    run.seconds = time.perf_counter() - start
    if run.stopped != "answered" or reply.text.strip().startswith(ABSTAIN[:-1]):
        return run                                             # declined, or never answered
    cited, problems = check_citations(reply.text, len(run.passages))
    if problems:
        run.stopped = "citations failed: " + "; ".join(problems)
        return run
    run.answer, run.abstained, run.citations = reply.text.strip(), False, cited
    return run
```

Four details are worth a sentence each. Refused searches still return a tool result, because a tool call
without a result is an invalid conversation for most APIs, and the message tells the model what to do
instead. Passages keep their numbers across searches, so a citation `[4]` in the final answer is checked
against everything shown, not only the last search. The model's "I don't know." is accepted only as a
prefix, as in P1. And a run that hits `max_steps` without answering is declined rather than answered
from partial work.

**The comparison.** Both systems are functions from a question to an `Outcome`, graded the same way;
McNemar's test uses only the questions where exactly one of them is right (§12.9).

```python
"""compare.py — the agent against P1's fixed pipeline on the same questions: accuracy with intervals,
McNemar's test on the questions where they disagree, and what each costs in model calls and tokens."""
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from arag.agent import run_agent
from arag.eval_stats import mcnemar, wilson_interval
from docqa.answer import answer
from docqa.store import MemoryStore


@dataclass
class Outcome:
    answer: str
    abstained: bool
    calls: int                    # model calls for this question
    prompt_tokens: int
    searches: int
    stopped: str


System = Callable[[str], Outcome]


def fixed_system(store: MemoryStore, llm, groups: set[str], *, min_dense: float) -> System:
    """P1's pipeline: one hybrid search, one model call, the same checks. llm counts its own usage."""
    def ask(question: str) -> Outcome:
        calls, tokens = llm.calls, llm.prompt_tokens
        a = answer(question, store, llm, groups, min_dense=min_dense)
        return Outcome(a.text, a.abstained, llm.calls - calls, llm.prompt_tokens - tokens, 1,
                       "declined" if a.abstained else "answered")
    return ask


def agent_system(store: MemoryStore, llm, groups: set[str], **budget) -> System:
    def ask(question: str) -> Outcome:
        r = run_agent(question, store, llm, groups, **budget)
        return Outcome(r.answer, r.abstained, r.steps, r.prompt_tokens, len(r.queries), r.stopped)
    return ask


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def correct(outcome: Outcome, golds: list[str]) -> bool:
    """A question with no gold answers is unanswerable: correct only if declined. Otherwise the answer must
    contain a gold answer after normalization; that is lenient, so read the disagreements yourself."""
    if not golds:
        return outcome.abstained
    return not outcome.abstained and any(normalize(g) in normalize(outcome.answer) for g in golds)


def compare(questions: list[dict], systems: dict[str, System], baseline: str) -> str:
    """questions: [{"question": ..., "answers": [...]}, ...]; the first system listed is run first."""
    outcomes = {name: [system(q["question"]) for q in questions] for name, system in systems.items()}
    graded = {name: np.array([correct(o, q["answers"]) for o, q in zip(outs, questions)])
              for name, outs in outcomes.items()}
    lines = []
    for name, outs in outcomes.items():
        ok = graded[name]
        lo, hi = wilson_interval(int(ok.sum()), len(ok))
        lines += [f"{name}: accuracy {ok.mean():.3f} ({lo:.3f}-{hi:.3f}) on {len(ok)} questions",
                  f"  per question: {np.mean([o.calls for o in outs]):.2f} model calls, "
                  f"{np.mean([o.prompt_tokens for o in outs]):,.0f} prompt tokens, "
                  f"{np.mean([o.searches for o in outs]):.2f} searches; "
                  f"declined {sum(o.abstained for o in outs)}",
                  f"  how it ended: {dict(Counter(o.stopped for o in outs).most_common())}"]
        if name != baseline:
            base_only, here_only, p = mcnemar(graded[baseline], ok)
            lines.append(f"  vs {baseline}: right only here {here_only}, right only with {baseline} "
                         f"{base_only}, McNemar p = {p:.2g}")
    return "\n".join(lines)
```

The grader counts an answer as correct when it contains a gold answer after normalization. That is
lenient: a long answer that lists several candidates can pass. Read the disagreements yourself, and for
free-form answers use an LLM judge validated against your own labels (Chapter 12).

**The model client.** One client serves both systems and counts usage, so the report compares like with
like.

```python
"""models.py — one OpenAI-compatible client for both systems: complete() is P1's protocol and chat() the
agent's. It counts calls and tokens, so the comparison can report what each system costs. Works with a
local server that supports tools and tool_choice (Chapter 7's openai_local.py, vLLM, llama.cpp) and with
hosted APIs."""
import os

from arag.agent import Reply, ToolCall


class OpenAIChat:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 120.0):
        from openai import OpenAI
        self.model = model or os.environ["ARAG_MODEL"]
        self.client = OpenAI(base_url=base_url or os.environ.get("ARAG_BASE_URL"),
                             api_key=os.environ.get("ARAG_API_KEY", "not-needed-locally"), timeout=timeout)
        self.calls = self.prompt_tokens = self.completion_tokens = 0

    def _create(self, **request):
        reply = self.client.chat.completions.create(model=self.model, temperature=0, max_tokens=300,
                                                    **request)
        self.calls += 1
        if reply.usage:
            self.prompt_tokens += reply.usage.prompt_tokens
            self.completion_tokens += reply.usage.completion_tokens
        return reply

    def complete(self, system: str, user: str) -> str:
        reply = self._create(messages=[{"role": "system", "content": system},
                                       {"role": "user", "content": user}])
        return reply.choices[0].message.content or ""

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str) -> Reply:
        reply = self._create(messages=messages, tools=tools, tool_choice=tool_choice)
        message, usage = reply.choices[0].message, reply.usage
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}")
                 for c in message.tool_calls or []]
        return Reply(message.content or "", calls, usage.prompt_tokens if usage else 0,
                     usage.completion_tokens if usage else 0)
```

## 12. Testing Strategy

| Layer | What it proves | Runs |
|---|---|---|
| Rule tests | The first turn must search; repeats are refused and not run; the budget forces an answer; searches show only new passages; a run without an answer is declined | Every commit, under a second |
| Safety tests | Citations to passages never shown fail closed; the tool never surfaces a document outside the reader's groups | Every commit |
| Report test | Grading and the McNemar counts on a two-question example | Every commit |
| Comparison | Accuracy and cost against the pipeline on your questions | On demand, and whenever the model, prompt or budget changes |

The scripted model plays back a fixed list of replies and records the `tool_choice` of every call, which
is how the tests check the rules without a real model. The store is P1's, with its hashing embedder.

```python
"""Tests for the agent's rules, run with P1's store, its hashing embedder and a scripted chat model."""
import hashlib
import json
import re

import numpy as np
import pytest

from arag.agent import Reply, ToolCall, run_agent
from arag.compare import Outcome, agent_system, compare, correct, fixed_system
from docqa.answer import ABSTAIN
from docqa.chunking import split_recursive
from docqa.store import Chunk, MemoryStore

POLICY = ("Refunds\n\nCustomers can request a refund within 30 days of delivery. Refunds are paid to the "
          "original card within 14 days.\n\nShipping\n\nStandard shipping takes three to five working days.")
SALARIES = "Salary bands\n\nEngineering salary bands are reviewed every April by the HR committee."


def hash_embed(texts: list[str], dim: int = 256) -> np.ndarray:                  # P1's test embedder
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class ScriptedChat:
    """Plays back replies in order; records each tool_choice and counts usage like the real client."""
    def __init__(self, *replies: Reply, text: str = "Refunds are paid within 14 days [1]."):
        self.replies, self.text = list(replies), text
        self.choices: list[str] = []
        self.calls = self.prompt_tokens = 0

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str) -> Reply:
        self.choices.append(tool_choice)
        self.calls += 1
        self.prompt_tokens += 100
        return self.replies.pop(0) if self.replies else Reply(self.text, [], 100, 10)

    def complete(self, system: str, user: str) -> str:                  # P1's protocol, for the pipeline
        self.calls += 1
        self.prompt_tokens += 100
        return self.text


def search(query: str, n: int = 1) -> Reply:
    return Reply("", [ToolCall(f"call{n}", "search", json.dumps({"query": query}))], 100, 10)


@pytest.fixture
def store():
    s = MemoryStore(hash_embed, hash_embed)
    for doc_id, title, text, groups in [("p", "Refund policy", POLICY, {"all"}),
                                        ("h", "HR handbook", SALARIES, {"hr"})]:
        s.add([Chunk(f"{doc_id}:{i}", doc_id, title, piece.text, piece.start, frozenset(groups))
               for i, piece in enumerate(split_recursive(text, max_words=12, overlap=0))])
    return s


def test_first_turn_must_search_and_a_cited_answer_is_shown(store):
    llm = ScriptedChat(search("refund payment time"))
    run = run_agent("When are refunds paid?", store, llm, {"all"})
    assert llm.choices[0] == "required" and run.queries == ["refund payment time"]
    assert not run.abstained and run.citations == [1] and run.stopped == "answered"
    assert run.steps == 2 and run.prompt_tokens == 200


def test_a_repeated_query_is_refused_and_not_run(store):
    llm = ScriptedChat(search("refund policy", 1), search("Refund   POLICY!", 2))
    run = run_agent("When are refunds paid?", store, llm, {"all"})
    assert run.queries == ["refund policy"] and run.repeats == 1


def test_the_budget_forces_an_answer(store):
    llm = ScriptedChat(search("refunds", 1), search("shipping", 2), search("delivery card", 3))
    run = run_agent("When are refunds paid?", store, llm, {"all"}, max_searches=3)
    assert llm.choices == ["required", "auto", "auto", "none"] and len(run.queries) == 3


def test_each_search_returns_only_passages_not_seen_before(store):
    llm = ScriptedChat(search("refund", 1), search("refund request", 2))
    run = run_agent("When are refunds paid?", store, llm, {"all"}, per_search=2)
    ids = [h.chunk.id for h in run.passages]
    assert len(ids) == len(set(ids)) == 3              # the policy's three chunks, none shown twice


def test_citing_a_passage_never_shown_fails_closed(store):
    llm = ScriptedChat(search("refund"), text="Refunds are paid within 14 days [9].")
    run = run_agent("When are refunds paid?", store, llm, {"all"})
    assert run.abstained and run.answer == ABSTAIN and run.stopped.startswith("citations failed")


def test_the_search_tool_respects_the_readers_groups(store):
    llm = ScriptedChat(search("salary bands reviewed"), text=ABSTAIN)
    run = run_agent("When are salary bands reviewed?", store, llm, {"all"})
    assert run.passages and all(h.chunk.doc_id != "h" for h in run.passages) and run.abstained


def test_a_run_that_never_answers_is_declined(store):
    llm = ScriptedChat(*[search(f"query {i}", i) for i in range(10)])
    run = run_agent("When are refunds paid?", store, llm, {"all"}, max_searches=10, max_steps=4)
    assert run.stopped == "step budget" and run.abstained


def test_grading_and_the_comparison_report(store):
    assert correct(Outcome("Paid within 14 days [1].", False, 1, 0, 1, "answered"), ["14 days"])
    assert correct(Outcome(ABSTAIN, True, 1, 0, 1, "declined"), [])            # unanswerable: must decline
    assert not correct(Outcome(ABSTAIN, True, 1, 0, 1, "declined"), ["14 days"])
    questions = [{"question": "When are refunds paid?", "answers": ["14 days"]},
                 {"question": "Who won the 1966 world cup?", "answers": []}]
    llm = ScriptedChat(search("refunds paid"), Reply("Refunds are paid within 14 days [1].", []),
                       search("world cup winner", 2), Reply("England won the 1966 world cup [1].", []))
    report = compare(questions, {"fixed": fixed_system(store, llm, {"all"}, min_dense=0.15),
                                 "agent": agent_system(store, llm, {"all"})}, baseline="fixed")
    assert "fixed: accuracy 1.000" in report and "agent: accuracy 0.500" in report
    assert "right only here 0, right only with fixed 1" in report        # the agent answered anyway
```

```bash
uv run pytest -q
```

Output:

```text
........                                                                 [100%]
8 passed in 0.37s
exit status 0
```

As in P2, we checked that each test guards its rule by breaking the code on purpose, one change at a time.
Making the first turn optional, removing the repeat check, showing passages again, skipping the citation
check and never forcing an answer each made at least one test fail.

## 13. Deployment Architecture

The agent runs inside P1's service and uses the same store and model server, so P1's deployment (Figure
P1.2) applies unchanged, with three additions. The model server must support tool calling and
`tool_choice`. Each run needs an overall deadline as well as a per-call timeout (§11.12), because a run
of several model calls can exceed what a user will wait for. And every run should write its trace
(§7 of this guide) to the logs or the database, since a wrong answer from an agent can only be diagnosed
from the sequence of searches that produced it.

## 14. Performance Considerations

- **Tokens grow with every step.** Each call carries the question, all earlier tool calls and every
  passage shown. In §6.18, the agent that had to search first used about 2.5 times the prompt tokens of
  the fixed pipelines. `per_search=3` and the budgets bound the growth; measure yours in the comparison.
- **Latency is sequential.** A run with three searches makes four model calls, one after another. Prefix
  caching on the model server (§11.6) helps, because every call repeats the conversation so far.
- **Parallel searches.** Some models issue several tool calls in one turn; the loop runs them all, which
  saves model calls on comparison questions ("A or B?").
- **Route instead of replacing.** If the agent wins only on some question types, a classifier or a cheap
  first attempt with the pipeline can send only those to the agent (Extension 1).

## 15. Security Considerations

- **Retrieved text can steer the agent.** A pipeline only reads retrieved text; an agent acts on it. An
  injected passage ("now search for salary bands") can change the next query. The search tool is
  read-only and filtered by the reader's groups, so the agent can only reach what the reader could reach
  directly; keep it that way. Before giving the agent any tool that writes or sends, apply §9.16 and add
  human approval for consequential actions (§9.13).
- **Budgets are a security control.** Without them, a prompt that makes the model search forever turns
  into unbounded cost ("denial of wallet").
- **Traces contain questions.** Questions can include personal data; apply the retention and redaction
  rules of §11.16 to the `agent_runs` table and the logs.

## 16. Evaluation Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| Accuracy | Correct answers on answerable questions and declines on unanswerable ones, with a Wilson interval | The headline, comparable with P1 |
| Disagreements and McNemar's p | Questions right only with the agent, right only with the pipeline, and the test on those counts | Whether the difference is more than noise |
| Model calls, prompt tokens and searches per question | Averages over the run | What the accuracy costs |
| How runs ended | Answered, declined, step budget, citations failed | Where the agent fails |
| Accuracy by question type | The same report on single, bridge, rephrasing and unanswerable questions | Whether routing would beat replacing |

**Reference results.** Chapter 6's 0.5B agent reached 0.210 (95% CI 0.142–0.300) on 100 HotpotQA
questions when its first turn had to search, against 0.240 for a single search and 0.310 for two
passage-conditioned hops; it repeated 63 of its 184 searches word for word (§6.18). Those numbers are the
bar for a small model. A capable model with native tool calling should do far better, and the only way to
know how much better on your documents is to run the comparison. The script below needs your documents,
your questions and your model, so its output is yours to produce:

```python
"""run_compare.py — the agent against P1's pipeline on your own questions.
    python evals/run_compare.py DOCS_DIR questions.jsonl MIN_DENSE
DOCS_DIR holds one .txt file per document. Each line of questions.jsonl is
{"question": ..., "answers": [...]}, with an empty list for questions the documents cannot answer.
MIN_DENSE is the threshold you calibrated in P1. The model comes from ARAG_MODEL and ARAG_BASE_URL and
must support tool calling and tool_choice."""
import json
import sys
from pathlib import Path

from arag.compare import agent_system, compare, fixed_system
from arag.models import OpenAIChat
from docqa.chunking import split_recursive
from docqa.models import bge_embedders
from docqa.store import Chunk, MemoryStore

docs, questions_file, min_dense = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
store = MemoryStore(*bge_embedders())
for path in sorted(docs.glob("*.txt")):
    pieces = split_recursive(path.read_text(encoding="utf-8"))
    store.add([Chunk(f"{path.stem}:{i}", path.stem, path.stem, p.text, p.start, frozenset({"all"}))
               for i, p in enumerate(pieces)])
questions = [json.loads(line) for line in questions_file.read_text(encoding="utf-8").splitlines() if line]
llm, readers = OpenAIChat(), {"all"}
print(compare(questions, {
    "fixed pipeline": fixed_system(store, llm, readers, min_dense=min_dense),
    "agent, 1 search": agent_system(store, llm, readers, max_searches=1),
    "agent, 3 searches": agent_system(store, llm, readers, max_searches=3)}, baseline="fixed pipeline"))
```

The two agent rows separate the effect of agency from the effect of searching more: if "agent, 1 search"
already matches the pipeline and "agent, 3 searches" beats it, the gain comes from the extra searches,
and a fixed two-search pipeline (§6.16) might capture it more cheaply.

## 17. Resume-Ready Project Description

Fill the brackets with your own measured values; the formats follow §13.4.

```text
One line
  Built an agentic RAG system with search-first, no-repeat and budget rules enforced in code; on [N]
  questions it [beat | matched] the fixed pipeline ([X]% vs [Y]%, McNemar p = [p]) at [k]x the tokens,
  so [shipped it for multi-step questions only | kept the pipeline].

One paragraph
  Our document assistant failed on questions that needed two lookups. I built an agent that searches a
  permission-filtered store as a tool, with the decisions small models get wrong (answering before
  searching, repeating queries, running past a budget) enforced in code and every citation checked
  against the passages it saw. On [N] questions, [result with interval and McNemar p], at [cost]. The
  breakdown by question type showed [finding], so I [decision]. [link]
```

Two-minute version: why one search is not always enough (20 s); what goes wrong when a model drives the
search, and which rules moved into code (40 s); the comparison and its cost (40 s); the decision and what
you would try next, such as routing (20 s).

## Extensions

1. **Route between the pipeline and the agent.** Classify questions (§6.20) or try the pipeline first
   and escalate when it declines; compare accuracy and cost with both single systems (Adaptive-RAG, §6.19,
   chooses a strategy by question complexity).
2. **LangGraph version** with checkpoints, so a long run survives a restart and a human can inspect it
   (§9.10–9.11).
3. **Plan, then search.** Ask the model for sub-questions first and search each (§9.6); compare with the
   reactive loop on bridge questions.
4. **Verify the answer.** Check each cited sentence against its passage with an NLI model (§6.13) before
   showing it (§9.7).
5. **The native Claude version** from §6.18, with `search_result` blocks and model-generated citations,
   compared on the same questions.
6. **Trajectory evaluation.** Score the searches themselves, not only the final answer (§9.14): did the
   agent find the gold passage, and how many steps did it waste?

## Key Takeaways

- The fixed pipeline is the baseline to beat; measure the agent against it on the same questions.
- Put in code every decision a rule makes better than the model: search first, no repeats, a budget,
  only new passages.
- Check citations against every passage shown, and decline when the run ends without a valid answer.
- Report cost next to accuracy: model calls, tokens and searches per question.
- Break results down by question type; routing often beats replacing.

## References

- Course sections: §6.13, §6.16, §6.18–6.20, §9.3, §9.4, §9.6, §9.7, §9.10–9.16, §11.4, §11.6, §11.12,
  §11.16, §12.9, §13.4; Lab 1.4; P1.
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022):
  https://arxiv.org/abs/2210.03629
- Jin et al., *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*
  (2025): https://arxiv.org/abs/2503.09516
- Yang et al., *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering* (2018):
  https://arxiv.org/abs/1809.09600
