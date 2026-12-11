# SD03 — Multi-Agent Workflow Platform

> **Difficulty:** Hard · **Time:** 60 minutes · **Chapters:** 9, 11, 12 · **Roadmap:** week 19, again in
> week 26 · **Capstone:** variant C, the analytics assistant (§13.1), is the worked workflow in the deep
> dives
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026.

## The Prompt

"Design a platform on which internal teams build and run AI agent workflows for back-office work: for
example, an analytics assistant that answers business questions from the data warehouse, or a refunds
workflow that checks an order, drafts a refund and waits for a manager's approval. Some workflows use
several specialized agents. Runs can take seconds or, when they wait for people, days."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| How many teams and workflows? | 30 teams, about 200 workflow definitions |
| Volume? | 100,000 runs a day, peaks at five times the average; about 6 model calls and 3 tool calls per run |
| What can workflows touch? | Internal APIs, a read-only data warehouse, ticketing and email |
| How many runs need a person? | About 10% wait for an approval; a few wait for days |
| Who is accountable for an action? | The employee who started the run; every action is audited |
| Models? | Hosted APIs through the company's gateway; teams choose per step |
| What do teams write? | Workflow definitions in code (Python), with tools and prompts versioned in their repositories |

## 2. Requirements

**Functional.** Define workflows as graphs of steps (model calls, tool calls, approvals, sub-agents);
start runs from an API, a schedule or an event; pause for approval and resume; show each run's trajectory;
let teams evaluate a workflow version before releasing it.

**Non-functional.** No side effect may happen twice, however often processes crash and retry. Every run
has budgets (model calls, tokens, time, cost). Permissions of the initiating user apply to every tool
call. Full audit trail. A broken workflow can be stopped at once without affecting others.

## 3. Estimates

- **Traffic.** 100,000 runs a day is 1.2 run starts a second on average, about 6 at peak; with 6 model
  calls per run, 7 model calls a second on average and about 35 at peak.
- **Tokens and cost.** Agent steps resend the growing conversation and the tool definitions: assume 6,000
  input and 400 output tokens per call. At Sonnet 5.5's prices that is \$0.016 per call, \$0.096 per run,
  \$9,600 a day, about \$290,000 a month. If 4,000 of the 6,000 input tokens are a static prefix
  (instructions and tool definitions) read from the prompt cache 90% of the time, a call costs \$0.0094
  and the month about \$170,000. Routing simple steps to a smaller model cuts further (§11.17).
- **State.** About 10 checkpoints of 20 KB per run: 20 GB a day, 1.8 TB for 90 days of retention.

Cost per run, not traffic, is what needs design attention: budgets and caching belong in the platform, not
in each team's code.

## 4. Baseline Architecture

```mermaid
flowchart TB
    T["Trigger<br/>API, schedule, event"] --> O["Orchestrator<br/>durable execution"]
    O <--> ST[("Run state and<br/>checkpoints")]
    O --> W["Workers<br/>run steps"]
    W --> MG["Model gateway<br/>routing, caching, budgets"]
    W --> PE["Policy check<br/>permissions, approvals"]
    PE --> TR["Tool registry<br/>schemas, idempotency"]
    TR --> SYS["Internal APIs,<br/>warehouse, email"]
    PE -- "needs approval" --> AP["Approval inbox"]
    AP -- "approve, edit, reject" --> O
    W --> AU[("Audit log<br/>and traces")]
    EV["Evaluation harness<br/>fake tools, task suites"] -.-> O
```

*Figure SD3.1 — A durable orchestrator runs each workflow's steps on workers; every model call goes
through the gateway and every tool call through a policy check, which may route it to a person.*

Teams define workflows as graphs: most steps are fixed, and agentic steps (a model choosing tools in a
bounded loop) appear only where the path depends on what earlier steps find (§9.1). The orchestrator
persists each step's result before the next starts, so a crash resumes from the last completed step.

## 5. Deep Dives

### Durable execution and exactly-once effects

Checkpointing gives at-least-once execution: a step that ran but crashed before its checkpoint runs again.
The platform therefore requires every side-effecting tool to accept an idempotency key, which the worker
derives from the run ID and step ID, and tools reject a repeated key. In §9.9's crash test, a resumed run
sent its email twice without keys and once with them. The model's output is checkpointed too, because a
repeated call can decide differently. Waiting for approval holds no worker: the run is persisted, the
approver's decision arrives as a signal, and any worker resumes it, even days later. A durable-execution
engine (Temporal, for example) or LangGraph with a database checkpointer provides these mechanics;
idempotent tools remain the platform's job.

### Tools, permissions and approvals

Tools are registered with a name, a description written for the model, a JSON schema with enums and
required fields, a risk tier and an idempotency contract. Descriptions are reviewed like code: in §9.3,
terse descriptions halved correct tool choice (0.508 to 0.267). A policy function in front of every tool
decides, in code, whether a call runs, needs approval or is refused, from the tool's tier, the arguments
(a refund's amount) and the initiating user's permissions. Identity and recipients come from the run's
context, never from model arguments. At registration, the platform flags workflows that combine private
data, untrusted input and an outbound channel, the lethal trifecta of §9.16, and requires one leg to be
removed or put behind approval.

### When several agents

The platform supports a supervisor that delegates to specialist agents, but treats it as a cost to
justify. In §9.12 a supervisor with two specialists passed 15 of 24 tasks against 12 for one agent, a
difference that was not significant and came mostly from the specialists' shorter tool lists, while
doubling model calls (3.7 against 1.8 per task). Use specialists for independent sub-tasks that benefit
from separate contexts, give each a complete brief, and measure routing accuracy separately: §9.12's
supervisor sent all 24 requests to the same specialist.

### The analytics workflow

The worked example for capstone variant C. Steps: retrieve the relevant tables and columns with their
descriptions from a schema index; generate SQL; check it with a guard that parses it, allows a single
`SELECT`, adds a row limit and runs it on a read-only role with row-level security by region and a
statement timeout; execute; check the result (empty, implausibly large); answer with the numbers, the SQL
shown to the user, and a chart. In §9.7 the guard, not the model, stopped both destructive statements.
Feeding execution errors back to the model fixed nothing there, because most wrong queries ran without
error and returned wrong rows, so correctness must be measured, not assumed: execution accuracy on a
labeled set such as Spider's 10,181 questions, plus the company's own questions with reviewed SQL.

## 6. Evaluation

- **Per workflow, before release.** A task suite run against fake tools and seeded data, each task in
  several phrasings and several runs. Report pass^k as well as pass@k: in §9.14 the agent solved 20 of 24
  tasks at least once in four phrasings but 0 of 24 every time.
- **Trajectory as well as outcome.** Expected tools and arguments, forbidden actions, and whether the
  answer is supported by tool results; outcome-only grading in §9.14 counted 9 of 39 right outcomes that
  were reached without the expected tools.
- **Cost and latency per run** as release criteria, with percentiles.
- **Release gate.** A new workflow version is compared with the current one on the same suite, with a
  paired test; in-flight runs finish on the version they started with.
- **Online.** Success rate, approval rejection and edit rates (a reviewer who edits often is telling you
  what the model gets wrong), escalations, budget exhaustion, and sampled trajectory reviews.

## 7. Operations

| Failure | Mitigation |
|---|---|
| A loop that never ends | Hard budgets per run on model calls, tokens, time and cost; loop detection on repeated identical calls |
| A tool fails transiently | Retry in the tool layer for reads and idempotent writes; the model sees only errors it can act on (§9.15) |
| A multi-step change fails halfway | Saga with compensating actions written by engineers; irreversible steps last and behind approval |
| A bad workflow version | Kill switch per workflow; versioned releases; runs pinned to their version |
| Prompt injection through retrieved text or tickets | Fixed plans where possible, approval on outbound actions, quarantined reading of untrusted text |
| Approvals pile up | Approval SLAs, reminders, timeouts that end runs safely; track approval rates per tier |
| Cost overrun | Budgets per run, team and workflow; the gateway enforces them |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Control flow | Graphs with bounded agentic steps | Free-running agents | Testable, cheaper, safer; agents only where needed |
| Durability | A durable-execution engine or database checkpointer | Process memory and retries | Runs that wait days cannot live in memory |
| Approval rules | Policy code in front of tools | Instructions in the prompt | Code cannot be talked out of a rule (§9.13) |
| Multi-agent | Allowed, justified by measurement | Default for every workflow | Doubles calls for gains that may come from better tools |
| Model access | Through a shared gateway | Direct provider SDKs per team | Budgets, caching, fallback and audit in one place |

## 9. Follow-up Questions

- *A manager approves a refund three days after the request. What happens to the run?* (The orchestrator
  resumes it from its checkpoint with the decision; the refund tool runs with its idempotency key, and the
  run continues with the next step.)
- *A tool's API changes. How do workflows find out?* (Tool schemas are versioned in the registry; contract
  tests run against the real API in CI; workflows pin tool versions.)
- *How do you let teams test without touching production systems?* (Fake tool implementations with seeded
  data, the same interface as production, used by the evaluation harness, §9.4.)
- *The analytics agent returns a plausible but wrong number.* (Show the SQL and the row count, test on a
  labeled set by execution, and add checks against known totals for the most-used metrics.)
- *When would you allow code execution?* (In a sandbox with no network or an allow-listed egress, CPU and
  time limits, and no credentials.)
- *How does an auditor reconstruct what happened?* (The audit log records every model call with its prompt
  version, every tool call with arguments, policy decision and result, and every approval with the
  approver.)

## 10. What a Strong Answer Includes

- Workflows before agents, and agents bounded by budgets.
- Durable execution with idempotency keys on every side effect, and the reason checkpoints alone are not
  enough.
- Permissions and approvals in code in front of the tools, identity from the run context.
- Skepticism about multi-agent designs, with a way to measure whether they help.
- Evaluation with fake tools, several phrasings, pass^k and trajectory grading.

**Go deeper:** §9.1–§9.17, §11.5, §11.12, §12.9 · [File 06](../06_Agents_Fine_Tuning_and_Evaluation.md),
Q78–Q88 · Projects P3 and P4, and the capstone, variant C.
