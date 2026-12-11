# SD05 — Multi-Tenant AI Assistant: A Support Copilot

> **Difficulty:** Hard · **Time:** 60 minutes · **Chapters:** 6, 9, 11, 12 · **Roadmap:** week 23, again
> in week 26 · **Capstone:** variant B, the support copilot (§13.1)
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026.

## The Prompt

"Design a software-as-a-service copilot for customer-support teams. Each client company connects its help
center and its order system. When an agent opens a ticket, the copilot drafts a reply grounded in that
company's articles and order data, and it can issue a refund once approved. Hundreds of companies will use
it."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| How many tenants and users? | 500 companies, 20,000 support agents |
| Volume? | About 40 drafts per agent per day: 800,000 a day, peaking at four times the average |
| Who sends the reply? | The human agent, after reviewing and editing the draft; the copilot never emails customers |
| Which actions? | Look up orders (read) and issue refunds (write), within per-tenant limits and approval rules |
| Per-tenant customization? | Tone, policies, refund limits, languages |
| Data residency? | EU tenants' data stays in an EU region |
| Isolation expectations? | Contractual: no tenant's data may influence another's answers |

## 2. Requirements

**Functional.** Draft a reply for a ticket with citations to help-center articles; show order details the
draft relies on; propose a refund with its amount and reason for approval; learn each tenant's style and
policies from configuration; let agents rate and edit drafts.

**Non-functional.** Tenant isolation in every layer; drafts within about 5 seconds; per-tenant quotas so
that one large tenant cannot starve others; credentials for tenants' order systems never exposed to the
model; audit of every action; regional data residency; cost per tenant that the pricing covers.

## 3. Estimates

- **Traffic.** 800,000 drafts a day is about 9 a second on average and 37 at peak.
- **Tokens.** About 2,500 static tokens (instructions, tenant policies, tool definitions), 1,500 for the
  ticket thread, 2,000 for retrieved articles and 500 for tool results: 6,500 input and 350 output tokens
  per call, with about 1.5 calls per draft when a tool is used.
- **Cost.** At Sonnet 5.5's prices, \$0.0165 a call and about \$0.025 a draft: \$19,800 a day, about
  \$594,000 a month. Each tenant's static prefix is shared by all its agents, so with 90% cache hits a
  call costs \$0.0124, the month about \$445,000, roughly \$890 per tenant on average. The pricing must
  cover the heaviest tenants, which is why usage is metered per tenant from the start.

## 4. Baseline Architecture

```mermaid
flowchart LR
    A["Support agent<br/>(helpdesk app)"] --> GW["Gateway<br/>tenant from credential"]
    GW --> CP["Copilot service"]
    CP --> CFG[("Tenant config<br/>policies, limits, tone")]
    CP --> RET["Retrieval in the<br/>tenant's namespace"] --> IX[("Article index<br/>per tenant")]
    CP --> LLM["Model gateway<br/>per-tenant quotas"]
    CP --> TOOLS["Tool runtime"]
    TOOLS --> SEC[("Secrets manager<br/>per-tenant credentials")]
    TOOLS --> OS["Tenant order<br/>systems"]
    TOOLS -- "refund" --> AP["Approval:<br/>agent or manager"]
    CP --> A
    CP -.-> LOG[("Usage and audit,<br/>tagged by tenant")]
```

*Figure SD5.1 — Every request carries a tenant taken from the verified credential; retrieval, quotas,
configuration, credentials and logs are all scoped by it, and refunds pass an approval step before the
tool runtime calls the tenant's order system.*

The draft's path: the helpdesk sends the ticket with the agent's credential; the gateway resolves tenant
and agent from it; the copilot loads the tenant's configuration, retrieves articles from the tenant's own
index namespace, and runs a bounded tool loop (look up the order) through the model gateway; the draft
returns with citations and the order facts it used; a proposed refund appears as a separate, approvable
action.

## 5. Deep Dives

### Isolation in every layer

The tenant comes only from the verified credential (§11.14). Each layer then enforces it: a separate index
namespace per tenant for articles (simpler to reason about than a shared index with filters, and easy to
delete when a tenant leaves); rows in shared tables protected by row-level security; caches keyed by
tenant; quotas per tenant; logs and traces tagged by tenant, with per-tenant retention; and, for EU
tenants, the whole stack in an EU region with an EU model endpoint. Tests attack it: requests that name
another tenant's ticket or order IDs, articles planted in one tenant that ask about another.

### Tools, credentials and refunds

Order lookups and refunds run in a tool runtime, not in the model's context: the runtime fetches the
tenant's credential from a secrets manager and calls the tenant's system, and the model only sees the
result. The customer and order come from the ticket in the session, never from model arguments, so a
customer message saying "refund order 12345" cannot redirect the tool to someone else's order. A policy
function applies the tenant's rules in code: refunds under the agent's limit need the agent's click,
larger ones a manager's approval, and anything over the tenant's hard maximum is refused (§9.13). The
refund tool takes an idempotency key derived from ticket and proposal, so a double click refunds once.

### Untrusted text and the lethal trifecta

The copilot holds private data (orders), reads untrusted text (customer messages, and articles that anyone
in the tenant can edit) and produces output that reaches customers. Two legs of the trifecta are
neutralized by design (§9.16): outbound messages are sent only by the human agent after review, and the
only write action is gated by approval with amounts checked in code. Rendering is safe (no remote images
or auto-fetched links in drafts), and injection attempts found in tickets are logged as a signal per
tenant.

### Onboarding and evaluation per tenant

Each new tenant brings its own data, so quality is measured per tenant. Before go-live, replay a sample of
the tenant's resolved tickets: generate drafts and compare them with the replies agents actually sent,
judged for correctness, policy adherence and tone, and run scripted conversations with expected tool calls
and outcomes (the evaluation labels of capstone variant B). The tenant goes live when the replay meets the
bar; the same set gates every later change to that tenant's configuration.

## 6. Evaluation

- **Offline.** Per-tenant replay sets and scripted tool conversations (above); a shared cross-tenant suite
  for platform changes, with slices per tenant size, language and ticket type; an injection suite in CI.
- **Release gate.** Paired comparison with production per slice; a regression in any large tenant's slice
  blocks the release even when the average improves (§12.9).
- **Online.** Draft acceptance rate, how much agents edit drafts (character-level edit distance between
  draft and sent reply), handle time, refunds proposed against approved, customer satisfaction after
  resolution, all per tenant.

## 7. Operations

| Failure | Mitigation |
|---|---|
| A tenant's order system is down | The tool returns an actionable error; the draft says it could not check the order |
| One tenant floods the service | Per-tenant token and request quotas, fair queueing, alerts to the account team |
| Provider rate limits shared by all tenants | Capacity allocated per tier; graceful degradation to a smaller model for low tiers |
| A tenant's article contains wrong policy | Citations make it visible; feedback routes to the tenant's content owner |
| Credential leak risk | Credentials only in the secrets manager and tool runtime; never in prompts or logs |
| Tenant offboarding | Delete its namespace, rows, caches, logs and evaluation data on a documented schedule |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Article index | Namespace per tenant | One shared index with tenant filters | Clear isolation and deletion; shared index saves cost at very large tenant counts |
| Customization | Configuration plus retrieval | A fine-tuned model per tenant | Policies change and need citing; fine-tune only large tenants' style, served as adapters (§8.14) |
| Who sends | The human agent | Autonomous replies | Removes the outbound leg of the trifecta; quality is reviewed |
| Refund rules | Code with per-tenant limits | Instructions in the prompt | Rules in prompts can be argued away |
| Region | Per-region deployments | One global deployment | Residency obligations |

## 9. Follow-up Questions

- *A large tenant wants the copilot to reply automatically to simple tickets.* (Start with a narrow
  category, measured acceptance above a high bar in replay, a confidence gate, sampled human review, and
  instant rollback; the outbound leg is now open, so injection tests become critical.)
- *How do you price it?* (Metered tokens or drafts per tenant with tiers; the usage ledger tagged by
  tenant makes cost per tenant visible from day one.)
- *How do you handle twenty languages?* (A multilingual model and retrieval, articles in each language
  where available, and replay sets per language for the largest tenants.)
- *A tenant asks whether its data trains your models.* (Contractually no; per-tenant data is used only to
  serve that tenant, and evaluation data stays in its region with its retention.)
- *An agent reports that a draft cited another company's article.* (Treat it as a security incident:
  freeze, reproduce from the trace, and check the namespace and cache keys involved.)

## 10. What a Strong Answer Includes

- Tenant identity from the credential and isolation in every layer, including caches, quotas and logs.
- Credentials kept in a tool runtime, out of the model's reach.
- An analysis of the lethal trifecta, with the human sender and coded approval rules as the answer.
- Per-tenant onboarding evaluation by replaying real tickets.
- Cost metered per tenant.

**Go deeper:** §6.10, §9.13, §9.16, §11.14–§11.16, §12.9 · [File
07](../07_Production_Troubleshooting_Cost_and_Latency.md), Q111–Q113 · The capstone, variant B.
